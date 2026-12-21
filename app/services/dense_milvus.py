"""S7.5. Dedicated database client. No DDL against shared collections or ACLs."""
import re
from struct import Struct
from time import monotonic, sleep

from pymilvus import DataType, MilvusClient
from pymilvus.client.types import IndexState, LoadState

from app.services.dense_contract import InvalidDense, Target
from app.services.milvus_filter import (
    DENSE_DATABASE, DenseFilterPlan, validate_scope_row, validate_scope_vector,
)

DATABASE = "cdp_v5_dense_v1"
INDEX = "dense_flat_v1"
TIMEOUT = 45
INTS = ("pk", "seq", "generation")
STRINGS = ("scope", "kb_id", "doc_id", "build_id", "embedding_id", "attempt_id",
           "chunk_id", "chunk_sha", "compute_fp", "manifest_sha", "space_fp")
FIELDS = [*INTS, *STRINGS, "vector"]
QUERY_FIELDS = [*INTS, *STRINGS]


class MilvusDense:
    """The caller provisions the database. Neither partitions nor PG tokens are ACLs."""

    def __init__(self, uri, database, *, token="", batch_size=128, client=None, timeout=TIMEOUT):
        if not isinstance(database, str) or not DENSE_DATABASE.fullmatch(database):
            raise InvalidDense("not a V5 dense database")
        if type(batch_size) is not int or not 1 <= batch_size <= 1024:
            raise InvalidDense("invalid batch size")
        self.timeout = timeout
        self.database = database
        self.batch_size = batch_size
        self._client = client if client is not None else MilvusClient(
            uri=uri, db_name=database, token=token,
            dedicated=True, timeout=self.timeout,
        )
        self._ids = {}

    @classmethod
    def from_operation(cls, scoped, *, batch_size=128):
        """Construct a dense adapter from an active managed infrastructure operation."""
        config, _ = scoped.services["milvus"]
        database = (config.settings.database or "").strip()
        if not database:
            raise InvalidDense("not a V5 dense database")
        return cls(
            str(config.settings.endpoint),
            database,
            batch_size=batch_size,
            client=scoped.milvus(),
            timeout=config.settings.timeout_seconds,
        )

    def close(self):
        self._client.close()

    def _name(self, target: Target):
        if target.database != self.database or not re.fullmatch("d1_[0-9a-f]{64}", target.collection):
            raise InvalidDense("database or scope mismatch")
        return target.collection

    def _schema(self, target):
        name = self._name(target)
        return self._checked_schema(name, target.scope, target.payload.dimension)

    def _checked_schema(self, name, scope, dimension):
        if (not re.fullmatch("d1_[0-9a-f]{64}", name)
                or name != "d1_" + scope):
            raise InvalidDense("database or scope mismatch")
        desc = self._client.describe_collection(name, timeout=self.timeout)
        fields = {f["name"]: f for f in desc["fields"]}
        if (desc.get("auto_id") or desc.get("enable_dynamic_field")
                or desc.get("description") != "cdp-dense/1/" + scope
                or set(fields) != set(FIELDS) or len(desc["fields"]) != len(FIELDS)
                or self._client.list_partitions(name, timeout=self.timeout) != ["_default"]):
            raise InvalidDense("collection layout mismatch")
        for key, field in fields.items():
            params = field.get("params", {})
            if (bool(field.get("is_primary")) != (key == "pk") or field.get("nullable")
                    or field.get("is_partition_key") or field.get("auto_id")
                    or key in INTS and field["type"] != DataType.INT64
                    or key in STRINGS and (field["type"] != DataType.VARCHAR
                                            or int(params.get("max_length", 0)) != 64)
                    or key == "vector" and (field["type"] != DataType.FLOAT_VECTOR
                                            or int(params.get("dim", 0)) != dimension)):
                raise InvalidDense("field mismatch")
        cid = int(desc["collection_id"])
        if cid <= 0 or self._ids.setdefault(name, cid) != cid:
            raise InvalidDense("collection replaced")
        return cid

    def ensure(self, target):
        name = self._name(target)
        if not self._client.has_collection(name, timeout=self.timeout):
            schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False,
                                                description="cdp-dense/1/" + target.scope)
            for key in INTS:
                schema.add_field(key, DataType.INT64, is_primary=key == "pk")
            for key in STRINGS:
                schema.add_field(key, DataType.VARCHAR, max_length=64)
            schema.add_field("vector", DataType.FLOAT_VECTOR, dim=target.payload.dimension)
            self._client.create_collection(name, schema=schema, consistency_level="Strong",
                                           num_shards=1, timeout=self.timeout)
        self._schema(target)

    def upsert(self, target, start, stop):
        self._schema(target)
        if not 0 <= start < stop <= min(target.payload.count, start + self.batch_size):
            raise InvalidDense("batch bounds")
        unpack = Struct(f"<{target.payload.dimension}f").unpack
        rows = [dict(target.metadata(i), vector=list(unpack(target.payload.vector(i))))
                for i in range(start, stop)]
        ack = self._client.upsert(target.collection, rows, timeout=self.timeout)
        if ack["upsert_count"] != len(rows) or sorted(ack["ids"]) != list(range(start + 1, stop + 1)):
            raise InvalidDense("incomplete batch acknowledgment")

    def flush(self, target):
        self._schema(target)
        self._client.flush(target.collection, timeout=self.timeout)

    def index(self, target):
        self._schema(target)
        name = target.collection
        if not self._client.list_indexes(name, timeout=self.timeout):
            params = MilvusClient.prepare_index_params()
            params.add_index("vector", index_name=INDEX, index_type="FLAT",
                             metric_type=target.payload.spec["options"]["metric"].upper())
            self._client.create_index(name, params, sync=True, timeout=self.timeout)
        # An existing index can already say Finished while a newly flushed
        # segment is still pending. Await its physical coverage separately.
        self._index_state(target)
        self._client.load_collection(name, timeout=self.timeout)

    def _index_state(self, target):
        name = self._name(target)
        if self._client.list_indexes(name, timeout=self.timeout) != [INDEX]:
            raise InvalidDense("unexpected index set")
        deadline = monotonic() + self.timeout
        while True:
            info = self._client.describe_index(name, INDEX, timeout=self.timeout)
            if (info["field_name"] != "vector" or info["index_type"] != "FLAT"
                    or info["metric_type"] != target.payload.spec["options"]["metric"].upper()):
                raise InvalidDense("index identity mismatch")
            if (info["state"] in ("Finished", IndexState.Finished)
                    and int(info["pending_index_rows"]) == 0
                    and int(info["indexed_rows"]) == int(info["total_rows"]) > 0):
                return info
            if info["state"] in ("Failed", IndexState.Failed):
                raise InvalidDense("index incomplete")
            if monotonic() >= deadline:
                raise TimeoutError("pending dense segments")
            sleep(0.5)

    def inspect(self, target):
        cid = self._schema(target)
        self._index_state(target)
        state = self._client.get_load_state(target.collection, timeout=self.timeout)
        if state["state"] != LoadState.Loaded:
            raise InvalidDense("collection not loaded")
        # A search probes index availability only. Coverage always uses the entire iterator.
        query = Struct(f"<{target.payload.dimension}f").unpack(target.payload.vector(0))
        hits = self._client.search(target.collection, data=[list(query)], anns_field="vector",
                                   limit=1, consistency_level="Strong", timeout=self.timeout)
        if not hits or not hits[0]:
            raise InvalidDense("index not queryable")
        return cid

    def rows(self, target):
        name = self._name(target)
        iterator = self._client.query_iterator(name, batch_size=self.batch_size,
                                               filter="", output_fields=FIELDS,
                                               consistency_level="Strong", timeout=self.timeout)
        count = 0
        try:
            while page := iterator.next():
                count += len(page)
                yield from page
        finally:
            iterator.close()
        total = self._client.query(name, filter="", output_fields=["count(*)"],
                                   consistency_level="Strong", timeout=self.timeout)
        if int(total[0]["count(*)"]) != count:
            raise InvalidDense("iterator count mismatch")

    def _plan(self, plan):
        if type(plan) is not DenseFilterPlan:
            raise InvalidDense("a server-issued typed filter plan is required")
        target = plan.target
        if target.database != self.database:
            raise InvalidDense("plan database mismatch")
        cid = self._checked_schema(target.collection, target.scope, target.dimension)
        return target, cid

    def filtered_rows(self, plan):
        """Iterate only rows satisfying a server-issued, authorized plan."""
        target, _ = self._plan(plan)
        expression = plan.expression
        iterator = self._client.query_iterator(
            target.collection, batch_size=self.batch_size, filter=expression,
            output_fields=QUERY_FIELDS, consistency_level="Strong", timeout=self.timeout,
        )
        count = 0
        try:
            while page := iterator.next():
                for row in page:
                    count += 1
                    yield validate_scope_row(target, row)
        finally:
            iterator.close()
        total = self._client.query(
            target.collection, filter=expression, output_fields=["count(*)"],
            consistency_level="Strong", timeout=self.timeout,
        )
        if int(total[0]["count(*)"]) != count:
            raise InvalidDense("filtered iterator count mismatch")

    def filtered_search(self, plan, vector, top_k):
        """Search one pinned scope with the same mandatory target predicates."""
        target, _ = self._plan(plan)
        values = validate_scope_vector(target, vector)
        if type(top_k) is not int or not 1 <= top_k <= 1024:
            raise InvalidDense("invalid top_k")
        result = self._client.search(
            target.collection, data=[values], anns_field="vector",
            filter=plan.expression, limit=top_k, output_fields=QUERY_FIELDS,
            search_params={"metric_type": target.metric.upper(), "params": {}},
            consistency_level="Strong", timeout=self.timeout,
        )
        if not isinstance(result, list) or len(result) != 1 or not isinstance(result[0], list):
            raise InvalidDense("invalid filtered search result")
        hits, seen = [], set()
        for raw in result[0]:
            if not isinstance(raw, dict) or not isinstance(raw.get("entity"), dict):
                raise InvalidDense("invalid filtered search hit")
            primary = raw.get("id")
            if primary is None:
                primary = raw.get("pk")
            if type(primary) is not int or primary <= 0:
                raise InvalidDense("search hit has no valid primary key")
            entity = dict(raw["entity"])
            if "pk" in entity and entity["pk"] != primary:
                raise InvalidDense("search primary key mismatch")
            entity["pk"] = primary
            metadata = validate_scope_row(target, entity)
            distance = raw.get("distance")
            if (not isinstance(distance, (int, float)) or isinstance(distance, bool)
                    or not (distance == distance and abs(distance) != float("inf"))):
                raise InvalidDense("non-finite search distance")
            if primary in seen:
                raise InvalidDense("duplicate search primary key")
            seen.add(primary)
            hits.append({"pk": primary, "distance": float(distance), "metadata": metadata})
        return hits
