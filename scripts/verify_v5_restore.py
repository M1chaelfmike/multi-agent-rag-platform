"""Read-only PG 17 restore comparison for V5 0017. Never used for runtime readiness."""
from hashlib import sha256
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
REVISION = "20261212_0017"
_LITERAL = r"'[a-z_]+'::character varying"
# Match only the source deparse form. Generate the *exact* permitted restored
# spelling, never strip casts, reorder constants, or simplify Boolean context.
_ARRAY = re.compile(
    r"(?P<left>\((?P<column>[a-z_]+)\)::text (?P<op>= ANY|<> ALL) )"
    r"\(\(ARRAY\[(?P<items>" + _LITERAL + r"(?:, " + _LITERAL + r")*)\]\)::text\[\]\)"
)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def compare_expression(source, restored, columns):
    """columns maps a column name to (type OID, typmod, collation OID)."""
    if source == restored:
        return []
    # No quoted identifiers, comments, escapes, dollar quotes or complex literals.
    remainder = re.sub(r"'[a-z_]+'", "", source)
    require(re.fullmatch(r"[a-zA-Z_0-9 (),.:<>=\[\]]+", remainder), "unsupported expression")
    probes = []

    def expand(match):
        oid, typmod, coll = columns.get(match["column"], (None, None, None))
        require(oid == 1043 and coll == 100 and typmod > 4, "unexpected varchar column")
        items = match["items"].split(", ")
        values = tuple(item.split("'")[1] for item in items)
        probes.append((match["op"], typmod - 4, values))
        return match["left"] + "(ARRAY[" + ", ".join(f"({item})::text" for item in items) + "])"

    expected = _ARRAY.sub(expand, source)
    require(probes and expected == restored, "unexplained expression difference")
    return probes


def compare_objects(before, after, columns):
    """Maps (kind, table, name) to (definition, validated/ready, other metadata)."""
    require(before.keys() == after.keys(), "object set differs")
    differences = {}
    for key, (definition, valid, metadata) in before.items():
        kind, table, _ = key
        other, ready, attrs = after[key]
        require(valid and ready and metadata == attrs, "object invalid or metadata differs")
        if definition == other:
            continue
        if kind == "index":
            prefix, sep, definition = definition.partition(" WHERE ")
            other_prefix, _, other = other.partition(" WHERE ")
            require(sep and prefix == other_prefix, "index definition differs")
        else:
            require(kind == "c", "non-CHECK constraint differs")
        differences[key] = compare_expression(definition, other, columns[table])
    return differences


async def snapshot(conn):
    require(await conn.fetchval("SHOW transaction_read_only") == "on", "read-only transaction required")
    require(conn.get_server_version().major == 17, "unsupported server")
    versions = await conn.fetch("SELECT version_num FROM public.alembic_version LIMIT 2")
    require([r[0] for r in versions] == [REVISION], "revision mismatch")
    sql = (ROOT / "app/db/bootstrap_schema.sql").read_text(encoding="utf8")
    raw = await conn.fetchval(f"SELECT ({sql})::text")
    catalog = json.loads(raw)
    objects = {(kind, table, name): (definition, valid, ())
               for table, name, kind, definition, valid in catalog.pop("constraints")}
    for row in await conn.fetch("""
        SELECT t.relname, i.relname, pg_get_indexdef(i.oid),
               x.indisvalid AND x.indisready AND x.indislive,
               x.indisunique, x.indisprimary, x.indnullsnotdistinct, x.indkey::text,
               x.indcollation::text, x.indclass::text, x.indoption::text
        FROM pg_index x JOIN pg_class t ON t.oid=x.indrelid
        JOIN pg_class i ON i.oid=x.indexrelid WHERE t.relnamespace='public'::regnamespace
    """):
        objects["index", row[0], row[1]] = (row[2], row[3], tuple(row[4:]))
    columns = {}
    for table, name, oid, mod, coll in await conn.fetch("""
        SELECT t.relname,a.attname,a.atttypid,a.atttypmod,a.attcollation
        FROM pg_attribute a JOIN pg_class t ON t.oid=a.attrelid
        WHERE t.relnamespace='public'::regnamespace AND t.relkind='r'
          AND a.attnum>0 AND NOT a.attisdropped
    """):
        columns.setdefault(table, {})[name] = (oid, mod, coll)
    locale = await conn.fetchrow("""
        SELECT datcollate,datctype,datlocprovider,encoding,datcollversion
        FROM pg_database WHERE datname=current_database()
    """)
    require(await conn.fetchval("""
        SELECT EXISTS (SELECT FROM pg_cast WHERE castsource=1043 AND casttarget=25
                       AND castmethod='b' AND castfunc=0)
          AND (SELECT count(*) FROM pg_operator o JOIN pg_proc p ON p.oid=o.oprcode
               WHERE o.oprleft=25 AND o.oprright=25 AND p.proisstrict AND p.provolatile='i'
                 AND ((o.oid=98 AND p.proname='texteq') OR (o.oid=531 AND p.proname='textne'))) = 2
    """), "unexpected cast or comparison operators")
    return sha256(raw.encode()).hexdigest(), catalog, objects, columns, tuple(locale)


async def probe(conn, op, width, values):
    # Rebuild synthetic literals only from the bounded grammar. Never execute
    # catalog expressions, user functions, or queries against business rows.
    require(op in ("= ANY", "<> ALL") and 0 < width <= 10485760, "unsupported comparison")
    require(values and all(re.fullmatch("[a-z_]+", v) for v in values), "unsupported literal")
    items = [f"'{v}'::varchar" for v in values]
    whole = "(ARRAY[" + ", ".join(items) + "])::text[]"
    elements = "ARRAY[" + ", ".join(f"({item})::text" for item in items) + "]"
    result = await conn.fetchval(f"""
        WITH arrays AS (SELECT {whole} a, {elements} b),
        samples AS (SELECT v::varchar({width})::text AS s FROM unnest($1::text[]) v)
        SELECT bool_and(pg_typeof(a)='text[]'::regtype AND pg_typeof(b)='text[]'::regtype
          AND pg_collation_for(a)=pg_collation_for(b) AND a IS NOT DISTINCT FROM b
          AND (s {op} (a)) IS NOT DISTINCT FROM (s {op} (b))
          AND (s IS NULL) = ((s {op} (a)) IS NULL))
        FROM arrays CROSS JOIN samples
    """, [*values, None, "", "?", values[0].upper(), values[0]+" ", "x"*width, "x"*(width+1)])
    require(result is True, "array semantics differ")


async def verify(primary, restored):
    """Supply separate, caller-verified connections in read-only repeatable-read transactions."""
    source, catalog, objects, columns, locale = await snapshot(primary)
    expected = json.loads((ROOT / "app/db/bootstrap_schema.json").read_text(encoding="utf8"))
    require(source == expected[REVISION], "primary fingerprint mismatch")
    raw, other, targets, attrs, environment = await snapshot(restored)
    require(catalog == other and columns == attrs and locale == environment, "catalog or locale differs")
    differences = compare_objects(objects, targets, columns)
    require(raw == source or differences, "unexplained fingerprint mismatch")
    for probes in differences.values():
        for args in probes:
            await probe(primary, *args)
            await probe(restored, *args)
    return source, raw, differences
