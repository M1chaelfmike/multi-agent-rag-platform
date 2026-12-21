"""Focused contracts for private KB member inheritance and directory scoping."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from uuid import uuid4

from sqlalchemy import text
from sqlalchemy.dialects import postgresql
from sqlalchemy.sql.elements import TextClause

from app.services.authorization import Checks, ResourcePredicates
from app.services.dense_query import AuthorizedDenseQuery
from app.services.document_management import DocumentService


class StubResult:
    def __init__(self, rows=()):
        self.rows = list(rows)

    def mappings(self):
        return self

    def all(self):
        return list(self.rows)


def test_private_kb_document_inheritance_is_limited_to_read_actions():
    policy = ResourcePredicates(uuid4())
    dialect = postgresql.dialect()
    for action in ("view", "preview", "history", "download", "search"):
        params = policy.document(action).compile(dialect=dialect).params
        assert "private" in params.values(), action
    for action in ("reuse", "modify", "delete", "process", "control", "select", "grant"):
        params = policy.document(action).compile(dialect=dialect).params
        # Write actions require the document-manager predicate, never membership alone.
        assert ["ADMIN"] in params.values(), action
        assert ["view", "add"] in params.values(), action
        assert "deny" in params.values(), action
        assert "private" in params.values(), action


class ViewDb:
    def __init__(self, *, deny=False, allowed_kb=True, qualified=False, sa=False):
        self.qualified = qualified
        self.sa = sa
        self.deny = deny
        self.allowed_kb = allowed_kb
        self.scalar_calls = []
        self.execute_calls = []

    async def scalar(self, statement, params=None):
        self.scalar_calls.append(statement)
        if isinstance(statement, TextClause):
            assert "effect='deny'" in statement.text
            return self.deny
        if "can_view_confidential" in str(statement) and "v5_knowledge_bases" not in str(statement):
            return self.qualified
        if "v5_knowledge_bases" not in str(statement):
            return self.sa
        return self.allowed_kb

    async def execute(self, statement, params=None):
        self.execute_calls.append(statement)
        return StubResult([{"kb_id": uuid4()}])


def test_s78_document_read_uses_visible_kb_without_document_allow():
    async def scenario():
        actor, owner = uuid4(), uuid4()
        processing_doc, logical_doc = uuid4(), uuid4()
        for deny, allowed, expected, execute_count in (
            (False, True, True, 1),
            (False, False, False, 1),
            (True, True, False, 0),
        ):
            db = ViewDb(deny=deny, allowed_kb=allowed)
            service = DocumentService.__new__(DocumentService)
            service.db = db
            service.api = SimpleNamespace(owner=actor, policy=ResourcePredicates(actor))
            result = await service._can_view({
                "owner_id": owner,
                "processing_doc_id": processing_doc,
                "document_id": logical_doc,
                "confidential": False,
            })
            assert result is expected
            assert len(db.execute_calls) == execute_count
            assert len(db.scalar_calls) == (2 if deny else 3)

        for sa, qualified, allowed, expected in (
            (False, False, True, False), (False, True, False, False),
            (False, True, True, True), (True, False, False, True),
        ):
            service.db = ViewDb(sa=sa, qualified=qualified, allowed_kb=allowed)
            assert await service._can_view({
                "owner_id": actor, "processing_doc_id": processing_doc,
                "document_id": logical_doc, "confidential": True,
            }) is expected

    asyncio.run(scenario())


def test_s78_document_links_are_filtered_by_kb_view():
    actor, document_id, processing_doc, kb_id = uuid4(), uuid4(), uuid4(), uuid4()
    captured = []

    class LinksDb:
        async def execute(self, statement, params=None):
            if "FROM dynamic_configuration" in str(statement):
                # No saved overrides in this fixture. The service resolves its defaults.
                return SimpleNamespace(mappings=lambda: SimpleNamespace(one_or_none=lambda: None))
            captured.append(statement)
            return StubResult([{
                "kb_id": kb_id,
                "name": "Visible KB",
                "slug": "visible-kb",
                "visibility": "private",
                "retrieval_enabled": True,
            }])

    async def no_pairs(*_args, **_kwargs):
        return set()

    async def scenario():
        service = DocumentService.__new__(DocumentService)
        service.db = LinksDb()
        service.api = SimpleNamespace(policy=ResourcePredicates(actor))
        service._embedding_configs = no_pairs
        service._formal_pairs = no_pairs
        links = await service._links({
            "document_id": document_id, "processing_doc_id": processing_doc,
            "current_source_version_id": uuid4(),
        })
        assert [item.kb_id for item in links] == [kb_id]
        sql = str(captured[0].compile(dialect=postgresql.dialect()))
        assert "v5_document_kb_links" in sql
        assert "resource_grants" in sql

    asyncio.run(scenario())


def test_dense_query_authorizes_private_kb_linked_document_without_doc_allow():
    actor, processing_doc, kb_id = uuid4(), uuid4(), uuid4()

    class DenseDb:
        def __init__(self, allowed):
            self.allowed = allowed
            self.logical_sql = ""

        async def execute(self, statement, params=None):
            if isinstance(statement, TextClause):
                self.logical_sql = str(statement)
                return StubResult([{"processing_doc_id": processing_doc, "kb_id": kb_id}])
            return StubResult([])

        async def scalar(self, statement, params=None):
            return kb_id if self.allowed else None

    async def scenario():
        allowed_db = DenseDb(True)
        assets = SimpleNamespace(
            db=allowed_db,
            owner=actor,
            policy=ResourcePredicates(actor),
            checks=Checks(),
        )
        query = AuthorizedDenseQuery(assets, adapter=None)
        request = SimpleNamespace(kb_id=None, doc_id=None)
        pairs = await query._authorized_pairs(request)
        assert pairs == [(processing_doc, kb_id)]
        assert "JOIN v5_knowledge_bases link_kb" in allowed_db.logical_sql
        assert "link_kb.visibility='private'" in allowed_db.logical_sql
        assert "g.action='view' AND g.effect='allow'" in allowed_db.logical_sql

        denied_db = DenseDb(False)
        denied_assets = SimpleNamespace(
            db=denied_db,
            owner=actor,
            policy=ResourcePredicates(actor),
            checks=Checks(),
        )
        denied = AuthorizedDenseQuery(denied_assets, adapter=None)
        assert await denied._authorized_pairs(request) == []

    asyncio.run(scenario())
