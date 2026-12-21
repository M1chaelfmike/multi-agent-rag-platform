"""Offline tests: Pydantic validation, router registration, service contract.

No database connection or persistent modifications. Database integration tests
are separate and gated by P1_RUN_DB_INTEGRATION=1.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from app.api.knowledge_bases import router
from app.db.session import get_db_session
from app.schemas.knowledge_base import (
    KnowledgeBaseCreate, KnowledgeBasePatch, KnowledgeBaseRead
)


def fake_kb(*, name: str = 'Research', **overrides):
    attrs = dict(
        id=uuid4(),
        name=name,
        description=None,
        settings_json={},
        status='active',
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    attrs.update(overrides)
    return SimpleNamespace(**attrs)


class KnowledgeBaseSchemaTests(TestCase):
    def test_create_strips_name_and_rejects_unknown_fields(self):
        assert KnowledgeBaseCreate(name='   Papers   ').name == 'Papers'
        for payload in ({'name': '  '}, {'name': 'x', 'unexpected': 123}):
            with self.assertRaises(ValidationError):
                KnowledgeBaseCreate.model_validate(payload)

    def test_patch_explicit_null_rules_and_description_clear(self):
        for payload in ({}, {'name': None}, {'settings': None}, {'status': None}):
            with self.assertRaises(ValidationError):
                KnowledgeBasePatch.model_validate(payload)
        patch_model = KnowledgeBasePatch(description=None)
        self.assertIn('description', patch_model.model_fields_set)
        self.assertEqual({'description': None}, patch_model.model_dump(exclude_unset=True))

    def test_status_and_settings_validation(self):
        with self.assertRaises(ValidationError):
            KnowledgeBasePatch(status='deleted')
        with self.assertRaises(ValidationError):
            KnowledgeBaseCreate(name='X', settings={'invalid': object()})
        valid = KnowledgeBaseCreate(name='X', settings={'chunk_size': 512, 'nested': [True, None]})
        self.assertEqual(512, valid.settings['chunk_size'])

    def test_orm_settings_field_roundtrip(self):
        result = KnowledgeBaseRead.model_validate(fake_kb(settings_json={'foo': 'bar'}))
        self.assertEqual({'foo': 'bar'}, result.model_dump(mode='json')['settings'])
        self.assertNotIn('settings_json', result.model_dump())

    def test_router_methods_and_paths(self):
        methods = {(route.path, method) for route in router.routes for method in route.methods}
        for path, method in {
            ('/knowledge-bases', 'POST'), ('/knowledge-bases', 'GET'),
            ('/knowledge-bases/{kb_id}', 'GET'), ('/knowledge-bases/{kb_id}', 'PATCH'),
            ('/knowledge-bases/{kb_id}', 'DELETE'),
        }:
            self.assertIn((path, method), methods)


class KnowledgeBaseApiOfflineTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.app = FastAPI()
        self.app.include_router(router, prefix='/api/v1')
        async def fake_session():
            yield object()
        self.app.dependency_overrides[get_db_session] = fake_session
        self.http = AsyncClient(transport=ASGITransport(app=self.app), base_url='http://test')

    async def asyncTearDown(self):
        await self.http.aclose()

    async def test_missing_kb_returns_404_and_invalid_uuid_returns_422(self):
        with patch('app.api.knowledge_bases.service.get_knowledge_base', new_callable=AsyncMock, return_value=None):
            response = await self.http.get(f'/api/v1/knowledge-bases/{uuid4()}')
            self.assertEqual(404, response.status_code)
            response = await self.http.patch(f'/api/v1/knowledge-bases/{uuid4()}', json={'name': 'X'})
            self.assertEqual(404, response.status_code)
            response = await self.http.delete(f'/api/v1/knowledge-bases/{uuid4()}')
            self.assertEqual(404, response.status_code)
        response = await self.http.get('/api/v1/knowledge-bases/not-a-uuid')
        self.assertEqual(422, response.status_code)

    async def test_create_response_and_pagination_validation(self):
        kb = fake_kb(name='Papers', settings_json={'lang': 'en'})
        with patch('app.api.knowledge_bases.service.create_knowledge_base', new_callable=AsyncMock, return_value=kb) as writer:
            res = await self.http.post('/api/v1/knowledge-bases', json={'name': 'Papers', 'settings': {'lang': 'en'}})
            self.assertEqual(201, res.status_code, res.text)
            self.assertEqual('Papers', res.json()['name'])
            self.assertEqual({'lang': 'en'}, res.json()['settings'])
            self.assertNotIn('settings_json', res.json())
            self.assertEqual('Papers', writer.call_args.args[1].name)
        invalid = await self.http.get('/api/v1/knowledge-bases?limit=101')
        self.assertEqual(422, invalid.status_code)
        invalid = await self.http.get('/api/v1/knowledge-bases?offset=-1')
        self.assertEqual(422, invalid.status_code)
        invalid = await self.http.patch(f'/api/v1/knowledge-bases/{uuid4()}', json={})
        self.assertEqual(422, invalid.status_code)


class KnowledgeBaseServiceOfflineTests(IsolatedAsyncioTestCase):
    async def test_update_replaces_settings_and_commits(self):
        from unittest.mock import Mock
        from app.services import knowledge_base_service as svc

        session = SimpleNamespace(
            commit=AsyncMock(), refresh=AsyncMock(), rollback=AsyncMock(),
        )
        kb = fake_kb()
        change = KnowledgeBasePatch(name=' Revised ', settings={'source': 'PDF'}, description=None)
        result = await svc.update_knowledge_base(session, kb, change)
        self.assertIs(result, kb)
        self.assertEqual('Revised', kb.name)
        self.assertIsNone(kb.description)
        self.assertEqual({'source': 'PDF'}, kb.settings_json)
        session.commit.assert_awaited_once()
        session.refresh.assert_awaited_once_with(kb)
        session.rollback.assert_not_awaited()

    async def test_commit_failure_rolls_back(self):
        from app.services import knowledge_base_service as svc

        session = SimpleNamespace(
            commit=AsyncMock(side_effect=RuntimeError('test failure')),
            refresh=AsyncMock(), rollback=AsyncMock(),
        )
        with self.assertRaises(RuntimeError):
            await svc.update_knowledge_base(session, fake_kb(), KnowledgeBasePatch(status='archived'))
        session.rollback.assert_awaited_once()

    async def test_list_query_filters_and_paginates(self):
        from app.services import knowledge_base_service as svc
        from sqlalchemy.dialects import postgresql

        kb = fake_kb(status='archived')
        count_result = SimpleNamespace(scalar_one=lambda: 1)
        page_result = SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: [kb]))
        session = SimpleNamespace(execute=AsyncMock(side_effect=[count_result, page_result]))
        page = await svc.list_knowledge_bases(session, offset=2, limit=5, status='archived')
        self.assertEqual(1, page.total)
        self.assertEqual(5, page.limit)
        self.assertEqual(2, page.offset)
        self.assertEqual([kb.id], [record.id for record in page.items])
        count_sql = str(session.execute.await_args_list[0].args[0].compile(dialect=postgresql.dialect()))
        page_sql = str(session.execute.await_args_list[1].args[0].compile(dialect=postgresql.dialect()))
        self.assertIn('knowledge_bases.status', count_sql)
        self.assertIn('knowledge_bases.status', page_sql)
        self.assertIn('LIMIT', page_sql)
        self.assertIn('OFFSET', page_sql)
