"""P3-02c safe offline tests; never touch user's DB, MinIO or GPU."""
from __future__ import annotations
import asyncio
import ast
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]


class P3SwitchOffline(unittest.TestCase):
    def test_no_worker_autostart(self):
        source=(ROOT/'scripts/p3_run_worker.py').read_text(encoding='utf-8')
        tree=ast.parse(source)
        self.assertIn('if __name__',source)
        self.assertIn("if get_execution_mode() != 'durable'", source)
        self.assertIn('pg_try_advisory_lock',source)
        self.assertIn('pg_advisory_unlock',source)
        self.assertTrue(any(isinstance(x,ast.FunctionDef) and x.name=='main' for x in tree.body))


class ModeTests(unittest.TestCase):
    def test_default_off_opt_in_and_invalid_fail_closed(self):
        from app.services.p3_execution_switch import get_execution_mode
        with patch.dict(os.environ,{},clear=True):
            self.assertEqual(get_execution_mode(),'legacy')
        with patch.dict(os.environ,{'CDP_P3_EXECUTION_MODE':'durable'}):
            self.assertEqual(get_execution_mode(),'durable')
        with patch.dict(os.environ,{'CDP_P3_EXECUTION_MODE':'on'}):
            with self.assertRaises(RuntimeError): get_execution_mode()


class DispatchTests(unittest.IsolatedAsyncioTestCase):
    async def test_durable_calls_db_queue_only(self):
        from app.services import p3_execution_switch as switch
        with patch.object(switch,'get_execution_mode',return_value='durable'), \
             patch.object(switch,'_enqueue_durable',new_callable=AsyncMock,return_value={'status':'queued'}) as enqueue:
            self.assertEqual((await switch.schedule_uploaded_batch(None, 'a'*32))['status'],'queued')
            enqueue.assert_awaited_once()

    async def test_legacy_calls_old_scheduler_only(self):
        from app.services import p3_execution_switch as switch
        from unittest.mock import Mock
        legacy=Mock(return_value={'status':'queued'})
        with patch.object(switch,'get_execution_mode',return_value='legacy'), \
             patch.dict(sys.modules,{'app.api.batch_processing':SimpleNamespace(enqueue_batch_processing=legacy)}), \
             patch.object(switch,'_enqueue_durable',new_callable=AsyncMock) as durable:
            self.assertEqual((await switch.schedule_uploaded_batch(None,'b'*32))['status'],'queued')
            legacy.assert_called_once()
            durable.assert_not_awaited()

    async def test_old_process_endpoint_rejects_existing_durable_batch(self):
        from app.services import p3_execution_switch as switch
        from fastapi import HTTPException
        with patch.object(switch,'get_durable_batch_status',new_callable=AsyncMock,
                          return_value={'status':'running'}):
            with self.assertRaises(HTTPException) as cm:
                await switch.schedule_batch_processing_request(None,'c'*32)
            self.assertEqual(cm.exception.status_code,409)

if __name__=='__main__': unittest.main()
