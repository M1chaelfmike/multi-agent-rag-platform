"""Pure validation tests; no DB required."""
import unittest
from uuid import uuid4

from app.services.processing_fingerprint import ProcessingFingerprint
from app.services.processing_reuse_service import (
    REQUIRED_REUSE_ARTIFACT_TYPES, decide_processing_reuse,
    reserve_processing_run,
)


class ProcessingReuseOfflineTests(unittest.IsolatedAsyncioTestCase):
    async def test_incomplete_recipe_cannot_query_or_reserve(self):
        fp=ProcessingFingerprint('a'*64,False,('P1_FP_VLM_MODEL_REVISION',),{})
        decision=await decide_processing_reuse(None,document_id=uuid4(),fingerprint=fp)
        self.assertEqual('PROVENANCE_INCOMPLETE',decision.status)
        with self.assertRaises(ValueError):
            await reserve_processing_run(None,document_id=uuid4(), fingerprint=fp,
                                         pipeline_version='v1')

    async def test_required_artifact_types_include_final_and_recovery(self):
        self.assertTrue({'final_markdown','caption_manifest','middle_json','result_zip','quality_report','artifact_manifest'}
                        <= REQUIRED_REUSE_ARTIFACT_TYPES)

if __name__ == '__main__':
    unittest.main()
