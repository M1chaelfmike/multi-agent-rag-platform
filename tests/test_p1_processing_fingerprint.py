"""No DB, no MinIO and no dotenv keys are read by these tests."""
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

from app.services.processing_fingerprint import (
    FingerprintProvenance, PIPELINE_SOURCE_FILES, build_processing_fingerprint,
    canonical_sha256,
)


class ProcessingFingerprintTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for name in PIPELINE_SOURCE_FILES:
            p = self.root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(f'# {name}\nversion=1\n', encoding='utf-8')
        self.settings = SimpleNamespace(MINERU_BACKEND='vlm-http-client',
                                        VLM_MODEL='Qwen/Qwen3.5-4B',
                                        VLM_API_KEY='SECRET_NEVER_HASH')
        self.provenance = FingerprintProvenance(
            _env_file=None,
            P1_FP_MINERU_MODEL_REVISION='mineru-version-a',
            P1_FP_VLM_MODEL_REVISION='vlm-weight-revision-a',
            P1_FP_VLM_PROVIDER_ID='siliconflow',
            P1_FP_PROMPT_VERSION='B4-evidence-grounded-caption-v1',
            P1_FP_VLM_PARAMETERS_JSON='{"temperature":0,"top_p":0.85,"seed":42}',
        )

    def fp(self, provenance=None):
        return build_processing_fingerprint(root=self.root, settings=self.settings,
                                            provenance=provenance or self.provenance)

    def test_json_key_order_does_not_change_hash(self):
        self.assertEqual(canonical_sha256({'b':2,'a':1}), canonical_sha256({'a':1,'b':2}))

    def test_complete_recipe_and_deterministic(self):
        a = self.fp()
        self.assertTrue(a.complete, a.missing_provenance)
        self.assertEqual(a.value, self.fp().value)
        self.assertRegex(a.value, r'^[a-f0-9]{64}$')
        self.assertNotIn('SECRET_NEVER_HASH', repr(a.canonical_recipe))

    def test_source_changes_fingerprint(self):
        a=self.fp().value
        p=self.root / PIPELINE_SOURCE_FILES[0]
        p.write_text(p.read_text()+'# changed\n')
        self.assertNotEqual(a,self.fp().value)

    def test_parameter_json_order_stable_but_values_change(self):
        p2=self.provenance.model_copy(update={
            'P1_FP_VLM_PARAMETERS_JSON':'{"seed":42,"top_p":0.85,"temperature":0}'
        })
        p3=self.provenance.model_copy(update={
            'P1_FP_VLM_PARAMETERS_JSON':'{"seed":43,"top_p":0.85,"temperature":0}'
        })
        self.assertEqual(self.fp().value,self.fp(p2).value)
        self.assertNotEqual(self.fp().value,self.fp(p3).value)

    def test_missing_models_or_file_disables_reuse(self):
        p=self.provenance.model_copy(update={'P1_FP_MINERU_MODEL_REVISION':''})
        incomplete=self.fp(p)
        self.assertFalse(incomplete.complete)
        self.assertIn('P1_FP_MINERU_MODEL_REVISION',incomplete.missing_provenance)
        (self.root / PIPELINE_SOURCE_FILES[-1]).unlink()
        self.assertFalse(self.fp().complete)

    def test_secret_parameters_fail_closed(self):
        p=self.provenance.model_copy(update={
            'P1_FP_VLM_PARAMETERS_JSON':'{"api_key":"do-not-store"}'
        })
        result=self.fp(p)
        self.assertFalse(result.complete)
        self.assertNotIn('do-not-store',str(result.canonical_recipe))

    def test_invalid_parameters_fail_closed(self):
        p=self.provenance.model_copy(update={'P1_FP_VLM_PARAMETERS_JSON':'invalid'})
        self.assertFalse(self.fp(p).complete)


if __name__=='__main__':
    unittest.main()
