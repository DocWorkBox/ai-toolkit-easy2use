"""Heal supplies only a DiT; Base assets and existing staging must be reused."""

from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from testing.test_moss_image_asset_cache import load_model_module
from testing.test_moss_image_components import load_components
from toolkit.models.v2 import resolver


ROOT = Path(__file__).resolve().parents[1]
HEAL_REPO = "KBlueLeaf/MOSS-Image-heal"
BASE_REPO = "OpenMOSS-Team/MOSS-Image-Base"


class MossImageHealTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, _, cls.checkpoints = load_components()
        cls.moss = load_model_module()

    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=".", prefix="moss-heal-test-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.mount = self.root / "readonly"
        self.project = self.root / "toolkit"
        for patcher in (
            patch.object(resolver, "MODELS_PATH", str(self.mount)),
            patch.object(self.checkpoints, "MODELS_PATH", str(self.mount)),
            patch.object(self.checkpoints, "TOOLKIT_ROOT", str(self.project), create=True),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def write(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"checkpoint")
        return str(path)

    def test_heal_preset_uses_base_tokenizer_and_existing_staging(self):
        source = (ROOT / "extensions_built_in/diffusion_models/ui.tsx").read_text(encoding="utf-8")
        entries = re.split(r'\n    name: ', source)
        entry = next((item for item in entries if item.startswith('"moss_image:heal"')), None)
        self.assertIsNotNone(entry, "Heal needs a separate training preset")
        for value in (HEAL_REPO, BASE_REPO, "tokenizer_name_or_path", '"model.sample_staged_offloading"'):
            self.assertIn(value, entry)
        self.assertIn('label: "MOSS-Image-Heal"', entry)
        self.assertTrue(self.moss.MossImageModel.supports_staged_sampling)

    def test_local_heal_weights_follow_requested_precision_without_downloading(self):
        bf16 = self.write(self.mount / "diffusion_models" / "custom" / "moss_image_heal_bf16.safetensors")
        int8 = self.write(self.mount / "diffusion_models" / "moss_image_heal_int8_convrot.safetensors")
        with patch("huggingface_hub.hf_hub_download") as download:
            self.assertEqual(Path(self.checkpoints.comfy_transformer_file(HEAL_REPO)), Path(bf16))
            self.assertEqual(Path(self.checkpoints.comfy_transformer_file(HEAL_REPO, qtype="convrot8")), Path(int8))
        download.assert_not_called()

    def test_project_download_is_reused_without_hub_or_readonly_mount_writes(self):
        cached = self.write(self.project / "models" / HEAL_REPO / "comfyui" / "moss_image_heal_bf16.safetensors")
        with patch("huggingface_hub.hf_hub_download") as download:
            self.assertEqual(Path(self.checkpoints.comfy_transformer_file(HEAL_REPO)), Path(cached))
        download.assert_not_called()
        self.assertFalse(self.mount.exists())

    def test_missing_heal_downloads_its_own_file_to_writable_project_models(self):
        self.write(self.mount / "diffusion_models" / "moss_image_base_bf16.safetensors")

        def download(repo_id, filename, **kwargs):
            self.assertEqual(repo_id, HEAL_REPO)
            self.assertEqual(filename, "comfyui/moss_image_heal_int8_convrot.safetensors")
            self.assertEqual(kwargs["token"], "test-token")
            self.assertEqual(Path(kwargs["local_dir"]), self.project / "models" / HEAL_REPO)
            return self.write(Path(kwargs["local_dir"]) / filename)

        with patch("huggingface_hub.hf_hub_download", side_effect=download) as hub:
            result = self.checkpoints.comfy_transformer_file(HEAL_REPO, qtype="convrot8", hf_token="test-token")
            self.assertTrue(Path(result).is_file())
            self.assertEqual(Path(self.checkpoints.comfy_transformer_file(HEAL_REPO, qtype="convrot8")), Path(result))
            self.assertEqual(hub.call_count, 1)

    def test_heal_uses_base_tokenizer_for_repo_and_explicit_local_weights(self):
        for source, override in ((HEAL_REPO, None), ("/custom/heal.safetensors", BASE_REPO)):
            with self.subTest(source=source):
                self.assert_tokenizer_source(source, BASE_REPO, override)

    def test_existing_sft_base_custom_tokenizers_and_explicit_override_are_preserved(self):
        for source, expected, override in (
            (BASE_REPO, BASE_REPO, None),
            ("OpenMOSS-Team/MOSS-Image-SFT", "OpenMOSS-Team/MOSS-Image-SFT", None),
            ("example/custom-moss", "example/custom-moss", None),
            (HEAL_REPO, "example/custom-tokenizer", "example/custom-tokenizer"),
        ):
            with self.subTest(source=source):
                self.assert_tokenizer_source(source, expected, override)

    def assert_tokenizer_source(self, source, expected, override):
        model = self.moss.MossImageModel.__new__(self.moss.MossImageModel)
        model.model_config = SimpleNamespace(name_or_path=source, model_kwargs={})
        if override:
            model.model_config.model_kwargs["tokenizer_name_or_path"] = override
        tokenizer = MagicMock(chat_template="template")
        tokenizer.__len__.return_value = 10000
        with patch.object(self.moss, "_hub_tokenizer_folder", return_value="cached-tokenizer") as assets, patch.object(
            self.moss.Qwen2Tokenizer, "from_pretrained", return_value=tokenizer
        ) as load:
            self.assertIs(model._load_tokenizer(), tokenizer)
        assets.assert_called_once_with(expected)
        load.assert_called_once_with("cached-tokenizer")


if __name__ == "__main__":
    unittest.main()
