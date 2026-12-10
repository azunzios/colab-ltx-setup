import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import download_ltx_2_5 as ltx


def make_safetensors_bytes(payload=b"\x00\x01\x02\x03"):
    header = json.dumps({"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, len(payload)]}}).encode("utf-8")
    return struct.pack("<Q", len(header)) + header + payload


class Ltx25DownloadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.comfy = self.root / "ComfyUI"
        self.comfy.mkdir()
        (self.comfy / "main.py").write_text("# comfy\n", encoding="utf-8")
        (self.comfy / "folder_paths.py").write_text("# paths\n", encoding="utf-8")

    def test_models_list_matches_all_six_required_ltx25_targets(self):
        targets = [item[2] for item in ltx.MODELS]
        self.assertEqual(
            targets,
            [
                "diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors",
                "text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors",
                "text_encoders/gemma4_e2b_it_int8_convrot.safetensors",
                "vae/ltx-2.5-video-vae-bf16.safetensors",
                "vae/ltx-2.5-audio-vae-bf16.safetensors",
                "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
            ],
        )
        without_optional = [item[2] for item in ltx.selected_models(skip_prompt_enhancer=True)]
        self.assertEqual(len(without_optional), 5)
        self.assertNotIn("text_encoders/gemma4_e2b_it_int8_convrot.safetensors", without_optional)

    def test_valid_safetensors_header_accepts_valid_and_rejects_html_or_lfs(self):
        good = self.root / "good.safetensors"
        good.write_bytes(make_safetensors_bytes())
        self.assertTrue(ltx.valid_safetensors_header(good))

        for bad_bytes in (
            b"<!DOCTYPE html><html>login</html>",
            b"version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 123\n",
            b'{"error": "Unauthorized"}',
            b"",
        ):
            bad = self.root / "bad.safetensors"
            bad.write_bytes(bad_bytes)
            self.assertFalse(ltx.valid_safetensors_header(bad))

    def test_detect_root_prioritizes_colab_paths(self):
        fake_content = self.root / "content"
        colab_comfy = fake_content / "ComfyUI"
        colab_comfy.mkdir(parents=True)
        (colab_comfy / "main.py").write_text("", encoding="utf-8")
        (colab_comfy / "folder_paths.py").write_text("", encoding="utf-8")

        with mock.patch.dict(ltx.os.environ, {}, clear=True), \
             mock.patch.object(ltx, "is_colab", return_value=True), \
             mock.patch.object(ltx, "colab_paths", return_value=iter([colab_comfy])), \
             mock.patch.object(Path, "cwd", return_value=self.root):
            self.assertEqual(ltx.detect_root(), colab_comfy.resolve())

    def test_detect_root_honors_comfyui_dir_env(self):
        with mock.patch.dict(ltx.os.environ, {"COMFYUI_DIR": str(self.comfy)}, clear=False):
            self.assertEqual(ltx.detect_root(), self.comfy)

    def test_download_models_stages_verifies_moves_and_cleans_staging(self):
        sample = make_safetensors_bytes(b"\x00" * 32)
        fake_models = (
            (("Lightricks/LTX-2.5", "abc", True), "diffusion_models/a.safetensors", "diffusion_models/a.safetensors", len(sample), None, False),
            (("Comfy-Org/gemma-4", "def", False), "text_encoders/b.safetensors", "text_encoders/b.safetensors", len(sample), None, True),
        )
        commands = []
        def fake_run(cmd, env=None, check=False, **kwargs):
            commands.append(cmd)
            staging = Path(cmd[cmd.index("--local-dir") + 1])
            rel = cmd[3]
            out = staging / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(sample)
            return mock.Mock(returncode=0)

        with mock.patch.object(ltx, "MODELS", fake_models), \
             mock.patch.object(ltx, "hf_command", return_value="hf"), \
             mock.patch.object(ltx, "login_env", return_value={}) as login, \
             mock.patch.object(ltx.subprocess, "run", side_effect=fake_run):
            ltx.download_models(self.comfy)

        login.assert_called_once_with("hf", needs_auth=True)
        self.assertEqual(len(commands), 2)
        self.assertTrue((self.comfy / "models/diffusion_models/a.safetensors").is_file())
        self.assertTrue((self.comfy / "models/text_encoders/b.safetensors").is_file())
        self.assertFalse((self.comfy / "models/diffusion_models/.ltx25-download").exists())

        # Second run should skip both without calling hf download again.
        with mock.patch.object(ltx, "MODELS", fake_models), \
             mock.patch.object(ltx, "hf_command") as hf_cmd:
            ltx.download_models(self.comfy)
        hf_cmd.assert_not_called()

    def test_dry_run_exits_cleanly_with_explicit_dir(self):
        ltx.main(["--comfyui-dir", str(self.comfy), "--dry-run"])


if __name__ == "__main__":
    unittest.main()
