import hashlib
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import setup_headswap_ltx25 as hs


def make_safetensors_bytes(payload=b"\x00\x01\x02\x03"):
    header = json.dumps({"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, len(payload)]}}).encode("utf-8")
    return struct.pack("<Q", len(header)) + header + payload


class HeadSwapLtx25SetupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.comfy = self.root / "ComfyUI"
        self.comfy.mkdir()
        (self.comfy / "main.py").write_text("# comfy\n", encoding="utf-8")
        (self.comfy / "folder_paths.py").write_text("# paths\n", encoding="utf-8")

    def test_default_and_optional_models_selection(self):
        default_targets = [m.target_rel for m in hs.selected_models()]
        self.assertEqual(
            default_targets,
            [
                "diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors",
                "text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors",
                "vae/ltx-2.5-video-vae-bf16.safetensors",
                "vae/ltx-2.5-audio-vae-bf16.safetensors",
                "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
                "text_encoders/qwen3-vl-4b-heretic_int8_dynamic_convrot.safetensors",
                "loras/head_swap_ltx25_r128_v1.1.safetensors",
            ],
        )

        with_r64 = [m.target_rel for m in hs.selected_models(include_r64=True)]
        self.assertIn("loras/head_swap_ltx25_r64_v1.1.safetensors", with_r64)
        self.assertEqual(len(with_r64), 8)

        with_all = [m.target_rel for m in hs.selected_models(include_r64=True, include_pixel_upscaler_lora=True)]
        self.assertIn("loras/ltx-2.5-22b-ic-lora-pixel-spatial-upscaler-x2-1.0.safetensors", with_all)
        self.assertEqual(len(with_all), 9)

    def test_filter_pip_packages_protects_torch_and_deduplicates_opencv(self):
        raw = [
            "torch",
            "numpy",
            "Pillow",
            "opencv-python",
            "pillow>=10.3.0",
            "color-matcher",
            "opencv-python-headless",
            "imageio-ffmpeg",
            "transformers>=4.55.0",
            "scipy",
        ]
        # Case 1: torch & cv2 already installed (typical Google Colab)
        installed_colab = lambda mod: mod in {"torch", "cv2"}
        filtered_colab = hs.filter_pip_packages(raw, module_installed=installed_colab)
        self.assertNotIn("torch", filtered_colab)
        self.assertNotIn("opencv-python", filtered_colab)
        self.assertNotIn("opencv-python-headless", filtered_colab)
        self.assertIn("transformers>=4.55.0", filtered_colab)
        self.assertIn("imageio-ffmpeg", filtered_colab)
        self.assertIn("color-matcher", filtered_colab)

        # Case 2: fresh env without torch or cv2 -> installs torch once and only one opencv package
        filtered_fresh = hs.filter_pip_packages(raw, module_installed=lambda mod: False)
        self.assertIn("torch", filtered_fresh)
        self.assertIn("opencv-python", filtered_fresh)
        self.assertNotIn("opencv-python-headless", filtered_fresh)

    def test_normalize_real_workflow_matches_all_active_downloaded_models(self):
        repo_workflow = hs.SCRIPT_DIR / hs.WORKFLOW_FILENAME
        self.assertTrue(repo_workflow.is_file(), f"Missing {repo_workflow}")
        raw = json.loads(repo_workflow.read_text(encoding="utf-8"))
        normalized = hs.normalize_workflow_data(raw)

        nodes_by_id = {n["id"]: n for n in normalized["nodes"]}
        # Node #610 LoRA filename & stale LTX-2.3 metadata fixed
        node_610 = nodes_by_id[610]
        self.assertEqual(node_610["widgets_values"][0], hs.HEADSWAP_LORA_CANONICAL)
        self.assertEqual(node_610["properties"]["models"][0]["name"], hs.HEADSWAP_LORA_CANONICAL)
        self.assertEqual(node_610["properties"]["models"][0]["directory"], "loras")

        # Node #607 Qwen3-VL metadata fixed
        node_607 = nodes_by_id[607]
        self.assertEqual(node_607["widgets_values"][0], hs.QWEN_VL_FILENAME)
        self.assertEqual(node_607["properties"]["models"][0]["name"], hs.QWEN_VL_FILENAME)

        # Bypassed Node #646 stripped of local 'Downloads/' prefix and has no missing-model popup prop
        node_646 = nodes_by_id[646]
        self.assertEqual(node_646["mode"], 4)
        self.assertEqual(node_646["widgets_values"][0], hs.PIXEL_UPSCALER_FILENAME)
        self.assertNotIn("models", node_646.get("properties", {}))

        # Every active model loader widget in normalized workflow is covered by default MODELS
        downloaded_targets = {m.target_rel for m in hs.selected_models()}
        loader_dirs = {
            "UNETLoader": "diffusion_models",
            "CLIPLoader": "text_encoders",
            "VAELoader": "vae",
            "LatentUpscaleModelLoader": "latent_upscale_models",
            "LoraLoaderModelOnly": "loras",
        }
        for node in normalized["nodes"]:
            if node.get("mode", 0) != 0:
                continue
            folder = loader_dirs.get(node.get("type"))
            if not folder:
                continue
            filename = node["widgets_values"][0]
            self.assertIn(f"{folder}/{filename}", downloaded_targets)

    def test_install_workflow_writes_normalized_file_to_comfy_user_dir(self):
        installed = hs.install_workflow(self.comfy)
        self.assertEqual(installed, self.comfy / "user/default/workflows" / hs.WORKFLOW_FILENAME)
        self.assertTrue(installed.is_file())
        parsed = json.loads(installed.read_text(encoding="utf-8"))
        nodes_by_id = {n["id"]: n for n in parsed["nodes"]}
        self.assertEqual(nodes_by_id[610]["widgets_values"][0], hs.HEADSWAP_LORA_CANONICAL)

    def test_install_custom_nodes_clones_and_installs_combined_requirements(self):
        commands = []

        def fake_run_cmd(cmd, cwd=None, env=None, check=True):
            commands.append((cmd, cwd))
            if cmd[:2] == ["git", "clone"]:
                dest = Path(cmd[-1])
                dest.mkdir(parents=True, exist_ok=True)
                (dest / ".git").mkdir()
                (dest / "__init__.py").write_text("# init\n", encoding="utf-8")
                if dest.name == "ComfyUI-BFSNodes":
                    (dest / "requirements.txt").write_text("torch\nlibrosa\nopencv-python\n", encoding="utf-8")
                elif dest.name == "ComfyUI-KJNodes":
                    (dest / "requirements.txt").write_text("color-matcher\nopencv-python-headless\n", encoding="utf-8")
                elif dest.name == "ComfyUI-VideoHelperSuite":
                    (dest / "requirements.txt").write_text("opencv-python\nimageio-ffmpeg\n", encoding="utf-8")

        with mock.patch.object(hs, "run_cmd", side_effect=fake_run_cmd), \
             mock.patch.object(hs.importlib.util, "find_spec", side_effect=lambda mod: object() if mod == "torch" else None):
            hs.install_custom_nodes(self.comfy, update=False)

        git_clones = [c[0] for c in commands if c[0][:2] == ["git", "clone"]]
        self.assertEqual(len(git_clones), 3)
        pip_calls = [c[0] for c in commands if c[0][:3] == [sys.executable, "-m", "pip"]]
        self.assertEqual(len(pip_calls), 1)
        installed_pkgs = pip_calls[0][4:]
        self.assertNotIn("torch", installed_pkgs)
        self.assertIn("librosa", installed_pkgs)
        self.assertIn("color-matcher", installed_pkgs)
        self.assertIn("imageio-ffmpeg", installed_pkgs)
        self.assertIn("transformers>=4.55.0", installed_pkgs)
        self.assertIn("scipy", installed_pkgs)
        self.assertIn("opencv-python", installed_pkgs)
        self.assertNotIn("opencv-python-headless", installed_pkgs)

    def test_download_models_stages_verifies_aliases_and_skips_second_run(self):
        sample = make_safetensors_bytes(b"\x01" * 64)
        sample_sha = hashlib.sha256(sample).hexdigest()
        fake_models = (
            hs.ModelSpec(
                repo="Lightricks/LTX-2.5",
                revision="rev1",
                gated=True,
                repo_file="diffusion_models/main.safetensors",
                target_rel="diffusion_models/main.safetensors",
                expected_size=len(sample),
            ),
            hs.ModelSpec(
                repo="Alissonerdx/BFS-Best-Face-Swap-Video",
                revision="rev2",
                gated=False,
                repo_file="ltx-2.5/head_swap_ltx25_r128_v1.1.safetensors",
                target_rel="loras/head_swap_ltx25_r128_v1.1.safetensors",
                expected_size=len(sample),
                sha256=sample_sha,
                aliases=("loras/head_swap_ltx25_v1_1_r128.safetensors",),
            ),
        )
        commands = []

        def fake_subproc(cmd, env=None, check=False, **kwargs):
            commands.append(cmd)
            staging = Path(cmd[cmd.index("--local-dir") + 1])
            rel = cmd[3]
            out = staging / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(sample)
            return mock.Mock(returncode=0)

        with mock.patch.object(hs, "MODELS", fake_models), \
             mock.patch.object(hs, "hf_command", return_value="hf"), \
             mock.patch.object(hs, "login_env", return_value={}) as login, \
             mock.patch.object(hs.subprocess, "run", side_effect=fake_subproc):
            hs.download_models(self.comfy)

        login.assert_called_once_with("hf", gated_repos=["Lightricks/LTX-2.5"])
        self.assertEqual(len(commands), 2)
        self.assertTrue((self.comfy / "models/diffusion_models/main.safetensors").is_file())
        self.assertTrue((self.comfy / "models/loras/head_swap_ltx25_r128_v1.1.safetensors").is_file())
        self.assertFalse((self.comfy / "models/diffusion_models/.headswap-ltx25-download").exists())

        # Second run skips both cleanly without calling hf_command
        with mock.patch.object(hs, "MODELS", fake_models), \
             mock.patch.object(hs, "hf_command") as hf_cmd:
            hs.download_models(self.comfy)
        hf_cmd.assert_not_called()

    def test_launch_or_restart_preserves_saved_tunnel_and_restarts_running_stack(self):
        prov = self.comfy / ".provisioning"
        prov.mkdir(parents=True)
        (prov / "state.json").write_text(json.dumps({"tunnel": "ngrok"}), encoding="utf-8")
        args = hs.parse_args(["--dir", str(self.comfy)])
        calls = []

        with mock.patch.object(hs, "is_linux", return_value=True), \
             mock.patch.object(hs, "is_stack_running", return_value=True), \
             mock.patch.object(hs, "run_cmd", side_effect=lambda cmd, **kw: calls.append(cmd)):
            hs.launch_or_restart_comfyui(self.comfy, args)

        self.assertEqual(len(calls), 2)
        self.assertIn("--stop", calls[0])
        self.assertIn("--skip-install", calls[1])
        self.assertEqual(calls[1][calls[1].index("--tunnel") + 1], "ngrok")

    def test_verify_installation_detects_missing_and_passes_when_complete(self):
        sample = make_safetensors_bytes(b"\x02" * 32)
        fake_models = (
            hs.ModelSpec(
                repo="r",
                revision="rev",
                gated=False,
                repo_file="a.safetensors",
                target_rel="loras/a.safetensors",
                expected_size=len(sample),
            ),
        )
        with mock.patch.object(hs, "MODELS", fake_models):
            missing = hs.verify_installation(self.comfy)
            self.assertGreaterEqual(len(missing), 5)

            for node in hs.CUSTOM_NODES:
                ndir = self.comfy / "custom_nodes" / node.name
                ndir.mkdir(parents=True, exist_ok=True)
                (ndir / "__init__.py").write_text("", encoding="utf-8")
            target = self.comfy / "models/loras/a.safetensors"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(sample)
            hs.install_workflow(self.comfy)

            self.assertEqual(hs.verify_installation(self.comfy), [])

    def test_dry_run_exits_cleanly(self):
        hs.main(["--dir", str(self.comfy), "--dry-run"])


if __name__ == "__main__":
    unittest.main()
