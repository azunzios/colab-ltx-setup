#!/usr/bin/env python3
"""Full setup ComfyUI Head Swap LTX-2.5 (v1.1) untuk Google Colab A100 / Linux.

Menyiapkan semuanya hingga langsung siap pakai:
1. ComfyUI + ComfyUI-Manager + ffmpeg
2. Custom nodes wajib (ComfyUI-BFSNodes, ComfyUI-KJNodes, ComfyUI-VideoHelperSuite) + dependensi Python
3. Semua model LTX-2.5 INT8 ConvRot, VAE BF16, Latent Upscaler 2x, Qwen3-VL-4B-Heretic Auto-Prompt,
   dan BFS Head Swap LoRA v1.1 r128 (termasuk alias kompatibilitas untuk workflow drag-and-drop)
4. Workflow workflow_ltx2.5_v1.1_head_swap_drag_and_drop.json terpasang & dinormalisasi di
   ComfyUI/user/default/workflows/
5. Menjalankan (atau me-restart) ComfyUI + Dashboard + Tunnel melalui setup_comfyui.py
"""

import argparse
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import urllib.request


SCRIPT_DIR = Path(__file__).resolve().parent
SETUP_COMFYUI_SCRIPT = SCRIPT_DIR / "setup_comfyui.py"

WORKFLOW_FILENAME = "workflow_ltx2.5_v1.1_head_swap_drag_and_drop.json"
WORKFLOW_REPO_PATH = f"workflows/{WORKFLOW_FILENAME}"

LTX_REPO = ("Lightricks/LTX-2.5", "69ecadd4932572caf956135d41cbcdbd697aa442", True)
BFS_REPO = ("Alissonerdx/BFS-Best-Face-Swap-Video", "d0adb5394c6a1b05f2245ec33cb91051a8000853", False)
QWEN_VL_REPO = ("ethanfel/Qwen3-VL-4B-Heretic-ComfyUI-ConvRot-INT8", "c4ac8d85ae7399f2479c8971bb94d3bb6325d02e", False)
PIXEL_UPSCALER_REPO = ("Lightricks/LTX-2.5-22b-IC-LoRA-Pixel-Spatial-Upscaler", "0d85601add8298d431507144d370c9aa00ac7863", True)

HEADSWAP_LORA_CANONICAL = "head_swap_ltx25_r128_v1.1.safetensors"
HEADSWAP_LORA_LEGACY_WIDGET = "head_swap_ltx25_v1_1_r128.safetensors"
QWEN_VL_FILENAME = "qwen3-vl-4b-heretic_int8_dynamic_convrot.safetensors"
PIXEL_UPSCALER_FILENAME = "ltx-2.5-22b-ic-lora-pixel-spatial-upscaler-x2-1.0.safetensors"

TUNNEL_CHOICES = ("auto", "cloudflare", "pinggy", "localtunnel", "ngrok")
DASHBOARD_TUNNEL_CHOICES = (*TUNNEL_CHOICES, "none")


@dataclass(frozen=True)
class CustomNodeSpec:
    name: str
    repo_url: str
    extra_packages: tuple[str, ...] = ()


@dataclass(frozen=True)
class ModelSpec:
    repo: str
    revision: str
    gated: bool
    repo_file: str
    target_rel: str
    expected_size: int
    sha256: str | None = None
    tag: str = "required"
    aliases: tuple[str, ...] = ()


CUSTOM_NODES = (
    CustomNodeSpec(
        name="ComfyUI-BFSNodes",
        repo_url="https://github.com/alisson-anjos/ComfyUI-BFSNodes.git",
        # pyproject.toml BFSNodes mensyaratkan transformers>=4.55.0 & scipy selain requirements.txt
        extra_packages=("transformers>=4.55.0", "scipy"),
    ),
    CustomNodeSpec(
        name="ComfyUI-KJNodes",
        repo_url="https://github.com/kijai/ComfyUI-KJNodes.git",
    ),
    CustomNodeSpec(
        name="ComfyUI-VideoHelperSuite",
        repo_url="https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git",
    ),
)

MODELS = (
    ModelSpec(
        repo=LTX_REPO[0],
        revision=LTX_REPO[1],
        gated=LTX_REPO[2],
        repo_file="diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors",
        target_rel="diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors",
        expected_size=21504034224,
    ),
    ModelSpec(
        repo=LTX_REPO[0],
        revision=LTX_REPO[1],
        gated=LTX_REPO[2],
        repo_file="text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors",
        target_rel="text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors",
        expected_size=15372969374,
    ),
    ModelSpec(
        repo=LTX_REPO[0],
        revision=LTX_REPO[1],
        gated=LTX_REPO[2],
        repo_file="vae/ltx-2.5-video-vae-bf16.safetensors",
        target_rel="vae/ltx-2.5-video-vae-bf16.safetensors",
        expected_size=1472223346,
    ),
    ModelSpec(
        repo=LTX_REPO[0],
        revision=LTX_REPO[1],
        gated=LTX_REPO[2],
        repo_file="vae/ltx-2.5-audio-vae-bf16.safetensors",
        target_rel="vae/ltx-2.5-audio-vae-bf16.safetensors",
        expected_size=364866540,
    ),
    ModelSpec(
        repo=LTX_REPO[0],
        revision=LTX_REPO[1],
        gated=LTX_REPO[2],
        repo_file="latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
        target_rel="latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
        expected_size=995778752,
    ),
    ModelSpec(
        repo=QWEN_VL_REPO[0],
        revision=QWEN_VL_REPO[1],
        gated=QWEN_VL_REPO[2],
        repo_file=QWEN_VL_FILENAME,
        target_rel=f"text_encoders/{QWEN_VL_FILENAME}",
        expected_size=4836924472,
        sha256="c766f6f078bbfe7474699faaceb9484251b0c7c8dd4bf2d5730b320feca54778",
    ),
    ModelSpec(
        repo=BFS_REPO[0],
        revision=BFS_REPO[1],
        gated=BFS_REPO[2],
        repo_file=f"ltx-2.5/{HEADSWAP_LORA_CANONICAL}",
        target_rel=f"loras/{HEADSWAP_LORA_CANONICAL}",
        expected_size=2466809120,
        sha256="0f0338394e426ea3d988401d6303fdedcc93d226a504236d2001533e1c8c1de0",
        # Workflow upstream mereferensikan head_swap_ltx25_v1_1_r128.safetensors di Node #610.
        # Symlink ini memastikan drag-and-drop JSON mentah maupun workflow terpasang langsung berjalan.
        aliases=(f"loras/{HEADSWAP_LORA_LEGACY_WIDGET}",),
    ),
    ModelSpec(
        repo=BFS_REPO[0],
        revision=BFS_REPO[1],
        gated=BFS_REPO[2],
        repo_file="ltx-2.5/head_swap_ltx25_r64_v1.1.safetensors",
        target_rel="loras/head_swap_ltx25_r64_v1.1.safetensors",
        expected_size=1233678648,
        sha256="a47dd09d7a04bd281b6650b4f9387a41dc3999a0659e77b1b37f878ac5069a89",
        tag="r64",
    ),
    ModelSpec(
        repo=PIXEL_UPSCALER_REPO[0],
        revision=PIXEL_UPSCALER_REPO[1],
        gated=PIXEL_UPSCALER_REPO[2],
        repo_file=PIXEL_UPSCALER_FILENAME,
        target_rel=f"loras/{PIXEL_UPSCALER_FILENAME}",
        expected_size=327322640,
        tag="pixel_upscaler",
    ),
)

_PROTECTED_UNPINNED = {
    "torch": "torch",
    "torchvision": "torchvision",
    "torchaudio": "torchaudio",
}
_REQ_NAME_RE = re.compile(r"^\s*([A-Za-z0-9_.-]+)(.*)$")


def log_info(message):
    print(f"[INFO] {message}", flush=True)


def log_warn(message):
    print(f"[WARN] {message}", flush=True)


def log_step(index, total, message):
    print(f"\n[{index}/{total}] {message}", flush=True)


def run_cmd(cmd, cwd=None, env=None, check=True):
    log_info(shlex.join(map(str, cmd)))
    return subprocess.run(cmd, cwd=cwd, env=env, check=check)


def is_colab():
    return Path("/content").is_dir() or any(
        key in os.environ for key in ("COLAB_RELEASE_TAG", "COLAB_GPU", "COLAB_BACKEND_VERSION")
    )


def is_linux():
    return os.name == "posix" and platform.system() == "Linux"


def path_from_text(value):
    return Path(os.path.expandvars(str(value).strip().strip('"').strip("'"))).expanduser().resolve()


def portable_candidates(base):
    return (
        base,
        base / "ComfyUI",
        base / "comfyui",
        base / "ComfyUI_windows_portable" / "ComfyUI",
    )


def is_comfy_root(path):
    try:
        if not path.is_dir():
            return False
        if (path / "main.py").is_file() and (path / "folder_paths.py").is_file():
            return True
        return (path / "models").is_dir() and (path / "custom_nodes").is_dir()
    except OSError:
        return False


def colab_paths():
    content = Path("/content")
    yield content / "ComfyUI"
    yield content / "comfyui"
    if content.is_dir():
        try:
            for entry in sorted(content.iterdir()):
                if not entry.is_dir() or entry.name.startswith("."):
                    continue
                state_file = entry / ".provisioning" / "state.json"
                if state_file.is_file():
                    try:
                        data = json.loads(state_file.read_text(encoding="utf-8"))
                        if isinstance(data, dict) and isinstance(data.get("comfy_dir"), str) and data["comfy_dir"]:
                            yield path_from_text(data["comfy_dir"])
                    except (OSError, ValueError):
                        pass
                yield entry
        except OSError:
            pass
    for drive_root in (content / "drive/MyDrive", content / "drive/My Drive"):
        if drive_root.is_dir():
            yield drive_root / "ComfyUI"
            yield drive_root / "comfyui"


def detect_existing_comfy_root():
    if configured := os.environ.get("COMFYUI_DIR"):
        for candidate in portable_candidates(path_from_text(configured)):
            if is_comfy_root(candidate):
                return candidate

    cwd = Path.cwd()
    candidates = []
    if is_colab():
        candidates.extend(colab_paths())
    candidates.extend(portable_candidates(cwd))
    candidates.extend(portable_candidates(SCRIPT_DIR))
    for base in (*cwd.parents, *SCRIPT_DIR.parents, Path("/content"), Path("/workspace")):
        if base != Path(base.anchor):
            candidates.extend(portable_candidates(base))

    seen = set()
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        if is_comfy_root(resolved):
            return resolved
    return None


def resolve_comfy_dir(explicit, must_exist=False):
    if explicit:
        requested = path_from_text(explicit)
        for candidate in portable_candidates(requested):
            if is_comfy_root(candidate):
                return candidate
        if must_exist:
            raise RuntimeError(f"Direktori ComfyUI tidak valid: {explicit}")
        return requested

    if existing := detect_existing_comfy_root():
        return existing

    if must_exist:
        raise RuntimeError(
            "Direktori ComfyUI tidak ditemukan. Lepaskan --skip-comfyui untuk memasang otomatis "
            "atau tentukan --dir PATH."
        )
    if Path("/content").is_dir():
        return Path("/content/ComfyUI")
    return (Path.cwd() / "ComfyUI").resolve()


def format_gb(num_bytes):
    return f"{num_bytes / (1024 ** 3):.2f} GiB"


def detect_gpu_info():
    """Return list of (gpu_name, total_vram_mib) from nvidia-smi, or empty list."""
    if not shutil.which("nvidia-smi"):
        return []
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode != 0:
            return []
        gpus = []
        for line in result.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                try:
                    gpus.append((parts[0], int(float(parts[1]))))
                except ValueError:
                    gpus.append((parts[0], 0))
        return gpus
    except (OSError, subprocess.TimeoutExpired):
        return []


def print_gpu_advice():
    gpus = detect_gpu_info()
    if not gpus:
        log_warn("GPU NVIDIA belum terdeteksi lewat nvidia-smi. Pastikan runtime Colab menggunakan GPU A100.")
        return
    for name, mib in gpus:
        gib = mib / 1024 if mib else 0.0
        log_info(f"GPU terdeteksi: {name} ({gib:.1f} GiB VRAM)")
        if mib and mib < 23000:
            log_warn(
                f"VRAM {gib:.1f} GiB cukup sempit untuk LTX-2.5 22B INT8 (~20 GiB). "
                "Disarankan Google Colab A100 (40GB/80GB) atau turunkan megapixels di ResolutionSelector."
            )
        elif mib >= 38000:
            log_info("VRAM sangat cocok untuk workflow Head Swap LTX-2.5 v1.1 (A100 ready).")


def load_provisioning_state(comfy_dir):
    state_path = comfy_dir / ".provisioning" / "state.json"
    if not state_path.is_file():
        return {}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def process_identity(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if fields[0] == "Z" else fields[19]
    except (FileNotFoundError, ProcessLookupError, IndexError, OSError):
        return None


def is_stack_running(comfy_dir):
    if not is_linux():
        return False
    state = load_provisioning_state(comfy_dir)
    services = state.get("services")
    if not isinstance(services, dict):
        return False
    for entry in services.values():
        if isinstance(entry, dict) and entry.get("identity") and entry.get("pid"):
            if process_identity(entry["pid"]) == entry["identity"]:
                return True
    return False


def ensure_ffmpeg():
    if shutil.which("ffmpeg"):
        return True
    if is_linux() and hasattr(os, "geteuid") and os.geteuid() == 0 and shutil.which("apt-get"):
        log_info("ffmpeg belum tersedia; mencoba memasang lewat apt-get...")
        try:
            subprocess.run(["apt-get", "update", "-qq"], check=True)
            subprocess.run(["apt-get", "install", "-y", "-qq", "ffmpeg"], check=True)
            if shutil.which("ffmpeg"):
                log_info("ffmpeg berhasil dipasang.")
                return True
        except (OSError, subprocess.CalledProcessError) as exc:
            log_warn(f"Gagal memasang ffmpeg via apt-get ({exc}); VideoHelperSuite akan memakai imageio-ffmpeg.")
            return False
    log_warn("ffmpeg tidak ditemukan di PATH; VideoHelperSuite akan mengandalkan imageio-ffmpeg.")
    return False


def ensure_comfyui(comfy_dir, args):
    installed = (comfy_dir / "main.py").is_file()
    if args.skip_comfyui:
        if not installed:
            raise RuntimeError(f"main.py tidak ditemukan di {comfy_dir}. Hapus --skip-comfyui untuk memasang ComfyUI.")
        log_info(f"Melewati instalasi ComfyUI (--skip-comfyui): {comfy_dir}")
        return

    if installed and not args.update:
        log_info(f"ComfyUI sudah terpasang di {comfy_dir} (gunakan --update untuk memperbarui ke versi terbaru).")
        if importlib.util.find_spec("comfy_kitchen") is None:
            log_warn("Paket comfy-kitchen belum terdeteksi; menjalankan pip install requirements ComfyUI...")
            req = comfy_dir / "requirements.txt"
            if req.is_file():
                run_cmd([sys.executable, "-m", "pip", "install", "-r", str(req)], cwd=comfy_dir)
        return

    if is_linux() and SETUP_COMFYUI_SCRIPT.is_file():
        if is_stack_running(comfy_dir):
            log_info("Menghentikan sementara layanan ComfyUI sebelum pembaruan...")
            run_cmd([sys.executable, str(SETUP_COMFYUI_SCRIPT), "--dir", str(comfy_dir), "--stop"])
        cmd = [
            sys.executable,
            str(SETUP_COMFYUI_SCRIPT),
            "--dir",
            str(comfy_dir),
            "--install-only",
            "--tunnel",
            args.tunnel or "cloudflare",
            "--dashboard-tunnel",
            args.dashboard_tunnel,
        ]
        if args.update:
            cmd.append("--update")
        if args.no_manager:
            cmd.append("--no-manager")
        run_cmd(cmd)
        return

    # Fallback mandiri (mis. saat dijalankan tanpa setup_comfyui.py atau di luar Linux dengan --no-start)
    comfy_dir.parent.mkdir(parents=True, exist_ok=True)
    if not installed:
        run_cmd(["git", "clone", "https://github.com/comfyanonymous/ComfyUI.git", str(comfy_dir)])
    elif args.update:
        run_cmd(["git", "pull", "--ff-only"], cwd=comfy_dir)
    if not (comfy_dir / "main.py").is_file():
        raise RuntimeError(f"main.py tidak ditemukan di {comfy_dir}")
    run_cmd([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], cwd=comfy_dir)
    if not args.no_manager:
        manager = comfy_dir / "custom_nodes" / "ComfyUI-Manager"
        manager.parent.mkdir(parents=True, exist_ok=True)
        if not manager.exists():
            run_cmd(["git", "clone", "https://github.com/ltdrdata/ComfyUI-Manager.git", str(manager)])
        elif args.update:
            run_cmd(["git", "pull", "--ff-only"], cwd=manager)
        if (manager / "requirements.txt").is_file():
            run_cmd([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], cwd=manager)


def parse_requirements_lines(lines):
    """Ambil entri pip bersih dari baris requirements.txt."""
    specs = []
    for raw in lines:
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        specs.append(line)
    return specs


def filter_pip_packages(raw_specs, module_installed=None):
    """Deduplikasi dan cegah bentrok PyTorch CUDA / dual OpenCV saat instalasi custom nodes."""
    if module_installed is None:
        module_installed = lambda mod: importlib.util.find_spec(mod) is not None

    cv2_already_installed = module_installed("cv2")
    selected = []
    seen = set()
    has_opencv_spec = False

    for spec in raw_specs:
        if spec.startswith("-"):
            if spec not in seen:
                seen.add(spec)
                selected.append(spec)
            continue

        match = _REQ_NAME_RE.match(spec)
        if not match:
            if spec not in seen:
                seen.add(spec)
                selected.append(spec)
            continue

        pkg_name = match.group(1).lower().replace("_", "-")
        constraint = match.group(2).strip()
        unpinned = not constraint

        # Jangan timpa PyTorch CUDA bawaan Colab jika sudah terpasang dan requirements tidak memaksa versi.
        if pkg_name in _PROTECTED_UNPINNED and unpinned and module_installed(_PROTECTED_UNPINNED[pkg_name]):
            continue

        # Hindari instalasi ganda opencv-python + opencv-python-headless di direktori cv2 yang sama.
        if pkg_name in ("opencv-python", "opencv-python-headless"):
            if unpinned and (cv2_already_installed or has_opencv_spec):
                continue
            has_opencv_spec = True

        key = spec.lower()
        if key not in seen:
            seen.add(key)
            selected.append(spec)
    return selected


def install_custom_nodes(comfy_dir, update=False):
    custom_nodes_dir = comfy_dir / "custom_nodes"
    custom_nodes_dir.mkdir(parents=True, exist_ok=True)
    raw_requirements = []

    for node in CUSTOM_NODES:
        target = custom_nodes_dir / node.name
        if not target.exists():
            log_info(f"Mengkloning custom node {node.name}...")
            run_cmd(["git", "clone", "--depth", "1", node.repo_url, str(target)])
        else:
            if not (target / ".git").exists():
                raise RuntimeError(
                    f"Folder {target} sudah ada tetapi bukan repositori git. "
                    "Hapus/pindahkan folder tersebut lalu jalankan ulang."
                )
            if update:
                log_info(f"Memperbarui custom node {node.name}...")
                run_cmd(["git", "pull", "--ff-only"], cwd=target)
            else:
                log_info(f"Custom node {node.name} sudah terpasang (gunakan --update untuk memperbarui).")

        req_file = target / "requirements.txt"
        if req_file.is_file():
            raw_requirements.extend(parse_requirements_lines(req_file.read_text(encoding="utf-8").splitlines()))
        raw_requirements.extend(node.extra_packages)

    packages = filter_pip_packages(raw_requirements)
    if packages:
        log_info(f"Memasang dependensi Python custom nodes ({len(packages)} paket)...")
        run_cmd([sys.executable, "-m", "pip", "install", *packages])


def hf_cli_ready(hf):
    path = Path(hf)
    if not path.is_file():
        return False
    try:
        result = subprocess.run([str(path), "auth", "login", "--help"], capture_output=True, text=True, timeout=30)
        return result.returncode == 0 and "--format" in result.stdout
    except (OSError, subprocess.TimeoutExpired):
        return False


def hf_command(root):
    bin_dir = "Scripts" if os.name == "nt" else "bin"
    executable = "hf.exe" if os.name == "nt" else "hf"
    provisioned = root / ".provisioning/hf-tools" / bin_dir / executable
    if hf_cli_ready(provisioned):
        return str(provisioned)
    if system_hf := shutil.which("hf"):
        if hf_cli_ready(system_hf):
            return system_hf
    tools = root / ".provisioning/hf-tools"
    hf = tools / bin_dir / executable
    log_info("Menyiapkan Hugging Face CLI di environment terpisah...")
    run_cmd([sys.executable, "-m", "venv", "--without-pip", str(tools)])
    python = tools / bin_dir / ("python.exe" if os.name == "nt" else "python")
    uv = shutil.which("uv")
    installer = (
        [uv, "--no-config", "pip", "install", "--python", str(python)]
        if uv
        else [sys.executable, "-m", "pip", "--python", str(python), "install"]
    )
    run_cmd([*installer, "--upgrade", "huggingface_hub>=1.20.1"])
    if not hf_cli_ready(hf):
        raise RuntimeError(f"HF CLI belum siap setelah instalasi di {tools}.")
    return str(hf)


def login_env(hf, gated_repos):
    env = os.environ.copy()
    env.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "0")
    if not gated_repos:
        return env
    whoami = [hf, "auth", "whoami"]
    if subprocess.run(whoami, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
        return env
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_DISABLE_IMPLICIT_TOKEN"):
        env.pop(key, None)
    if subprocess.run(whoami, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
        return env
    log_info("Repo gated memerlukan login Hugging Face.")
    for repo in sorted(set(gated_repos)):
        log_info(f"Pastikan akun HF Anda sudah menyetujui lisensi di: https://huggingface.co/{repo}")
    subprocess.run([hf, "auth", "login", "--force", "--format", "agent"], env=env, check=True)
    subprocess.run(whoami, env=env, check=True)
    return env


def valid_safetensors_header(path):
    try:
        file_size = path.stat().st_size
        if file_size < 16:
            return False
        with path.open("rb") as handle:
            raw_len = handle.read(8)
            if len(raw_len) != 8:
                return False
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len == 0 or header_len > 100 * 1024 * 1024 or 8 + header_len > file_size:
                return False
            header_bytes = handle.read(header_len)
        header = json.loads(header_bytes.decode("utf-8"))
        return isinstance(header, dict) and bool(header)
    except (OSError, UnicodeError, ValueError, struct.error):
        return False


def matches_model(path, expected_size, checksum=None, verify_sha256=True):
    if not path.is_file():
        return False
    if expected_size is not None and path.stat().st_size != expected_size:
        return False
    if not valid_safetensors_header(path):
        return False
    if checksum and verify_sha256:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest() == checksum
    return True


def find_staged_file(staging, repo_file):
    direct = staging / repo_file
    if direct.is_file():
        return direct
    flat = staging / PurePosixPath(repo_file).name
    if flat.is_file():
        return flat
    name = PurePosixPath(repo_file).name
    candidates = [
        p for p in staging.rglob(name)
        if p.is_file() and not any(part.startswith(".") for part in p.relative_to(staging).parts)
    ]
    if len(candidates) == 1:
        return candidates[0]
    raise RuntimeError(f"File hasil unduhan {name} tidak ditemukan di {staging}.")


def selected_models(include_r64=False, include_pixel_upscaler_lora=False):
    result = []
    for spec in MODELS:
        if spec.tag == "r64" and not include_r64:
            continue
        if spec.tag == "pixel_upscaler" and not include_pixel_upscaler_lora:
            continue
        result.append(spec)
    return tuple(result)


def ensure_model_aliases(models_dir, spec):
    target = models_dir / spec.target_rel
    if not target.is_file():
        return
    for alias_rel in spec.aliases:
        alias = models_dir / alias_rel
        alias.parent.mkdir(parents=True, exist_ok=True)
        if alias.is_symlink():
            try:
                if alias.resolve() == target.resolve():
                    continue
            except OSError:
                pass
            alias.unlink(missing_ok=True)
        elif alias.exists():
            continue
        relative_target = os.path.relpath(target, start=alias.parent)
        try:
            alias.symlink_to(relative_target)
            log_info(f"Symlink kompatibilitas dibuat: models/{alias_rel} -> {relative_target}")
        except OSError as exc:
            log_warn(
                f"Tidak dapat membuat symlink models/{alias_rel} ({exc}). "
                "Workflow yang dipasang di user/default/workflows sudah memakai nama file resmi."
            )


def download_models(root, include_r64=False, include_pixel_upscaler_lora=False, use_main=False, skip_sha256=False):
    models_dir = root / "models"
    items = selected_models(
        include_r64=include_r64,
        include_pixel_upscaler_lora=include_pixel_upscaler_lora,
    )
    pending = []
    for spec in items:
        effective_revision = "main" if use_main else spec.revision
        effective_size = None if use_main else spec.expected_size
        effective_sha = None if use_main else spec.sha256
        target = models_dir / spec.target_rel
        if target.is_file():
            print(f"Memeriksa models/{spec.target_rel}...", flush=True)
            if matches_model(target, effective_size, effective_sha, verify_sha256=not skip_sha256):
                print("  Sudah lengkap dan valid, dilewati.", flush=True)
                ensure_model_aliases(models_dir, spec)
                continue
            print("  File tidak lengkap/berubah, akan diunduh ulang.", flush=True)
        pending.append((spec, effective_revision, effective_size, effective_sha))

    if not pending:
        log_info("Semua model Head Swap LTX-2.5 sudah lengkap dan terverifikasi.")
        return

    needed_bytes = sum(spec.expected_size for spec, *_ in pending)
    try:
        free_bytes = shutil.disk_usage(root).free
        log_info(f"Ruang disk tersedia: {format_gb(free_bytes)} | Perkiraan unduhan: {format_gb(needed_bytes)}")
        if free_bytes < needed_bytes:
            log_warn(
                f"Ruang disk tersedia ({format_gb(free_bytes)}) lebih kecil dari perkiraan unduhan "
                f"({format_gb(needed_bytes)}). Kosongkan ruang di {root} sebelum melanjutkan jika gagal."
            )
    except OSError:
        pass

    gated_repos = [spec.repo for spec, *_ in pending if spec.gated]
    hf = hf_command(root)
    env = login_env(hf, gated_repos=gated_repos)

    total = len(pending)
    for index, (spec, revision, expected_size, checksum) in enumerate(pending, 1):
        target = models_dir / spec.target_rel
        target.parent.mkdir(parents=True, exist_ok=True)
        staging = target.parent / ".headswap-ltx25-download"
        staging.mkdir(parents=True, exist_ok=True)
        command = [
            hf, "download", spec.repo, spec.repo_file,
            "--revision", revision,
            "--local-dir", str(staging),
        ]
        print(
            f"\n[{index}/{total}] Mengunduh {spec.repo}/{spec.repo_file} "
            f"({format_gb(spec.expected_size)}) -> models/{spec.target_rel}",
            flush=True,
        )
        try:
            subprocess.run(command, env=env, check=True)
        except subprocess.CalledProcessError as exc:
            if spec.gated:
                raise RuntimeError(
                    f"Gagal mengunduh {spec.repo_file} dari {spec.repo}. "
                    f"Pastikan Anda sudah login HF dan menyetujui akses di https://huggingface.co/{spec.repo}"
                ) from exc
            raise
        staged = find_staged_file(staging, spec.repo_file)
        if not matches_model(staged, expected_size, checksum, verify_sha256=not skip_sha256):
            print("  Verifikasi gagal, mencoba unduh ulang (--force-download)...", flush=True)
            subprocess.run([*command, "--force-download"], env=env, check=True)
            staged = find_staged_file(staging, spec.repo_file)
            if not matches_model(staged, expected_size, checksum, verify_sha256=not skip_sha256):
                raise RuntimeError(f"Verifikasi safetensors/ukuran/SHA-256 gagal untuk {spec.repo_file}.")
        staged.replace(target)
        shutil.rmtree(staging, ignore_errors=True)
        ensure_model_aliases(models_dir, spec)
        print(f"  Tersimpan & terverifikasi: {target}", flush=True)


def normalize_workflow_data(workflow):
    """Perbaiki ketidaksesuaian nama file LoRA & metadata model bawaan workflow v1.1 agar langsung siap pakai."""
    data = json.loads(json.dumps(workflow))
    nodes = data.get("nodes")
    if not isinstance(nodes, list):
        raise ValueError("JSON workflow tidak memiliki daftar 'nodes' yang valid.")

    for node in nodes:
        if not isinstance(node, dict):
            continue
        node_type = node.get("type")
        widgets = node.get("widgets_values")
        props = node.get("properties")
        if not isinstance(props, dict):
            props = {}
            node["properties"] = props

        # 1. Node #610 (LoraLoaderModelOnly): perbaiki nama LoRA v1.1 dan buang metadata lama LTX-2.3
        if node_type == "LoraLoaderModelOnly" and isinstance(widgets, list) and widgets:
            first = str(widgets[0]).replace("\\", "/")
            if first in (HEADSWAP_LORA_LEGACY_WIDGET, HEADSWAP_LORA_CANONICAL) or first.endswith(
                f"/{HEADSWAP_LORA_LEGACY_WIDGET}"
            ):
                widgets[0] = HEADSWAP_LORA_CANONICAL
                props["models"] = [
                    {
                        "name": HEADSWAP_LORA_CANONICAL,
                        "url": f"https://huggingface.co/{BFS_REPO[0]}/resolve/main/ltx-2.5/{HEADSWAP_LORA_CANONICAL}",
                        "directory": "loras",
                    }
                ]
            elif first.endswith(PIXEL_UPSCALER_FILENAME):
                # Hapus prefix folder lokal penulis ('Downloads/...') pada node opsional #646.
                # Sengaja tidak menambahkan properties.models karena node ini di-bypass secara default.
                widgets[0] = PIXEL_UPSCALER_FILENAME

        # 2. Node #607 (CLIPLoader Qwen3-VL): perbaiki metadata models yang sebelumnya menunjuk ke Gemma4
        elif node_type == "CLIPLoader" and isinstance(widgets, list) and widgets:
            if str(widgets[0]) == QWEN_VL_FILENAME:
                props["models"] = [
                    {
                        "name": QWEN_VL_FILENAME,
                        "url": f"https://huggingface.co/{QWEN_VL_REPO[0]}/resolve/main/{QWEN_VL_FILENAME}",
                        "directory": "text_encoders",
                    }
                ]

    return data


def load_source_workflow(use_main=False, local_workflow_path=None):
    local_candidate = Path(local_workflow_path) if local_workflow_path else (SCRIPT_DIR / WORKFLOW_FILENAME)
    if local_candidate.is_file():
        try:
            parsed = json.loads(local_candidate.read_text(encoding="utf-8"))
            if isinstance(parsed, dict) and parsed.get("nodes"):
                log_info(f"Menggunakan file workflow lokal: {local_candidate}")
                return parsed
        except (OSError, ValueError):
            log_warn(f"File workflow lokal tidak valid ({local_candidate}); mengunduh ulang dari Hugging Face...")

    revision = "main" if use_main else BFS_REPO[1]
    url = f"https://huggingface.co/{BFS_REPO[0]}/resolve/{revision}/{WORKFLOW_REPO_PATH}"
    log_info(f"Mengunduh workflow resmi dari {url}...")
    req = urllib.request.Request(url, headers={"User-Agent": "colab-ltx-setup/1.0"})
    with urllib.request.urlopen(req, timeout=60) as response:
        parsed = json.loads(response.read().decode("utf-8"))
    if not isinstance(parsed, dict) or not parsed.get("nodes"):
        raise RuntimeError(f"Workflow dari {url} tidak valid.")
    return parsed


def install_workflow(comfy_dir, use_main=False, local_workflow_path=None):
    source = load_source_workflow(use_main=use_main, local_workflow_path=local_workflow_path)
    normalized = normalize_workflow_data(source)
    target = comfy_dir / "user" / "default" / "workflows" / WORKFLOW_FILENAME
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(normalized, indent=2, ensure_ascii=False) + "\n"
    with tempfile.NamedTemporaryFile("w", dir=target.parent, delete=False, encoding="utf-8") as handle:
        temporary = Path(handle.name)
        try:
            handle.write(payload)
            handle.close()
            temporary.replace(target)
        finally:
            handle.close()
            temporary.unlink(missing_ok=True)
    log_info(f"Workflow terpasang & siap pakai: {target}")
    return target


def verify_installation(comfy_dir, include_r64=False, include_pixel_upscaler_lora=False,
                        check_nodes=True, check_models=True):
    issues = []
    if not (comfy_dir / "main.py").is_file():
        issues.append(f"ComfyUI main.py tidak ditemukan di {comfy_dir}")

    if check_nodes:
        for node in CUSTOM_NODES:
            node_dir = comfy_dir / "custom_nodes" / node.name
            if not node_dir.is_dir() or not any(node_dir.glob("*.py")):
                issues.append(f"Custom node belum lengkap: {node_dir}")

    if check_models:
        models_dir = comfy_dir / "models"
        for spec in selected_models(
            include_r64=include_r64,
            include_pixel_upscaler_lora=include_pixel_upscaler_lora,
        ):
            target = models_dir / spec.target_rel
            if not target.is_file() or not valid_safetensors_header(target):
                issues.append(f"Model hilang/tidak valid: models/{spec.target_rel}")

    workflow_path = comfy_dir / "user" / "default" / "workflows" / WORKFLOW_FILENAME
    if not workflow_path.is_file():
        issues.append(f"Workflow belum terpasang: {workflow_path}")
    else:
        try:
            wf = json.loads(workflow_path.read_text(encoding="utf-8"))
            if not isinstance(wf, dict) or not wf.get("nodes"):
                issues.append(f"Format JSON workflow tidak valid: {workflow_path}")
        except (OSError, ValueError):
            issues.append(f"Gagal membaca JSON workflow: {workflow_path}")

    return issues


def launch_or_restart_comfyui(comfy_dir, args):
    if args.no_start:
        log_info("--no-start aktif; ComfyUI tidak dijalankan otomatis.")
        log_info(
            f"Untuk menjalankan nanti: python3 {SETUP_COMFYUI_SCRIPT.name} "
            f"--dir {comfy_dir} --skip-install --tunnel {args.tunnel or 'ngrok'}"
        )
        return

    if not is_linux():
        raise RuntimeError(
            "Menjalankan ComfyUI + tunnel otomatis hanya didukung di Google Colab / Linux. "
            "Gunakan --no-start jika hanya ingin memasang node, model, dan workflow di Windows/macOS."
        )
    if not SETUP_COMFYUI_SCRIPT.is_file():
        raise RuntimeError(f"setup_comfyui.py tidak ditemukan di {SETUP_COMFYUI_SCRIPT}.")

    state = load_provisioning_state(comfy_dir)
    effective_tunnel = args.tunnel
    if not effective_tunnel:
        saved_tunnel = state.get("tunnel")
        effective_tunnel = saved_tunnel if saved_tunnel in TUNNEL_CHOICES else "cloudflare"

    if is_stack_running(comfy_dir):
        log_info("Layanan ComfyUI sedang aktif; me-restart agar custom nodes, model, dan workflow baru termuat...")
        run_cmd([sys.executable, str(SETUP_COMFYUI_SCRIPT), "--dir", str(comfy_dir), "--stop"])

    cmd = [
        sys.executable,
        str(SETUP_COMFYUI_SCRIPT),
        "--dir",
        str(comfy_dir),
        "--skip-install",
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--dashboard-port",
        str(args.dashboard_port),
        "--tunnel",
        effective_tunnel,
        "--dashboard-tunnel",
        args.dashboard_tunnel,
        "--extra-args",
        args.extra_args,
    ]
    if not args.web_optimizations:
        cmd.append("--no-web-optimizations")
    run_cmd(cmd)


def print_dry_run(comfy_dir, args):
    items = selected_models(
        include_r64=args.include_r64,
        include_pixel_upscaler_lora=args.include_pixel_upscaler_lora,
    )
    total_bytes = sum(spec.expected_size for spec in items)
    print(f"Environment       : {'Google Colab' if is_colab() else platform.system()}")
    print(f"Direktori ComfyUI : {comfy_dir} ({'sudah ada' if (comfy_dir / 'main.py').is_file() else 'akan dipasang'})")
    print(f"Workflow          : {WORKFLOW_FILENAME}")
    print(f"  -> {comfy_dir / 'user/default/workflows' / WORKFLOW_FILENAME}")
    print("\nCustom Nodes:")
    for node in CUSTOM_NODES:
        extras = f" (+ {', '.join(node.extra_packages)})" if node.extra_packages else ""
        print(f"  - {node.name}: {node.repo_url}{extras}")
        print(f"    -> {comfy_dir / 'custom_nodes' / node.name}")
    print("\nModel yang akan disiapkan:")
    for spec in items:
        auth_tag = " [gated]" if spec.gated else ""
        opt_tag = f" [opsional: {spec.tag}]" if spec.tag != "required" else ""
        print(f"  - {spec.repo}/{spec.repo_file} ({format_gb(spec.expected_size)}){auth_tag}{opt_tag}")
        print(f"    -> {comfy_dir / 'models' / spec.target_rel}")
        for alias in spec.aliases:
            print(f"    -> symlink: {comfy_dir / 'models' / alias}")
    print(f"\nTotal model: {len(items)} file ({format_gb(total_bytes)})")
    if args.no_start:
        print("Layanan     : tidak dijalankan (--no-start)")
    else:
        print(f"Layanan     : ComfyUI + Dashboard + Tunnel ({args.tunnel or 'cloudflare / pertahankan lama'})")


def print_ready_guide(comfy_dir):
    print(
        "\n====================================================================\n"
        "  SETUP HEAD SWAP LTX-2.5 (v1.1) SELESAI — LANGSUNG SIAP PAKAI!\n"
        "====================================================================\n"
        f"1. Buka ComfyUI -> sidebar Workflows -> pilih:\n"
        f"   {WORKFLOW_FILENAME}\n"
        "   (atau drag-and-drop file JSON dari repo ini ke kanvas ComfyUI)\n"
        "2. Ganti 2 input berikut sebelum klik Run / Queue:\n"
        "   - Face Reference (LoadImage)      : foto close-up wajah target\n"
        "   - Guide Reference (VHS_LoadVideo) : video sumber\n"
        "3. Pengaturan cepat untuk Google Colab A100:\n"
        "   - ResolutionSelector : atur rasio & megapixels (A100 40GB nyaman di 0.9-1.5 MP; A100 80GB bisa 2.0 MP)\n"
        "   - Duration / FPS     : default 5 detik @ 30 fps\n"
        "   - LoRA Strength      : default 0.8 (naikkan ke 0.9-1.0 bila ingin identitas lebih kuat)\n"
        f"   - Lokasi workflow    : {comfy_dir / 'user/default/workflows' / WORKFLOW_FILENAME}\n"
        "====================================================================",
        flush=True,
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dir", "--comfyui-dir", dest="comfyui_dir",
        help="Direktori ComfyUI (default: autodeteksi atau /content/ComfyUI di Google Colab).",
    )
    parser.add_argument(
        "--tunnel", choices=TUNNEL_CHOICES, default=None,
        help="Tunnel ComfyUI (default: pertahankan tunnel sebelumnya saat restart, atau 'cloudflare'). "
             "Disarankan '--tunnel ngrok' untuk sesi panjang di Colab.",
    )
    parser.add_argument(
        "--dashboard-tunnel", choices=DASHBOARD_TUNNEL_CHOICES, default="auto",
        help="Tunnel dashboard provisioning (default: auto).",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8188)
    parser.add_argument("--dashboard-port", type=int, default=8189)
    parser.add_argument("--extra-args", default="--dont-print-server",
                        help="Argumen tambahan untuk ComfyUI main.py (default: --dont-print-server).")
    parser.add_argument("--web-optimizations", action=argparse.BooleanOptionalAction, default=True,
                        help="Aktifkan kompresi API & preview 256px di setup_comfyui.py (default: aktif).")
    parser.add_argument("--no-manager", action="store_true", help="Lewati instalasi ComfyUI-Manager.")
    parser.add_argument("--update", action="store_true", help="Perbarui ComfyUI, Manager, dan custom nodes.")
    parser.add_argument("--skip-comfyui", action="store_true", help="Gunakan ComfyUI yang sudah ada tanpa install/update.")
    parser.add_argument("--skip-nodes", action="store_true", help="Lewati instalasi custom nodes.")
    parser.add_argument("--skip-models", action="store_true", help="Lewati unduhan model.")
    parser.add_argument("--include-r64", action="store_true",
                        help="Ikut unduh varian LoRA alternatif head_swap_ltx25_r64_v1.1.safetensors (~1.15 GiB).")
    parser.add_argument("--include-pixel-upscaler-lora", action="store_true",
                        help="Ikut unduh LoRA opsional 2nd-pass pixel spatial upscaler (~0.30 GiB, repo gated terpisah).")
    parser.add_argument("--main", action="store_true",
                        help="Gunakan branch main terbaru Hugging Face (alih-alih commit SHA terpin).")
    parser.add_argument("--skip-sha256", action="store_true",
                        help="Lewati pemeriksaan SHA-256 (tetap cek ukuran & header safetensors).")
    parser.add_argument("--no-start", action="store_true",
                        help="Hanya pasang ComfyUI, custom nodes, model, dan workflow tanpa menjalankan server/tunnel.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Tampilkan seluruh komponen yang akan dipasang/diunduh tanpa melakukan perubahan.")
    args = parser.parse_args(argv)
    if not (1 <= args.port <= 65535 and 1 <= args.dashboard_port <= 65535):
        parser.error("Port harus antara 1 dan 65535.")
    if args.port == args.dashboard_port:
        parser.error("Port ComfyUI dan dashboard harus berbeda.")
    return args


def main(argv=None):
    args = parse_args(argv)
    comfy_dir = resolve_comfy_dir(args.comfyui_dir, must_exist=args.skip_comfyui)

    if args.dry_run:
        print_dry_run(comfy_dir, args)
        return

    log_info(f"Environment       : {'Google Colab' if is_colab() else platform.system()}")
    log_info(f"Direktori ComfyUI : {comfy_dir}")
    print_gpu_advice()

    total_steps = 5

    log_step(1, total_steps, "Menyiapkan ComfyUI & ffmpeg...")
    ensure_comfyui(comfy_dir, args)
    ensure_ffmpeg()

    log_step(2, total_steps, "Memasang custom nodes wajib (BFSNodes, KJNodes, VideoHelperSuite)...")
    if args.skip_nodes:
        log_info("Melewati instalasi custom nodes (--skip-nodes).")
    else:
        install_custom_nodes(comfy_dir, update=args.update)

    log_step(3, total_steps, "Mengunduh & memverifikasi model Head Swap LTX-2.5 (v1.1)...")
    if args.skip_models:
        log_info("Melewati unduhan model (--skip-models).")
    else:
        download_models(
            comfy_dir,
            include_r64=args.include_r64,
            include_pixel_upscaler_lora=args.include_pixel_upscaler_lora,
            use_main=args.main,
            skip_sha256=args.skip_sha256,
        )

    log_step(4, total_steps, "Memasang workflow & memverifikasi instalasi...")
    install_workflow(comfy_dir, use_main=args.main)
    issues = verify_installation(
        comfy_dir,
        include_r64=args.include_r64,
        include_pixel_upscaler_lora=args.include_pixel_upscaler_lora,
        check_nodes=not args.skip_nodes,
        check_models=not args.skip_models,
    )
    if issues:
        raise RuntimeError("Verifikasi instalasi gagal:\n  - " + "\n  - ".join(issues))
    log_info("Semua komponen (ComfyUI, custom nodes, model, workflow) terverifikasi lengkap.")

    log_step(5, total_steps, "Menjalankan layanan ComfyUI...")
    launch_or_restart_comfyui(comfy_dir, args)
    print_ready_guide(comfy_dir)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nSetup dihentikan. Jalankan ulang perintah yang sama untuk melanjutkan.")
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"Gagal: {error}")
