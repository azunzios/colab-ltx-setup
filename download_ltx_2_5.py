#!/usr/bin/env python3
"""Unduh semua model LTX 2.5 (ComfyUI INT8 ConvRot + BF16 VAE/Upscaler) dengan autodeteksi folder ComfyUI."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import struct
import subprocess
import sys


LTX_REPO = ("Lightricks/LTX-2.5", "69ecadd4932572caf956135d41cbcdbd697aa442", True)
GEMMA4_REPO = ("Comfy-Org/gemma-4", "63d0f7c476756b88910170c1df75e2384ea1af31", False)

# (repo_info, repo_file, target_relative_under_models, expected_size_bytes, sha256_or_none, optional_prompt_enhancer)
MODELS = (
    (
        LTX_REPO,
        "diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors",
        "diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors",
        21504034224,
        None,
        False,
    ),
    (
        LTX_REPO,
        "text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors",
        "text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors",
        15372969374,
        None,
        False,
    ),
    (
        GEMMA4_REPO,
        "text_encoders/gemma4_e2b_it_int8_convrot.safetensors",
        "text_encoders/gemma4_e2b_it_int8_convrot.safetensors",
        5199997904,
        "efeca0fcad2f863e5ed0a75e3af952b72bc963604c1dda6d20aee87a32b17566",
        True,
    ),
    (
        LTX_REPO,
        "vae/ltx-2.5-video-vae-bf16.safetensors",
        "vae/ltx-2.5-video-vae-bf16.safetensors",
        1472223346,
        None,
        False,
    ),
    (
        LTX_REPO,
        "vae/ltx-2.5-audio-vae-bf16.safetensors",
        "vae/ltx-2.5-audio-vae-bf16.safetensors",
        364866540,
        None,
        False,
    ),
    (
        LTX_REPO,
        "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
        "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
        995778752,
        None,
        False,
    ),
)


def is_colab():
    return Path("/content").is_dir() or any(
        key in os.environ for key in ("COLAB_RELEASE_TAG", "COLAB_GPU", "COLAB_BACKEND_VERSION")
    )


def path_from_text(value):
    return Path(os.path.expandvars(value.strip().strip('"').strip("'"))).expanduser().resolve()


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
    """Cari instalasi ComfyUI standar Google Colab, termasuk state setup_comfyui.py dan Google Drive."""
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


def desktop_paths():
    configs = []
    try:
        configs.append(Path.home() / "Library/Application Support/ComfyUI/config.json")
    except RuntimeError:
        pass
    if roaming := os.environ.get("APPDATA"):
        configs.append(Path(roaming) / "ComfyUI/config.json")
    for config in configs:
        try:
            data = json.loads(config.read_text(encoding="utf-8-sig"))
            if isinstance(data, dict) and isinstance(data.get("basePath"), str) and data["basePath"]:
                yield path_from_text(data["basePath"])
        except (OSError, ValueError):
            continue
    if local := os.environ.get("LOCALAPPDATA"):
        yield from (Path(local) / "Comfy-Desktop/ComfyUI-Installs").glob("*/ComfyUI")


def detect_root():
    if configured := os.environ.get("COMFYUI_DIR"):
        for candidate in portable_candidates(path_from_text(configured)):
            if is_comfy_root(candidate):
                return candidate

    script_dir = Path(__file__).resolve().parent
    cwd = Path.cwd()
    try:
        home = Path.home()
    except RuntimeError:
        home = None

    candidates = []
    if is_colab():
        candidates.extend(colab_paths())

    candidates.extend(portable_candidates(cwd))
    candidates.extend(portable_candidates(script_dir))

    bases = [Path("/content"), Path("/workspace"), Path("/kaggle/working")]
    if home is not None:
        bases.extend((home, home / "Documents", home / "Downloads", home / "OneDrive/Documents"))
    for base in (*cwd.parents, *script_dir.parents, *bases):
        if base != Path(base.anchor):
            candidates.extend(portable_candidates(base))
    candidates.extend(desktop_paths())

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


def get_root(explicit):
    if not explicit:
        if detected := detect_root():
            return detected
        if sys.stdin.isatty():
            try:
                hint = " (contoh Colab: /content/ComfyUI)" if is_colab() else ""
                explicit = input(f"ComfyUI belum terdeteksi. Masukkan path direktori ComfyUI{hint}: ").strip()
            except EOFError:
                explicit = ""
    if explicit:
        for candidate in portable_candidates(path_from_text(explicit)):
            if is_comfy_root(candidate):
                return candidate
        raise RuntimeError(f"Path bukan direktori ComfyUI yang valid: {explicit}")
    if is_colab():
        raise RuntimeError(
            "Direktori ComfyUI tidak ditemukan di Google Colab (/content/ComfyUI). "
            "Jalankan setup_comfyui.py terlebih dahulu atau tentukan --comfyui-dir PATH."
        )
    raise RuntimeError("Direktori ComfyUI tidak ditemukan. Jalankan dengan --comfyui-dir PATH.")


def hf_cli_ready(hf):
    path = Path(hf)
    if not path.is_file():
        return False
    try:
        result = subprocess.run([str(path), "auth", "login", "--help"],
                                capture_output=True, text=True, timeout=30)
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
    print("Menyiapkan Hugging Face CLI di environment terpisah...", flush=True)
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(tools)], check=True)
    python = tools / bin_dir / ("python.exe" if os.name == "nt" else "python")
    uv = shutil.which("uv")
    installer = (
        [uv, "--no-config", "pip", "install", "--python", str(python)]
        if uv
        else [sys.executable, "-m", "pip", "--python", str(python), "install"]
    )
    subprocess.run([*installer, "--upgrade", "huggingface_hub>=1.20.1"], check=True)
    if not hf_cli_ready(hf):
        raise RuntimeError(f"HF CLI belum siap setelah instalasi di {tools}.")
    return str(hf)


def login_env(hf, needs_auth):
    env = os.environ.copy()
    env.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "0")
    if not needs_auth:
        return env
    whoami = [hf, "auth", "whoami"]
    if subprocess.run(whoami, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
        return env
    # If an invalid HF_TOKEN was set in env, clear it before device-code login.
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_DISABLE_IMPLICIT_TOKEN"):
        env.pop(key, None)
    if subprocess.run(whoami, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
        return env
    print("Repo Lightricks/LTX-2.5 bersifat gated; login Hugging Face diperlukan.", flush=True)
    print("Pastikan akun Anda juga sudah menyetujui lisensi di: https://huggingface.co/Lightricks/LTX-2.5", flush=True)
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


def selected_models(skip_prompt_enhancer=False):
    return tuple(item for item in MODELS if not (skip_prompt_enhancer and item[5]))


def format_gb(num_bytes):
    return f"{num_bytes / (1024 ** 3):.2f} GiB"


def download_models(root, skip_prompt_enhancer=False, use_main=False, skip_sha256=False):
    models_dir = root / "models"
    items = selected_models(skip_prompt_enhancer=skip_prompt_enhancer)
    pending = []
    for item in items:
        (repo, revision, gated), repo_file, target_rel, size, checksum, optional = item
        effective_revision = "main" if use_main else revision
        effective_size = None if use_main else size
        effective_checksum = None if use_main else checksum
        target = models_dir / target_rel
        if target.is_file():
            print(f"Memeriksa {target_rel}...", flush=True)
            if matches_model(target, effective_size, effective_checksum, verify_sha256=not skip_sha256):
                print("  Sudah lengkap dan valid, dilewati.", flush=True)
                continue
            print("  File tidak lengkap/berubah, akan diunduh ulang.", flush=True)
        pending.append(((repo, effective_revision, gated), repo_file, target_rel, effective_size, size, effective_checksum))

    if not pending:
        print("Semua model LTX 2.5 sudah lengkap dan terverifikasi.", flush=True)
        return

    needed_bytes = sum(display_size for _, _, _, _, display_size, _ in pending)
    try:
        free_bytes = shutil.disk_usage(root).free
        print(f"Ruang disk tersedia: {format_gb(free_bytes)} | Perkiraan unduhan: {format_gb(needed_bytes)}", flush=True)
        if free_bytes < needed_bytes:
            print(
                f"[WARN] Ruang disk tersedia ({format_gb(free_bytes)}) lebih kecil dari total unduhan "
                f"({format_gb(needed_bytes)}). Pertimbangkan --skip-prompt-enhancer atau bersihkan disk.",
                flush=True,
            )
    except OSError:
        pass

    needs_auth = any(gated for (_, _, gated), *_ in pending)
    hf = hf_command(root)
    env = login_env(hf, needs_auth=needs_auth)

    total = len(pending)
    for index, ((repo, revision, gated), repo_file, target_rel, expected_size, display_size, checksum) in enumerate(pending, 1):
        target = models_dir / target_rel
        target.parent.mkdir(parents=True, exist_ok=True)
        # Staging di filesystem yang sama agar pemindahan instan & aman untuk resume.
        staging = target.parent / ".ltx25-download"
        staging.mkdir(parents=True, exist_ok=True)
        command = [
            hf, "download", repo, repo_file,
            "--revision", revision,
            "--local-dir", str(staging),
        ]
        print(f"\n[{index}/{total}] Mengunduh {repo}/{repo_file} ({format_gb(display_size)}) -> models/{target_rel}", flush=True)
        try:
            subprocess.run(command, env=env, check=True)
        except subprocess.CalledProcessError as exc:
            if gated:
                raise RuntimeError(
                    f"Gagal mengunduh {repo_file} dari {repo}. "
                    f"Pastikan Anda sudah login HF dan menyetujui akses di https://huggingface.co/{repo}"
                ) from exc
            raise
        staged = find_staged_file(staging, repo_file)
        if not matches_model(staged, expected_size, checksum, verify_sha256=not skip_sha256):
            print("  Verifikasi gagal, mencoba unduh ulang (--force-download)...", flush=True)
            subprocess.run([*command, "--force-download"], env=env, check=True)
            staged = find_staged_file(staging, repo_file)
            if not matches_model(staged, expected_size, checksum, verify_sha256=not skip_sha256):
                raise RuntimeError(f"Verifikasi file safetensors gagal untuk {repo_file}.")
        staged.replace(target)
        shutil.rmtree(staging, ignore_errors=True)
        print(f"  Tersimpan & terverifikasi: {target}", flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfyui-dir", help="Folder ComfyUI (default: autodeteksi, prioritas /content/ComfyUI di Colab).")
    parser.add_argument("--skip-prompt-enhancer", action="store_true",
                        help="Lewati gemma4_e2b_it_int8_convrot.safetensors (~4.84 GiB, opsional untuk prompt enhancer).")
    parser.add_argument("--main", action="store_true",
                        help="Gunakan branch main terbaru (alih-alih commit SHA terpin).")
    parser.add_argument("--skip-sha256", action="store_true",
                        help="Lewati pemeriksaan SHA-256 (tetap cek ukuran & header safetensors).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Tampilkan direktori ComfyUI terdeteksi dan daftar tujuan tanpa mengunduh.")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    root = get_root(args.comfyui_dir)
    env_label = "Google Colab" if is_colab() else "Lokal/Linux"
    print(f"Environment       : {env_label}", flush=True)
    print(f"Direktori ComfyUI : {root}", flush=True)
    items = selected_models(skip_prompt_enhancer=args.skip_prompt_enhancer)
    if args.dry_run:
        total_bytes = sum(size for _, _, _, size, _, _ in items)
        for (repo, revision, gated), repo_file, target_rel, size, _, optional in items:
            tag = " [opsional: prompt enhancer]" if optional else ""
            auth_tag = " [gated]" if gated else ""
            print(f"  - {repo}/{repo_file} ({format_gb(size)}){auth_tag}{tag}")
            print(f"    -> {root / 'models' / target_rel}")
        print(f"Total: {len(items)} file ({format_gb(total_bytes)})")
        return
    download_models(
        root,
        skip_prompt_enhancer=args.skip_prompt_enhancer,
        use_main=args.main,
        skip_sha256=args.skip_sha256,
    )
    print("\nSelesai! Semua model LTX 2.5 sudah siap dipakai di ComfyUI.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nDihentikan. Jalankan ulang untuk melanjutkan unduhan.")
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(f"Gagal: {error}")
