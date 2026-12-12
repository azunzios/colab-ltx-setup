#!/usr/bin/env python3
"""Unduh murni semua weight & aset untuk workflow LTX-2.5 FLF2V INT8 (tanpa setup ComfyUI).

Sumber dari workflow: ltx-2-5-flf2v-d78377cf53f4.json
- Checkpoint utama (diffusion_models INT8): menggunakan link custom (misal dari civitai.red).
- Video VAE, Audio VAE, Text Encoders (Gemma 4 12B + opsional Prompt Enhancer E2B): Hugging Face.
- Input assets (robot_hand.png, robot_hand_energy.png): Comfy-Org workflow_templates.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import struct
import subprocess
import sys
import tempfile
from urllib.parse import urlparse
from urllib.request import Request, urlopen


# ==============================================================================
# KONFIGURASI CHECKPOINT UTAMA (TEMPEL LINK CIVITAI.RED DI SINI)
# ==============================================================================
# Contoh: "https://civitai.red/api/download/models/XXXXXXX"
# Bisa juga diisi lewat CLI: --checkpoint-url "https://civitai.red/..."
MAIN_CHECKPOINT_URL = ""

# Opsional: API token Civitai jika model membutuhkan login (atau set env CIVITAI_TOKEN)
CIVITAI_TOKEN = ""

MAIN_CHECKPOINT_TARGET = (
    "diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"
)
MAIN_CHECKPOINT_EXPECTED_SIZE = 21504034224  # ~20.03 GiB (referensi ukuran resmi INT8 ConvRot)
MAIN_CHECKPOINT_HF_REPO = ("Lightricks/LTX-2.5", "69ecadd4932572caf956135d41cbcdbd697aa442", True)
MAIN_CHECKPOINT_HF_FILE = (
    "diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"
)

# ==============================================================================
# WEIGHT PENDUKUNG (HUGGING FACE) — SESUAI WORKFLOW LTX-2.5 FLF2V INT8
# ==============================================================================
LTX_REPO = ("Lightricks/LTX-2.5", "69ecadd4932572caf956135d41cbcdbd697aa442", True)
GEMMA4_REPO = ("Comfy-Org/gemma-4", "63d0f7c476756b88910170c1df75e2384ea1af31", False)

# (repo_info, repo_file, target_relative_under_models, expected_size_bytes, sha256_or_none, optional_prompt_enhancer)
HF_SUPPORT_MODELS = (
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
)

# ==============================================================================
# INPUT ASSETS CONTOH DARI WORKFLOW FLF2V
# ==============================================================================
INPUT_ASSETS = (
    (
        "https://raw.githubusercontent.com/Comfy-Org/workflow_templates/refs/heads/main/input/robot_hand.png",
        "input/robot_hand.png",
    ),
    (
        "https://raw.githubusercontent.com/Comfy-Org/workflow_templates/refs/heads/main/input/robot_hand_energy.png",
        "input/robot_hand_energy.png",
    ),
)

USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"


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


def detect_existing_comfy():
    if configured := os.environ.get("COMFYUI_DIR"):
        for candidate in portable_candidates(path_from_text(configured)):
            if is_comfy_root(candidate):
                return candidate

    candidates = []
    if is_colab():
        content = Path("/content")
        candidates.extend((content / "ComfyUI", content / "comfyui"))
        for drive_root in (content / "drive/MyDrive", content / "drive/My Drive"):
            if drive_root.is_dir():
                candidates.extend((drive_root / "ComfyUI", drive_root / "comfyui"))

    cwd = Path.cwd()
    script_dir = Path(__file__).resolve().parent
    candidates.extend(portable_candidates(cwd))
    candidates.extend(portable_candidates(script_dir))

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


def resolve_output_root(explicit_dir):
    """Tentukan folder tujuan tanpa mewajibkan ComfyUI sudah terinstall."""
    if explicit_dir:
        return path_from_text(explicit_dir)
    if detected := detect_existing_comfy():
        return detected
    if is_colab():
        return Path("/content/ComfyUI")
    return (Path.cwd() / "ltx-2.5-flf2v-weights").resolve()


def format_gb(num_bytes):
    return f"{num_bytes / (1024 ** 3):.2f} GiB"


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


def matches_model(path, expected_size=None, checksum=None, verify_sha256=True):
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


def hf_cli_ready(hf):
    path = Path(hf)
    if not path.is_file():
        return False
    try:
        result = subprocess.run(
            [str(path), "auth", "login", "--help"],
            capture_output=True,
            text=True,
            timeout=30,
        )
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
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_DISABLE_IMPLICIT_TOKEN"):
        env.pop(key, None)
    if subprocess.run(whoami, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
        return env
    print("Repo Lightricks/LTX-2.5 bersifat gated; login Hugging Face diperlukan.", flush=True)
    print("Pastikan akun Anda sudah menyetujui lisensi di: https://huggingface.co/Lightricks/LTX-2.5", flush=True)
    subprocess.run([hf, "auth", "login", "--force", "--format", "agent"], env=env, check=True)
    subprocess.run(whoami, env=env, check=True)
    return env


def find_staged_file(staging, repo_file):
    direct = staging / repo_file
    if direct.is_file():
        return direct
    flat = staging / PurePosixPath(repo_file).name
    if flat.is_file():
        return flat
    name = PurePosixPath(repo_file).name
    candidates = [
        p
        for p in staging.rglob(name)
        if p.is_file() and not any(part.startswith(".") for part in p.relative_to(staging).parts)
    ]
    if len(candidates) == 1:
        return candidates[0]
    raise RuntimeError(f"File hasil unduhan {name} tidak ditemukan di {staging}.")


def download_direct_url(url, target, token=""):
    """Unduh checkpoint utama dari link langsung (misal civitai.red) dengan resume & validasi safetensors."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    headers = {"User-Agent": USER_AGENT}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    aria2c = shutil.which("aria2c")
    curl = shutil.which("curl")

    print(f"\n[Checkpoint Utama] Mengunduh dari URL custom:\n  {url}\n  -> {target}", flush=True)

    if aria2c:
        cmd = [
            aria2c,
            "--continue=true",
            "--max-connection-per-server=8",
            "--split=8",
            "--min-split-size=4M",
            "--auto-file-renaming=false",
            "--allow-overwrite=true",
            f"--user-agent={USER_AGENT}",
            "--dir",
            str(partial.parent),
            "--out",
            partial.name,
        ]
        if token:
            cmd.extend(["--header", f"Authorization: Bearer {token}"])
        cmd.append(url)
        subprocess.run(cmd, check=True)
    elif curl:
        cmd = [
            curl,
            "-fL",
            "-C",
            "-",
            "--retry",
            "3",
            "-A",
            USER_AGENT,
            "-o",
            str(partial),
        ]
        if token:
            cmd.extend(["-H", f"Authorization: Bearer {token}"])
        cmd.append(url)
        subprocess.run(cmd, check=True)
    else:
        existing = partial.stat().st_size if partial.is_file() else 0
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"
        req = Request(url, headers=headers)
        with urlopen(req, timeout=120) as resp:
            status = getattr(resp, "status", 200)
            mode = "ab" if (existing > 0 and status == 206) else "wb"
            total_header = resp.headers.get("Content-Length")
            total_bytes = (int(total_header) + (existing if mode == "ab" else 0)) if total_header else None
            downloaded = existing if mode == "ab" else 0
            last_pct = -1
            with partial.open(mode) as out:
                while True:
                    chunk = resp.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    if total_bytes:
                        pct = int(downloaded * 100 / total_bytes)
                        if pct != last_pct and (pct % 5 == 0 or pct == 100):
                            print(
                                f"  Progress: {pct}% ({format_gb(downloaded)} / {format_gb(total_bytes)})",
                                flush=True,
                            )
                            last_pct = pct

    if not valid_safetensors_header(partial):
        size_mb = partial.stat().st_size / (1024 * 1024) if partial.is_file() else 0
        raise RuntimeError(
            f"File unduhan checkpoint utama tidak valid sebagai .safetensors ({size_mb:.2f} MiB): {partial}\n"
            "Kemungkinan link civitai.red kadaluarsa, mengarah ke halaman HTML, atau butuh --civitai-token."
        )

    partial.replace(target)
    print(f"  Tersimpan & terverifikasi header safetensors: {target} ({format_gb(target.stat().st_size)})", flush=True)


def resolve_checkpoint_url(cli_url):
    url = (cli_url or MAIN_CHECKPOINT_URL or "").strip()
    if not url and sys.stdin.isatty():
        print("\nCheckpoint utama (LTX-2.5 FLF2V INT8) belum diisi di script.", flush=True)
        try:
            url = input(
                "Tempel link download dari civitai.red (atau tekan Enter untuk lewati checkpoint utama dulu): "
            ).strip()
        except EOFError:
            url = ""
    if url:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise RuntimeError(f"URL checkpoint utama tidak valid: {url}")
    return url


def download_hf_items(root, items, use_main=False, skip_sha256=False):
    models_dir = root / "models"
    pending = []
    for item in items:
        (repo, revision, gated), repo_file, target_rel, size, checksum, _optional = item
        effective_revision = "main" if use_main else revision
        effective_size = None if use_main else size
        effective_checksum = None if use_main else checksum
        target = models_dir / target_rel
        if target.is_file():
            print(f"Memeriksa models/{target_rel}...", flush=True)
            if matches_model(target, effective_size, effective_checksum, verify_sha256=not skip_sha256):
                print("  Sudah lengkap dan valid, dilewati.", flush=True)
                continue
            print("  File tidak lengkap/berubah, akan diunduh ulang.", flush=True)
        pending.append(((repo, effective_revision, gated), repo_file, target_rel, effective_size, size, effective_checksum))

    if not pending:
        print("Semua weight Hugging Face sudah lengkap dan terverifikasi.", flush=True)
        return

    needs_auth = any(gated for (_, _, gated), *_ in pending)
    hf = hf_command(root)
    env = login_env(hf, needs_auth=needs_auth)

    total = len(pending)
    for index, ((repo, revision, gated), repo_file, target_rel, expected_size, display_size, checksum) in enumerate(pending, 1):
        target = models_dir / target_rel
        target.parent.mkdir(parents=True, exist_ok=True)
        staging = target.parent / ".ltx25-flf2v-download"
        staging.mkdir(parents=True, exist_ok=True)
        command = [
            hf,
            "download",
            repo,
            repo_file,
            "--revision",
            revision,
            "--local-dir",
            str(staging),
        ]
        print(
            f"\n[{index}/{total}] Mengunduh {repo}/{repo_file} ({format_gb(display_size)}) -> models/{target_rel}",
            flush=True,
        )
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


def valid_png(data):
    return data.startswith(b"\x89PNG\r\n\x1a\n") and data.endswith(b"IEND\xaeB`\x82")


def download_input_assets(root):
    for url, rel_path in INPUT_ASSETS:
        target = root / rel_path
        if target.is_file() and valid_png(target.read_bytes()):
            print(f"Input asset sudah ada: {rel_path}", flush=True)
            continue
        print(f"Mengunduh input asset: {rel_path}...", flush=True)
        req = Request(url, headers={"User-Agent": USER_AGENT})
        with urlopen(req, timeout=60) as resp:
            data = resp.read()
        if not valid_png(data):
            raise RuntimeError(f"File PNG tidak valid dari {url}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as handle:
            tmp = Path(handle.name)
            try:
                handle.write(data)
                handle.close()
                tmp.replace(target)
            finally:
                handle.close()
                tmp.unlink(missing_ok=True)
        print(f"  Tersimpan: {target}", flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        "--comfyui-dir",
        dest="output_dir",
        help="Folder tujuan utama (berisi models/ dan input/). Default: autodeteksi ComfyUI atau /content/ComfyUI di Colab.",
    )
    parser.add_argument(
        "--checkpoint-url",
        help="Link download langsung checkpoint utama LTX-2.5 FLF2V INT8 (misal dari civitai.red).",
    )
    parser.add_argument(
        "--civitai-token",
        help="Opsional: API token Civitai (bisa juga lewat env CIVITAI_TOKEN atau variabel CIVITAI_TOKEN di script).",
    )
    parser.add_argument(
        "--use-hf-checkpoint",
        action="store_true",
        help="Opsional: unduh checkpoint utama dari Hugging Face (Lightricks/LTX-2.5) alih-alih link civitai.red.",
    )
    parser.add_argument(
        "--skip-prompt-enhancer",
        action="store_true",
        help="Lewati gemma4_e2b_it_int8_convrot.safetensors (~4.84 GiB, opsional jika prompt_enhance=false).",
    )
    parser.add_argument(
        "--skip-input-assets",
        action="store_true",
        help="Lewati unduhan gambar contoh input (robot_hand.png & robot_hand_energy.png).",
    )
    parser.add_argument(
        "--main",
        action="store_true",
        help="Gunakan branch main Hugging Face terbaru (alih-alih commit SHA terpin).",
    )
    parser.add_argument(
        "--skip-sha256",
        action="store_true",
        help="Lewati pemeriksaan SHA-256 (tetap cek ukuran & header safetensors).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Tampilkan daftar file & lokasi tujuan tanpa mengunduh.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    root = resolve_output_root(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    token = (args.civitai_token or os.environ.get("CIVITAI_TOKEN") or CIVITAI_TOKEN or "").strip()

    hf_items = [
        item for item in HF_SUPPORT_MODELS if not (args.skip_prompt_enhancer and item[5])
    ]
    if args.use_hf_checkpoint:
        hf_items.insert(
            0,
            (
                MAIN_CHECKPOINT_HF_REPO,
                MAIN_CHECKPOINT_HF_FILE,
                MAIN_CHECKPOINT_TARGET,
                MAIN_CHECKPOINT_EXPECTED_SIZE,
                None,
                False,
            ),
        )

    env_label = "Google Colab" if is_colab() else "Lokal"
    print(f"Environment   : {env_label}", flush=True)
    print(f"Folder Tujuan : {root}", flush=True)
    print("Mode          : Download weights only (tanpa setup ComfyUI)", flush=True)

    checkpoint_target = root / "models" / MAIN_CHECKPOINT_TARGET
    checkpoint_url = "" if args.use_hf_checkpoint else (args.checkpoint_url or MAIN_CHECKPOINT_URL or "").strip()

    if args.dry_run:
        print("\n=== DAFTAR UNDUHAN (DRY RUN) ===", flush=True)
        if not args.use_hf_checkpoint:
            src = checkpoint_url if checkpoint_url else "[INSERT LINK CIVITAI.RED — isi MAIN_CHECKPOINT_URL atau --checkpoint-url]"
            print(f"  1. [Checkpoint Utama INT8] {src}")
            print(f"     -> {checkpoint_target}")
        total_hf = sum(item[3] for item in hf_items)
        for (repo, _rev, gated), repo_file, target_rel, size, _, optional in hf_items:
            tags = []
            if gated:
                tags.append("gated")
            if optional:
                tags.append("opsional: prompt_enhance")
            tag_str = f" [{' | '.join(tags)}]" if tags else ""
            print(f"  - {repo}/{repo_file} ({format_gb(size)}){tag_str}")
            print(f"    -> {root / 'models' / target_rel}")
        if not args.skip_input_assets:
            for url, rel in INPUT_ASSETS:
                print(f"  - {url}")
                print(f"    -> {root / rel}")
        est_total = total_hf + (0 if args.use_hf_checkpoint else MAIN_CHECKPOINT_EXPECTED_SIZE)
        print(f"\nPerkiraan total unduhan: ~{format_gb(est_total)}", flush=True)
        return

    # 1. Unduh checkpoint utama INT8 dari link custom (civitai.red) jika tidak pakai HF
    if not args.use_hf_checkpoint:
        if checkpoint_target.is_file() and valid_safetensors_header(checkpoint_target):
            print(
                f"\nCheckpoint utama sudah ada & valid: {checkpoint_target} ({format_gb(checkpoint_target.stat().st_size)}), dilewati.",
                flush=True,
            )
        else:
            checkpoint_url = resolve_checkpoint_url(args.checkpoint_url)
            if checkpoint_url:
                download_direct_url(checkpoint_url, checkpoint_target, token=token)
            else:
                print(
                    "\n[SKIP] Checkpoint utama dilewati karena link civitai.red belum diisi.\n"
                    "       Isi MAIN_CHECKPOINT_URL di script atau jalankan ulang dengan --checkpoint-url \"https://civitai.red/...\"",
                    flush=True,
                )

    # 2. Unduh weight pendukung (VAE + Text Encoders) dari Hugging Face
    download_hf_items(
        root,
        hf_items,
        use_main=args.main,
        skip_sha256=args.skip_sha256,
    )

    # 3. Unduh aset input contoh workflow FLF2V
    if not args.skip_input_assets:
        print("\nMengunduh aset input contoh workflow FLF2V...", flush=True)
        download_input_assets(root)

    print("\nSelesai! Semua source weight LTX-2.5 FLF2V INT8 telah diunduh.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nDihentikan. Jalankan ulang untuk melanjutkan unduhan (resume didukung).")
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(f"Gagal: {error}")
