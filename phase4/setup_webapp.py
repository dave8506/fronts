"""
Phase 4 Offline Browser App Setup & Asset Bundler (`phase4/setup_webapp.py`).

Populates `web_app/` for 100% zero-server offline operation:
  1. Copies pure-Conv2D `model_8_lite` + `model_9_trop` ONNX models & JSON runtime metadata
     into `web_app/models/`.
  2. Vendors `onnxruntime-web` (v1.21.0) WebGPU/WASM binaries into `web_app/vendor/ort/`.
  3. Extracts offline Natural Earth 110m coastlines/borders into `web_app/data/world_geo.json`.
  4. Copies the 27 MB real NOAA GFS 29-record sample into `web_app/data/sample_gfs_2026120118_29rec.grib2`
     (if present) for 1-click instant testing.
  5. Optional `--serve PORT` flag launches a local static server with Cross-Origin Isolation headers
     (`COOP`/`COEP`) so multi-threaded SIMD WASM & WebGPU run at peak speed!
"""

import argparse
import http.server
import json
from pathlib import Path
import shutil
import socketserver
import requests


ORT_VER = "1.21.0"
ORT_BASE = f"https://cdn.jsdelivr.net/npm/onnxruntime-web@{ORT_VER}/dist"
ORT_FILES = [
    "ort.all.min.js",
    "ort.all.min.mjs",
    "ort-wasm-simd-threaded.jsep.mjs",
    "ort-wasm-simd-threaded.jsep.wasm",
    "ort-wasm-simd-threaded.mjs",
    "ort-wasm-simd-threaded.wasm",
]


def setup_assets(repo_root: Path):
    web = repo_root / "web_app"
    ort_dir = web / "vendor" / "ort"
    mod_dir = web / "models"
    data_dir = web / "data"
    for d in (ort_dir, mod_dir, data_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Vendor onnxruntime-web
    for fname in ORT_FILES:
        dest = ort_dir / fname
        if dest.is_file() and dest.stat().st_size > 1000:
            continue
        print(f"Downloading {fname}...")
        r = requests.get(f"{ORT_BASE}/{fname}", timeout=60)
        r.raise_for_status()
        dest.write_bytes(r.content)

    # 2. Copy pure-Conv2D ONNX models + runtime metadata
    copies = [
        (repo_root / "trained_model/model_8_lite/onnx/model_8_lite_fp16.onnx", mod_dir / "model_8_lite_fp16.onnx"),
        (repo_root / "trained_model/model_8_lite/onnx/model_8_lite_fp32.onnx", mod_dir / "model_8_lite_fp32.onnx"),
        (repo_root / "trained_model/model_8_lite/onnx/model_8_lite_runtime_meta.json", mod_dir / "model_8_lite_runtime_meta.json"),
        (repo_root / "trained_model/model_9_trop/onnx/model_9_trop_fp16.onnx", mod_dir / "model_9_trop_fp16.onnx"),
        (repo_root / "trained_model/model_9_trop/onnx/model_9_trop_fp32.onnx", mod_dir / "model_9_trop_fp32.onnx"),
        (repo_root / "trained_model/model_9_trop/onnx/model_9_trop_runtime_meta.json", mod_dir / "model_9_trop_runtime_meta.json"),
    ]
    for src, dst in copies:
        if src.is_file():
            shutil.copy2(src, dst)
            print(f"Bundled {dst.name} ({dst.stat().st_size / 1e6:.2f} MB)")
        else:
            print(f"  WARN: {src} not found yet.")

    # 3. Copy sample GRIB2 for 1-click demo if available
    sample_src = repo_root / "phase4_sample_gfs_29rec.grib2"
    sample_dst = data_dir / "sample_gfs_2026120118_29rec.grib2"
    if sample_src.is_file() and not sample_dst.is_file():
        shutil.copy2(sample_src, sample_dst)
        print(f"Bundled sample GRIB2: {sample_dst.name} ({sample_dst.stat().st_size / 1e6:.2f} MB)")

    # 4. Build double-click file:// standalone HTML launcher
    from build_standalone_html import build_standalone
    build_standalone(repo_root)


def serve_webapp(web_dir: Path, port: int):
    """Serve `web_app/` locally with COOP/COEP headers for multi-threaded WASM + WebGPU."""
    class OfflineCOOPHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(web_dir), **kwargs)

        def end_headers(self):
            self.send_header("Cross-Origin-Opener-Policy", "same-origin")
            self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
            self.send_header("Cache-Control", "no-cache")
            super().end_headers()

        def guess_type(self, path):
            if path.endswith(".mjs") or path.endswith(".js"):
                return "application/javascript"
            if path.endswith(".wasm"):
                return "application/wasm"
            if path.endswith(".webmanifest"):
                return "application/manifest+json"
            return super().guess_type(path)

    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", port), OfflineCOOPHandler) as httpd:
        print(f"FrontFinder Offline Browser App serving at http://127.0.0.1:{port}/", flush=True)
        httpd.serve_forever()


def main():
    parser = argparse.ArgumentParser(description="Setup and optionally serve FrontFinder Offline Browser App")
    parser.add_argument("--serve", type=int, default=0, help="Port to serve web_app/ locally (0 = setup only)")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    setup_assets(repo_root)
    if args.serve > 0:
        serve_webapp(repo_root / "web_app", args.serve)


if __name__ == "__main__":
    main()
