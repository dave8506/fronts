"""
Phase 4 Shareable Offline `.zip` Packager (`phase4/package_shareable_zip.py`).

Creates a portable, zero-server, double-click shareable archive:
  `FrontFinder_Offline_Browser_v4.zip`

Anyone receiving the zip simply:
  1. Unzips `FrontFinder_Offline_Browser_v4.zip`
  2. Double-clicks `FrontFinder_Offline/FrontFinder_Standalone.html` in Windows Explorer (or macOS/Linux)
  3. Drops 1 to 4 NOAA GFS `.grib2` files (or clicks "Bundled GFS Sample") to analyze all 9 global
     synoptic & tropical boundaries completely offline — with UTC timestamps, interactive time slider,
     7 regional presets, and PNG / GeoJSON / Google Earth KML exports!
"""

import argparse
from pathlib import Path
import zipfile

from build_standalone_html import build_standalone


QUICKSTART_TXT = """================================================================================
  FrontFinder AI — Zero-Server Offline Global Front & Tropical Analyzer (v4)
================================================================================

NO SERVER, NO PYTHON, NO INTERNET REQUIRED! Everything runs 100% inside your
browser (Chrome or Edge) on your laptop CPU or GPU.

HOW TO LAUNCH:
  1. Extract this entire ZIP folder to any location on your computer.
  2. Double-click `FrontFinder_Standalone.html` directly from Windows Explorer.
     (Keep the `vendor/` and `standalone_assets/` folders alongside the HTML file!)

HOW TO ANALYZE WEATHER FRONTS & TROPICAL SYSTEMS:
  - Click "Bundled GFS Sample" to immediately test with a real 27 MB NOAA GFS
    global analysis (2026-12-01 18Z F000).
  - Or drag-and-drop 1 to 4 downloaded NOAA GFS `.grib2` files (either 29-record
    subsets or full 524 MB operational `gfs.tHHz.pgrb2.0p25.fFFF` files) onto
    the drop zone!
  - When 2-4 GRIB2 files are loaded, use the sleek bottom Time Slider,
    Prev / Next / Play-Pause buttons, or Left/Right arrow keys to step through
    forecast hours instantaneously.

9 DETECTED GLOBAL BOUNDARY TYPES:
  - CF   : Cold Front                (Blue solid)
  - WF   : Warm Front                (Red solid)
  - SF   : Stationary Front          (Green solid)
  - OF   : Occluded Front            (Purple solid)
  - TROF : Surface Trough            (Brown dashed)
  - DL   : Dryline                   (Amber dash-dot)
  - TT   : Tropical Wave / Trough    (Orange dashed)
  - ITCZ : ITCZ / NETWC              (Cyan solid)
  - MT   : Monsoonal Trough          (Crimson dash-dot)

EXPORTS (ALL INCLUDE LEGEND & UTC RUN / FHR / VALID TIMESTAMP):
  - Map PNG : High-res 2x PNG with baked-in color legend & UTC timestamp badge
  - GeoJSON : RFC 7946 antimeridian-safe GIS lines with legend & UTC metadata
  - KML     : Google Earth / GIS file preserving exact colors, class folders,
              HTML legend card, and <TimeStamp> metadata

REGIONAL QUICK-ZOOM PRESETS:
  Global | CONUS | C/S America | Europe (0°) | Middle East | Tropical Belt | Australia / SH
================================================================================
"""


def create_shareable_zip(repo_root: Path, include_demo: bool = True, out_name: str = "FrontFinder_Offline_Browser_v4.zip") -> Path:
    web = repo_root / "web_app"
    # Ensure standalone HTML & payloads are freshly built
    build_standalone(repo_root)

    out_zip = repo_root / out_name
    root_folder = "FrontFinder_Offline"

    files_to_pack = [
        (web / "FrontFinder_Standalone.html", f"{root_folder}/FrontFinder_Standalone.html"),
        (web / "FrontFinder_User_Guide.html", f"{root_folder}/FrontFinder_User_Guide.html"),
        (web / "vendor" / "ort" / "ort.all.min.js", f"{root_folder}/vendor/ort/ort.all.min.js"),
        (web / "standalone_assets" / "ort_jsep_payload.js", f"{root_folder}/standalone_assets/ort_jsep_payload.js"),
        (web / "standalone_assets" / "models_payload.js", f"{root_folder}/standalone_assets/models_payload.js"),
        (web / "standalone_assets" / "models_fp32_payload.js", f"{root_folder}/standalone_assets/models_fp32_payload.js"),
    ]
    if include_demo:
        demo_p = web / "standalone_assets" / "demo_grib_payload.js"
        if demo_p.is_file():
            files_to_pack.append((demo_p, f"{root_folder}/standalone_assets/demo_grib_payload.js"))

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr(f"{root_folder}/README_QUICKSTART.txt", QUICKSTART_TXT)
        for src, arcname in files_to_pack:
            if not src.is_file():
                raise FileNotFoundError(f"Missing file for zip bundle: {src}")
            zf.write(src, arcname=arcname)
            print(f"  + {arcname} ({src.stat().st_size / 1e6:.2f} MB uncompressed)")

    sz_mb = out_zip.stat().st_size / (1024 * 1024)
    print(f"\nCreated shareable offline package: {out_zip} ({sz_mb:.2f} MB compressed)")
    return out_zip


def main():
    parser = argparse.ArgumentParser(description="Package FrontFinder Offline Standalone Browser into a shareable .zip")
    parser.add_argument("--no_demo", action="store_true", help="Exclude the 27 MB sample GFS GRIB2 payload for an ultra-small zip")
    parser.add_argument("--out", type=str, default="FrontFinder_Offline_Browser_v4.zip")
    args = parser.parse_args()
    create_shareable_zip(Path(__file__).resolve().parent.parent, include_demo=not args.no_demo, out_name=args.out)


if __name__ == "__main__":
    main()
