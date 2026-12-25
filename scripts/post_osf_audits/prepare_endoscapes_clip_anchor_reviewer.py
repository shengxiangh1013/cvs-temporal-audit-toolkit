#!/usr/bin/env python3
"""
Download endoscapes.zip from ModelScope (shengxiangh/cvs-audit-v2-dev),
extract ONLY the 40 official test cases' 1-Hz JPEG frames (9,747 frames),
build cases_manifest.json for the local timeline slider reviewer,
and clean up the temporary zip archive.
"""
import json
import re
import shutil
import zipfile
from pathlib import Path
from modelscope.hub.file_download import dataset_file_download

ROOT = Path(r"d:\codex\胆道镜模型")
INV_PATH = ROOT / "drive_mirror" / "MyDrive" / "CVS_Audit_v2" / "08_external_review" / "endoscapes_clip_anchor_inventory.json"
OUT_ROOT = Path(r"D:\endoscapes_clip_anchor_review")
TMP_DIR = OUT_ROOT / "_tmp"
FRAMES_DIR = OUT_ROOT / "frames"


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)

    inv = json.loads(INV_PATH.read_text(encoding="utf-8"))
    target_cases = {int(c["case_id"]): c for c in inv["cases"]}
    print(f"Target official test cases: {len(target_cases)}, expected frames: {inv['released_frame_total']}")

    # Check if already extracted
    existing_jpgs = list(FRAMES_DIR.rglob("*.jpg"))
    if len(existing_jpgs) == inv["released_frame_total"]:
        print(f"All {len(existing_jpgs)} frames already extracted. Skipping download.")
        zip_path = None
    else:
        print("Downloading inputs/post_osf/endoscapes.zip from ModelScope shengxiangh/cvs-audit-v2-dev ...")
        zip_path = Path(dataset_file_download(
            dataset_id="shengxiangh/cvs-audit-v2-dev",
            file_path="inputs/post_osf/endoscapes.zip",
            local_dir=str(TMP_DIR),
        ))
        print(f"Downloaded to: {zip_path} ({zip_path.stat().st_size / 1e9:.2f} GB)")

        pat = re.compile(r"(?:^|/)test/(\d+)_(\d+)\.jpg$", re.IGNORECASE)
        extracted = 0
        with zipfile.ZipFile(zip_path, "r") as zf:
            members = zf.namelist()
            for m in members:
                match = pat.search(m)
                if not match:
                    continue
                cid = int(match.group(1))
                fid = int(match.group(2))
                if cid not in target_cases:
                    continue
                cdir = FRAMES_DIR / str(cid)
                cdir.mkdir(parents=True, exist_ok=True)
                dst = cdir / f"{cid}_{fid}.jpg"
                if not dst.exists():
                    with zf.open(m) as src, dst.open("wb") as out:
                        shutil.copyfileobj(src, out)
                extracted += 1
                if extracted % 1500 == 0:
                    print(f"  Extracted {extracted} frames ...")
        print(f"Extraction finished: {extracted} test frames extracted.")

        if extracted == inv["released_frame_total"]:
            print("Verified exact frame count match! Cleaning up temporary zip...")
            shutil.rmtree(TMP_DIR, ignore_errors=True)
        else:
            print(f"WARNING: expected {inv['released_frame_total']} but got {extracted}; keeping _tmp for inspection.")

    # Build manifest for HTML timeline viewer
    cases_out = []
    total_found = 0
    for cid in sorted(target_cases.keys()):
        cdir = FRAMES_DIR / str(cid)
        jpgs = sorted(cdir.glob("*.jpg"), key=lambda p: int(p.stem.split("_")[1]))
        frames = []
        for p in jpgs:
            fid = int(p.stem.split("_")[1])
            frames.append({
                "frame_id": fid,
                "time_s": round(fid / 25.0, 2),
                "rel_path": f"frames/{cid}/{p.name}",
            })
        total_found += len(frames)
        cinfo = target_cases[cid]
        cases_out.append({
            "case_id": cid,
            "first_frame_id": cinfo["first_frame_id"],
            "last_frame_id": cinfo["last_frame_id"],
            "n_frames": len(frames),
            "span_s": cinfo["sample_span_seconds"],
            "frames": frames,
        })

    manifest = {
        "batch": "Endoscapes2023_test_40_cases_1Hz",
        "fps_native": 25.0,
        "total_cases": len(cases_out),
        "total_frames": total_found,
        "cases": cases_out,
    }
    (OUT_ROOT / "cases_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_ROOT / 'cases_manifest.json'} ({len(cases_out)} cases, {total_found} frames).")


if __name__ == "__main__":
    main()
