#!/usr/bin/env python3
"""
Package all non-regenerable work product from berfin_workspace into one archive
for migration to a new server.

Included: generated summaries/transcripts, custom scripts, config/env files,
run logs with cost & latency data, and the per-batch summary folders.

Excluded by design: raw frame images, video files, model checkpoints, virtualenvs,
__pycache__, and the EndoChat clone (a clean checkout of a public repo).
"""

import json
import os
import sys
import zipfile
from datetime import datetime

ROOT = "/home/ubuntu/berfin_workspace"
ARCHIVE = os.path.join(ROOT, "berfin_workspace_backup.zip")

FILES = {
    "outputs": [
        "combined_summary.json", "batch_summary3.json", "summaries2_final.json",
        "merged_segments.json", "merged_segments_v2.json", "gemini_labels.json",
        "surgical_transcript.md", "surgical_transcript2.md",
        "surgical_transcript3.json", "surgical_transcript3.md",
        "transcript_verification_report.md", "transcript_verification_report.pdf",
        "results/test_result.json", "test_input/test_data.json",
    ],
    "scripts": [
        "run_pipeline.py", "generate_transcript.py", "gemini_labeling.py",
        "openbiollm_test.py", "batch_summarize.py", "build_transcript.py",
        "build_transcript3.py", "collect_frames.py", "crash_report.py",
        "package_workspace.py", "Untitled-1.py",
    ],
    "config": [
        "setup.sh", "EndoChat/requirements_fixed.txt", "EndoChat/requirements.txt",
        ".claude/settings.local.json", "api_keys.md",
    ],
    "logs": [
        "summaries_run.log", "summaries_v2_run.log", "summaries_v3_run.log",
        "summaries_final_run.log", "summaries3_run.log", "transcript_v2_run.log",
        "transcript2_run.log", "transcript3_run.log", "collect_frames.log",
        "probe.log", "t3.log", "t3b.log", "t3c.log", "t3d.log",
    ],
}

FOLDERS = ["summaries", "summaries_v2", "summaries_v3", "summaries_final",
           "summaries3"]

EXCLUDED = [
    "internal_frame/ (208 MB raw frames)",
    "internal_frame3/ (344 MB raw frames)",
    "extracted_frames/ (213 MB raw frames)",
    "video_10dk.mp4 (293 MB)", "vid3.mp4 (1.9 GB)",
    "EndoChat/endochat_checkpoint/ (18 GB model weights)",
    "EndoChat/endochat_env/ (5.5 GB virtualenv)",
    "venv/ (51 MB virtualenv)", "__pycache__/", "fram3/ (empty)",
    "EndoChat/ source tree (clean clone of github.com/gkw0010/EndoChat)",
]


def main():
    added, missing, total = [], [], 0

    with zipfile.ZipFile(ARCHIVE, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for category, paths in FILES.items():
            for rel in paths:
                src = os.path.join(ROOT, rel)
                if not os.path.exists(src):
                    missing.append(rel)
                    continue
                zf.write(src, os.path.join("berfin_workspace", category,
                                           os.path.basename(rel)))
                size = os.path.getsize(src)
                total += size
                added.append((category, rel, size))

        for folder in FOLDERS:
            src_dir = os.path.join(ROOT, folder)
            if not os.path.isdir(src_dir):
                missing.append(folder + "/")
                continue
            for name in sorted(os.listdir(src_dir)):
                src = os.path.join(src_dir, name)
                if not os.path.isfile(src):
                    continue
                zf.write(src, os.path.join("berfin_workspace", "batch_summaries",
                                           folder, name))
                size = os.path.getsize(src)
                total += size
                added.append((f"batch_summaries/{folder}", name, size))

        manifest = {
            "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "source_host_path": ROOT,
            "file_count": len(added),
            "uncompressed_bytes": total,
            "contents_by_category": {},
            "missing_expected_files": missing,
            "excluded_by_design": EXCLUDED,
            "notes": [
                "api_keys.md contains a live OpenRouter key - rotate it after migration.",
                "surgical_transcript2.md is retained for reference but 14 of its 17 "
                "segments are unusable (prompt text leaked into the narrative).",
                "classification_results.json was requested but never existed in this "
                "workspace.",
                "Recreate the environment with: python -m venv venv && "
                "venv/bin/pip install requests pillow reportlab, plus "
                "EndoChat/requirements_fixed.txt for the EndoChat side.",
            ],
        }
        for category, rel, size in added:
            manifest["contents_by_category"].setdefault(category, []).append(
                {"file": rel, "bytes": size})
        zf.writestr("berfin_workspace/MANIFEST.json",
                    json.dumps(manifest, indent=2))

    print(f"Archive: {ARCHIVE}")
    print(f"Files:   {len(added)}  ({total/1e6:.2f} MB uncompressed, "
          f"{os.path.getsize(ARCHIVE)/1e6:.2f} MB zipped)")
    by_cat = {}
    for category, _, size in added:
        c = by_cat.setdefault(category.split("/")[0], [0, 0])
        c[0] += 1
        c[1] += size
    print("\nBy category:")
    for category, (count, size) in sorted(by_cat.items()):
        print(f"  {category:<16} {count:>4} files  {size/1024:>8.1f} KB")
    if missing:
        print(f"\nNot found (skipped): {', '.join(missing)}")


if __name__ == "__main__":
    main()
