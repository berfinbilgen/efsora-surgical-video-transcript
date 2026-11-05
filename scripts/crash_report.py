#!/usr/bin/env python3
"""
Build a detailed crash report for a failed build_transcript.py run.

Writes transcript_crash_report.json and transcript_crash_report.pdf, capturing
the traceback, the environment versions behind it, GPU state, the history of
previous failures in this session, and concrete recommended fixes.

Usage:
    python crash_report.py --log transcript2_run.log
"""

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime

# Failures already diagnosed this session, so the report shows the pattern
# rather than treating each crash as an isolated event.
KNOWN_FAILURES = [
    {
        "attempt": 1,
        "mode": "fp16, device_map='auto'",
        "symptom": "Ran 50 minutes, generated 0 of 17 segments, killed by timeout",
        "cause": "GPU had less free memory than the 16.06 GB fp16 model needed, so "
                 "device_map='auto' silently offloaded layers to CPU. Generation "
                 "across the PCIe bus was too slow to finish even one segment.",
        "evidence": "Some parameters are on the meta device because they were "
                    "offloaded to the cpu",
        "fix_applied": "Added a preflight VRAM check plus a post-load guard that "
                       "aborts if any layer lands on cpu/disk.",
    },
    {
        "attempt": 2,
        "mode": "4-bit NF4, device_map='auto'",
        "symptom": "Crashed during model load",
        "cause": "transformers 4.36.2 calls accelerate's dispatch_model "
                 "unconditionally; accelerate 1.14.0's single-device path calls "
                 "model.to(), which bitsandbytes forbids on quantized models.",
        "evidence": "ValueError: `.to` is not supported for `4-bit` or `8-bit` "
                    "bitsandbytes models",
        "fix_applied": "Patched dispatch_model to skip only for quantized models, "
                       "matching newer transformers behaviour.",
    },
    {
        "attempt": 3,
        "mode": "4-bit NF4, device_map={'': 0}",
        "symptom": "Same load crash as attempt 2",
        "cause": "device_map={'': 0} guaranteed accelerate's single-device branch, "
                 "making the illegal model.to() call certain rather than avoiding it. "
                 "This was a wrong fix.",
        "evidence": "identical ValueError traceback",
        "fix_applied": "Superseded by the dispatch_model patch.",
    },
    {
        "attempt": 4,
        "mode": "4-bit NF4 with dispatch patch",
        "symptom": "Crashed on the first forward pass, after loading successfully",
        "cause": "Skipping dispatch_model also skipped accelerate's device hooks. "
                 "Quantized weights were placed on GPU, but ordinary buffers (the "
                 "rotary embedding cos/sin cache) stayed on CPU, so indexing them "
                 "with GPU tensors raised a device mismatch.",
        "evidence": "RuntimeError: indices should be either on cpu or on the same "
                    "device as the indexed tensor (cpu)",
        "fix_applied": "After load, walk every module and move CPU buffers to "
                       "cuda:0; pin the tokenizer output device explicitly.",
    },
]

ROOT_CAUSE = (
    "The endochat_env virtualenv pairs transformers 4.36.2 (December 2023) with "
    "accelerate 1.14.0 and torch 2.13 (both far newer). Model loading and device "
    "placement changed substantially across that gap, so the two libraries "
    "disagree about who is responsible for moving tensors onto the GPU. Every "
    "failure in this run traces back to that mismatch, amplified by a concurrent "
    "training job occupying roughly 8.5 GB of the 23 GB GPU, which forced "
    "quantization instead of the specified fp16 load."
)

RECOMMENDATIONS = [
    {
        "option": "Wait for the concurrent training job, then re-run in fp16",
        "command": "python build_transcript.py",
        "risk": "none — this configuration already ran successfully earlier in the "
                "session (16.19 GB on GPU, real prose generated)",
        "downside": "blocked until train.py finishes; it is 13+ hours into a "
                    "60-epoch run with no visible ETA",
        "recommended": True,
    },
    {
        "option": "Continue debugging 4-bit in the current environment",
        "command": "python build_transcript.py --load-4bit",
        "risk": "high — four distinct failures so far, each revealing a new place "
                "where the library versions disagree",
        "downside": "unbounded debugging time; also deviates from the specified "
                    "torch_dtype=torch.float16",
        "recommended": False,
    },
    {
        "option": "Create a separate venv with matched library versions",
        "command": "python -m venv obl_env && obl_env/bin/pip install "
                   "'transformers>=4.44' 'accelerate>=0.33' torch bitsandbytes",
        "risk": "low for EndoChat — a new venv leaves endochat_env untouched",
        "downside": "~10 minutes of setup plus a re-download of dependencies",
        "recommended": False,
    },
]


def run(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True,
                              timeout=30).stdout.strip()
    except Exception as exc:
        return f"(unavailable: {exc})"


def extract_traceback(log_path):
    if not os.path.exists(log_path):
        return None, None, []
    with open(log_path, errors="replace") as fh:
        lines = fh.readlines()

    start = None
    for i, line in enumerate(lines):
        if line.startswith("Traceback (most recent call last)"):
            start = i
    if start is None:
        return None, None, [l.rstrip() for l in lines[-25:]]

    tb = [l.rstrip() for l in lines[start:]]
    error_line = next((l for l in reversed(tb)
                       if re.match(r"^\w*(Error|Exception|Exit)", l)), None)
    return "\n".join(tb), error_line, [l.rstrip() for l in lines[-25:]]


def environment():
    py = "EndoChat/endochat_env/bin/python"
    versions = run(
        f"{py} -c \"import torch,transformers,accelerate;"
        f"print(torch.__version__);print(transformers.__version__);"
        f"print(accelerate.__version__)\" 2>/dev/null"
    ).splitlines()
    try:
        bnb = run(f"{py} -c \"import bitsandbytes;print(bitsandbytes.__version__)\" "
                  f"2>/dev/null").splitlines()[-1]
    except Exception:
        bnb = "unknown"
    return {
        "python_env": py,
        "torch": versions[0] if len(versions) > 0 else "unknown",
        "transformers": versions[1] if len(versions) > 1 else "unknown",
        "accelerate": versions[2] if len(versions) > 2 else "unknown",
        "bitsandbytes": bnb,
        "version_mismatch": (
            "transformers 4.36.2 (Dec 2023) vs accelerate 1.14.0 / torch 2.13 "
            "(much newer) — the source of every failure below"
        ),
    }


def gpu_state():
    apps = run("nvidia-smi --query-compute-apps=pid,used_memory "
               "--format=csv,noheader")
    mem = run("nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu "
              "--format=csv,noheader")
    procs = []
    for line in apps.splitlines():
        pid = line.split(",")[0].strip()
        cmd = run(f"ps -o cmd= -p {pid}")[:160]
        procs.append({"pid": pid, "used": line.split(",")[-1].strip(), "cmd": cmd})
    return {"summary": mem, "processes": procs}


def build_report(args):
    tb, error_line, tail = extract_traceback(args.log)
    report = {
        "report_generated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "run_log": args.log,
        "status": "FAILED" if tb else "no traceback found in log",
        "error": error_line or "(none captured)",
        "root_cause": ROOT_CAUSE,
        "environment": environment(),
        "gpu_state": gpu_state(),
        "failure_history": KNOWN_FAILURES,
        "traceback": tb,
        "log_tail": tail,
        "completed_stages": {
            "step_1_qc": "COMPLETE — 36/36 batches pass, none flagged",
            "step_2_timestamps": "COMPLETE — 30 fps, MM:SS ranges",
            "step_3_merge": "COMPLETE — 36 batches merged into 17 segments",
            "step_4_openbiollm_synthesis": "FAILED — see traceback",
            "step_5_overlap_guard": "NOT REACHED",
            "step_6_markdown_output": "NOT REACHED — surgical_transcript2.md not written",
        },
        "artifacts_on_disk": {
            path: (f"{os.path.getsize(path)} bytes" if os.path.exists(path)
                   else "NOT WRITTEN")
            for path in ("merged_segments_v2.json", "summaries2_final.json",
                         "build_transcript.py", "surgical_transcript2.md")
        },
        "recommendations": RECOMMENDATIONS,
    }
    with open(args.json_out, "w") as fh:
        json.dump(report, fh, indent=2)
    return report


def write_pdf(report, path):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.lib import colors
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                    Preformatted, PageBreak)

    styles = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=styles["BodyText"], fontSize=9.5,
                          leading=13, spaceAfter=6)
    mono = ParagraphStyle("mono", parent=styles["Code"], fontSize=7.2, leading=8.6,
                          textColor=colors.HexColor("#333333"))
    h1 = ParagraphStyle("h1", parent=styles["Heading1"], fontSize=16, spaceAfter=8)
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontSize=12,
                        spaceBefore=12, spaceAfter=6,
                        textColor=colors.HexColor("#8B0000"))

    def esc(text):
        return (str(text).replace("&", "&amp;").replace("<", "&lt;")
                .replace(">", "&gt;"))

    doc = SimpleDocTemplate(path, pagesize=A4, topMargin=18 * mm,
                            bottomMargin=18 * mm, leftMargin=18 * mm,
                            rightMargin=18 * mm,
                            title="OpenBioLLM Transcript Run — Crash Report")
    story = [Paragraph("OpenBioLLM Transcript Run — Crash Report", h1),
             Paragraph(f"Generated {report['report_generated']} · "
                       f"log: {esc(report['run_log'])}", body)]

    story.append(Paragraph("Error", h2))
    story.append(Preformatted(report["error"], mono))

    story.append(Paragraph("Root cause", h2))
    story.append(Paragraph(esc(report["root_cause"]), body))

    story.append(Paragraph("Environment", h2))
    for key, value in report["environment"].items():
        story.append(Paragraph(f"<b>{esc(key)}:</b> {esc(value)}", body))

    story.append(Paragraph("GPU state", h2))
    story.append(Paragraph(esc(report["gpu_state"]["summary"]), body))
    for proc in report["gpu_state"]["processes"]:
        story.append(Paragraph(
            f"PID {esc(proc['pid'])} — {esc(proc['used'])} — "
            f"<font size=7>{esc(proc['cmd'])}</font>", body))

    story.append(Paragraph("Pipeline stage status", h2))
    for stage, state in report["completed_stages"].items():
        colour = "#006400" if "COMPLETE" in state else "#8B0000"
        story.append(Paragraph(
            f"<b>{esc(stage)}:</b> <font color='{colour}'>{esc(state)}</font>", body))

    story.append(Paragraph("Artifacts on disk", h2))
    for name, state in report["artifacts_on_disk"].items():
        story.append(Paragraph(f"<b>{esc(name)}:</b> {esc(state)}", body))

    story.append(PageBreak())
    story.append(Paragraph("Failure history — every attempt this session", h2))
    for f in report["failure_history"]:
        story.append(Paragraph(
            f"<b>Attempt {f['attempt']} — {esc(f['mode'])}</b>", body))
        story.append(Paragraph(f"<i>Symptom:</i> {esc(f['symptom'])}", body))
        story.append(Paragraph(f"<i>Cause:</i> {esc(f['cause'])}", body))
        story.append(Paragraph(f"<i>Evidence:</i> {esc(f['evidence'])}", body))
        story.append(Paragraph(f"<i>Fix applied:</i> {esc(f['fix_applied'])}", body))
        story.append(Spacer(1, 6))

    story.append(Paragraph("Recommended next steps", h2))
    for rec in report["recommendations"]:
        tag = " <b>(RECOMMENDED)</b>" if rec["recommended"] else ""
        story.append(Paragraph(f"<b>{esc(rec['option'])}</b>{tag}", body))
        story.append(Preformatted(rec["command"], mono))
        story.append(Paragraph(f"<i>Risk:</i> {esc(rec['risk'])}", body))
        story.append(Paragraph(f"<i>Downside:</i> {esc(rec['downside'])}", body))
        story.append(Spacer(1, 6))

    if report.get("traceback"):
        story.append(PageBreak())
        story.append(Paragraph("Full traceback", h2))
        for line in report["traceback"].splitlines():
            story.append(Preformatted(line[:150], mono))

    doc.build(story)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="transcript2_run.log")
    ap.add_argument("--json-out", default="transcript_crash_report.json")
    ap.add_argument("--pdf-out", default="transcript_crash_report.pdf")
    args = ap.parse_args()

    report = build_report(args)
    print(f"Wrote {args.json_out}")
    try:
        write_pdf(report, args.pdf_out)
        print(f"Wrote {args.pdf_out}")
    except Exception as exc:
        print(f"PDF generation failed ({exc}); JSON report is still available.")
    print(f"\nStatus: {report['status']}")
    print(f"Error:  {report['error']}")


if __name__ == "__main__":
    main()
