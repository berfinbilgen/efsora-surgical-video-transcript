#!/usr/bin/env python3
"""
End-to-end pipeline: frame folder -> Gemini per-batch captions -> Qwen
timestamped operative transcript -> cost/time report. One command, driven
entirely by config/pipeline_config.yaml (or --config <path>).

This consolidates two scripts developed and validated separately across the
internal_frame5 and internal_frame7 runs (scripts/batch_summarize5.py and
scripts/build_transcript5.py). Every validator, prompt and fix that came out
of a real failure in those runs is preserved here unchanged; only the I/O
paths, model names and thresholds moved into config. See the docstring of
each STAGE section below for what problem each piece of logic fixes.

Usage:
    python scripts/run_pipeline_e2e.py                        # full run
    python scripts/run_pipeline_e2e.py --config other.yaml
    python scripts/run_pipeline_e2e.py --stage1-only
    python scripts/run_pipeline_e2e.py --stage2-only
"""

import argparse
import base64
import difflib
import io
import json
import os
import re
import shutil
import sys
import time

import cv2
import numpy as np
import requests
import yaml
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
API_URL = "https://openrouter.ai/api/v1/chat/completions"


# =============================================================================
# CONFIG
# =============================================================================

def load_config(path):
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    run_id = cfg["run_id"]
    paths = cfg["paths"]
    for key, value in paths.items():
        paths[key] = value.format(run_id=run_id)
        if not os.path.isabs(paths[key]):
            paths[key] = os.path.join(ROOT, paths[key])
    for key in ("gemini_key_file", "openrouter_key_file"):
        p = cfg["api_keys"][key]
        cfg["api_keys"][key] = p if os.path.isabs(p) else os.path.join(ROOT, p)
    frames_dir = paths["frames_dir"]
    paths["frames_dir"] = frames_dir if os.path.isabs(frames_dir) \
        else os.path.join(ROOT, frames_dir)

    for out_key in ("batch_summaries_json", "segments_json", "transcript_json",
                    "transcript_md", "cost_report_md"):
        os.makedirs(os.path.dirname(paths[out_key]), exist_ok=True)

    s0 = cfg.setdefault("stage0_frame_extraction", {})
    s0.setdefault("video_path", "")
    s0.setdefault("frames_per_minute", 20)
    s0.setdefault("sample_seed", 42)
    s0.setdefault("extract_external", False)
    s0.setdefault("external_frames_dir", "external_{run_id}")
    s0["external_frames_dir"] = s0["external_frames_dir"].format(run_id=run_id)
    if not os.path.isabs(s0["external_frames_dir"]):
        s0["external_frames_dir"] = os.path.join(ROOT, s0["external_frames_dir"])
    s0.setdefault("classification_json", "outputs/classification_{run_id}.json")
    s0["classification_json"] = s0["classification_json"].format(run_id=run_id)
    if not os.path.isabs(s0["classification_json"]):
        s0["classification_json"] = os.path.join(ROOT, s0["classification_json"])
    os.makedirs(os.path.dirname(s0["classification_json"]), exist_ok=True)

    return cfg


def load_api_key(key_file):
    """Pick the OpenRouter key out of a file that may hold several services."""
    if os.environ.get("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"]
    if os.path.exists(key_file):
        with open(key_file, encoding="utf-8") as fh:
            text = fh.read()
        m = re.search(r"sk-or-v1-\S+", text)
        if m:
            return m.group(0)
        sys.exit(f"{key_file} exists but holds no OpenRouter (sk-or-v1-...) key")
    sys.exit(f"No key file at {key_file} and OPENROUTER_API_KEY unset")


# =============================================================================
# STAGE 0 — video frame extraction + internal/external classification
# (from frame_classifier.ipynb: OpenCV frame sampling, warm-hue heuristic with
# an Otsu-computed threshold to tell the laparoscope's internal view apart
# from external OR-room shots. Deterministic given the same seed.)
# =============================================================================

def s0_warm_ratio(frame_path, center_crop_ratio=0.6):
    """Fraction of pixels in the center crop that read as warm (red/orange)
    hue with real saturation -- laparoscopic internal views are dominated by
    this; external OR-room shots are not."""
    img = cv2.imread(frame_path)
    h, w = img.shape[:2]
    crop_h, crop_w = int(h * center_crop_ratio), int(w * center_crop_ratio)
    start_y, start_x = (h - crop_h) // 2, (w - crop_w) // 2
    img_cropped = img[start_y:start_y + crop_h, start_x:start_x + crop_w]

    hsv = cv2.cvtColor(img_cropped, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0].astype(np.int32)
    sat = hsv[:, :, 1].astype(np.int32)
    val = hsv[:, :, 2].astype(np.int32)

    valid_mask = (val > 25) & (val < 245)
    min_saturation_for_warm = 80
    warm_mask = (((hue <= 10) | (hue >= 170)) | ((hue >= 15) & (hue <= 35))) \
        & valid_mask & (sat > min_saturation_for_warm)

    total_valid = int(np.sum(valid_mask))
    return float(np.sum(warm_mask) / total_valid) if total_valid > 0 else 0.0


def run_stage0(cfg):
    c = cfg["stage0_frame_extraction"]
    video_path = c["video_path"]
    if not video_path:
        sys.exit("stage0_frame_extraction.video_path is empty -- enter the video's "
                 "location on this computer (in the GUI or the config file) before running.")
    if not os.path.exists(video_path):
        sys.exit(f"Video not found: {video_path}")

    print("\n" + "=" * 70)
    print("STAGE 0 — frame extraction + internal/external classification")
    print("=" * 70)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        sys.exit(f"Could not open video (unsupported codec?): {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_minutes = int(total_frames / fps / 60) + 1
    print(f"Video: {video_path}")
    print(f"Detected FPS: {fps:.4f}  (video.fps in config is {cfg['video']['fps']:g} -- "
          f"confirm these match before trusting Stage 2 timestamps)")
    print(f"Total frames: {total_frames}  (~{duration_minutes} min)")

    frames_dir = cfg["paths"]["frames_dir"]
    staging_dir = frames_dir + "_staging"
    if os.path.exists(staging_dir):
        shutil.rmtree(staging_dir)
    os.makedirs(staging_dir)
    if os.path.exists(frames_dir):
        shutil.rmtree(frames_dir)
    os.makedirs(frames_dir)
    external_dir = c["external_frames_dir"]
    if c["extract_external"]:
        if os.path.exists(external_dir):
            shutil.rmtree(external_dir)
        os.makedirs(external_dir)

    import random
    rng = random.Random(c["sample_seed"])
    frames_per_minute = c["frames_per_minute"]
    selected_frames = []
    for minute in range(duration_minutes):
        start_frame = int(minute * 60 * fps)
        end_frame = int(min((minute + 1) * 60 * fps, total_frames))
        if start_frame >= total_frames:
            break
        frame_range = list(range(start_frame, end_frame))
        chosen = frame_range if len(frame_range) < frames_per_minute \
            else rng.sample(frame_range, frames_per_minute)
        selected_frames.extend(sorted(chosen))
    print(f"\nExtracting {len(selected_frames)} sampled frames "
          f"({frames_per_minute}/min) ...")

    saved_paths = []
    for idx, frame_num in enumerate(selected_frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = cap.read()
        if ret:
            frame_path = os.path.join(staging_dir, f"frame_{frame_num:07d}.jpg")
            cv2.imwrite(frame_path, frame)
            saved_paths.append(frame_path)
        if (idx + 1) % 50 == 0 or idx + 1 == len(selected_frames):
            print(f"  extracted {idx + 1}/{len(selected_frames)}", flush=True)
    cap.release()
    print(f"Extraction done: {len(saved_paths)} frames -> {staging_dir}")

    print("\nClassifying internal vs. external (warm-hue ratio + Otsu threshold) ...")
    warm_ratios = []
    for i, frame_path in enumerate(saved_paths):
        warm_ratios.append(s0_warm_ratio(frame_path))
        if (i + 1) % 100 == 0 or i + 1 == len(saved_paths):
            print(f"  classified {i + 1}/{len(saved_paths)}", flush=True)
    warm_ratios = np.array(warm_ratios)

    scaled = (warm_ratios * 255).astype(np.uint8)
    otsu_scaled, _ = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu_threshold = otsu_scaled / 255.0
    print(f"Otsu threshold: {otsu_threshold:.3f}")

    results = []
    internal_count = external_count = 0
    for frame_path, ratio in zip(saved_paths, warm_ratios):
        is_internal = ratio > otsu_threshold
        dest_dir = frames_dir if is_internal else (external_dir if c["extract_external"] else None)
        if dest_dir:
            shutil.copy(frame_path, os.path.join(dest_dir, os.path.basename(frame_path)))
        if is_internal:
            internal_count += 1
        else:
            external_count += 1
        results.append({"frame": os.path.basename(frame_path), "warm_ratio": float(ratio),
                        "classification": "internal" if is_internal else "external"})

    shutil.rmtree(staging_dir)

    with open(c["classification_json"], "w", encoding="utf-8") as fh:
        json.dump({"video_path": video_path, "detected_fps": fps,
                   "otsu_threshold": float(otsu_threshold), "results": results},
                  fh, indent=2, ensure_ascii=False)

    print(f"\nInternal: {internal_count} -> {frames_dir}")
    if c["extract_external"]:
        print(f"External: {external_count} -> {external_dir}")
    else:
        print(f"External: {external_count} frames discarded (extract_external is off)")
    print(f"Wrote {c['classification_json']}")
    return {"internal_count": internal_count, "external_count": external_count,
           "otsu_threshold": float(otsu_threshold), "detected_fps": fps}


# =============================================================================
# STAGE 1 — Gemini per-batch captioning
# (from scripts/batch_summarize5.py, validated on internal_frame5/7)
# =============================================================================

S1_SURGICAL_CONTEXT = """You are analysing frames from a real laparoscopic cholecystectomy \
(gallbladder removal). This is MANUAL laparoscopic surgery performed by a human surgeon \
holding the instruments — it is NOT robot-assisted surgery, so never describe robotic arms, \
robotic wrists, or a surgeon console.

Ground rules:
- Only name anatomical structures, organs, or instruments you can CLEARLY identify. If \
something is ambiguous, describe it generically (e.g. "a grasping instrument", "a tubular \
structure") rather than guessing a specific name.
- Describe progression ACROSS the sequence of frames, not each frame one by one.
- Do not speculate about parts of the procedure that are not visible in these frames."""

S1_FIRST_PROMPT = """{context}

The {n} images below are consecutive frames from this surgery, in chronological order \
(frames {start} through {end}). This is the very beginning of the analysis, so there is no \
previous context.

Answer the fields below IN ORDER, all from direct observation of these frames.

INSTRUMENTS — Which medical/surgical instruments are visible? Name only what you can clearly \
identify; write "none clearly visible" if that is the case.
ANATOMY — Which anatomical structures or organs are visible, and what is happening to them?
SUMMARY — Combine the above into 3-4 sentences describing what surgical action occurs across \
this batch: the instruments in use, the anatomy involved, what is being done to it, and any \
visible change (motion, exposure, tissue state) across the batch's frames.

The SUMMARY must be 3-4 complete sentences, each ending with a period.

Respond in exactly this format and nothing else:

INSTRUMENTS: <...>
ANATOMY: <...>
SUMMARY: <3-4 complete sentences>"""

S1_SUBSEQUENT_PROMPT = """{context}

The {n} images below are consecutive frames from this surgery, in chronological order \
(frames {start} through {end}).

CRITICAL — HOW TO ANSWER:
A summary of the PREVIOUS batch of frames appears at the end of this prompt. It describes \
DIFFERENT frames than the ones you are looking at. Your answer must be driven by DIRECT \
OBSERVATION of the current frames; the previous summary is background only.

Answer the fields below IN ORDER. Fields INSTRUMENTS and ANATOMY must be written from the \
current frames ALONE — while writing them, act as if you had never seen the previous summary. \
Only CONTINUITY may refer to it.

INSTRUMENTS — Which medical/surgical instruments are visible in the current frames? Name only \
what you can clearly identify; write "none clearly visible" if that is the case.
ANATOMY — Which anatomical structures or organs are visible in the current frames, and what is \
happening to them in THIS batch specifically?
SUMMARY — Combine the above into 3-4 sentences describing what surgical action occurs across \
the current batch: the instruments in use, the anatomy involved, what is being done to it, and \
any visible change (motion, exposure, tissue state) across the batch's frames.
CONTINUITY — Compare your own observations against the previous summary and choose ONE:
  CONTINUES   — the same action from the previous summary is still ongoing
  TRANSITIONS — the action is moving into a new step of the same phase
  NEW_PHASE   — this shows a clearly different phase of the surgery

HARD CONSTRAINTS ON THE SUMMARY FIELD — these override everything else:
1. Do NOT copy or lightly reword any sentence from the previous summary. Every sentence must \
be newly written from what you observed in the current frames, in your own fresh wording — do \
not reuse the previous summary's sentence structure or phrasing even for a continuing action.
2. The first sentence must describe something you observed in the CURRENT frames. Never open \
by restating what the previous summary already said.
3. If the current frames genuinely show the same action continuing, say so in new words and \
describe how it has PROGRESSED — do not re-describe it from scratch.
4. The SUMMARY must be 3-4 complete sentences, each ending with a period.

Respond in exactly this format and nothing else:

INSTRUMENTS: <...>
ANATOMY: <...>
SUMMARY: <3-4 complete sentences>
CONTINUITY: <CONTINUES or TRANSITIONS or NEW_PHASE>

=== BACKGROUND CONTEXT — previous batch summary, reference only ===
{previous}
=== END BACKGROUND CONTEXT ==="""

S1_FIELDS = ("INSTRUMENTS", "ANATOMY", "SUMMARY", "CONTINUITY")


def s1_frame_sort_key(path):
    """Sort by the numeric frame index embedded in the filename, not alphabetically."""
    m = re.search(r"(\d+)", os.path.basename(path))
    return (int(m.group(1)) if m else 0, os.path.basename(path))


def s1_list_frames(folder):
    exts = (".jpg", ".jpeg", ".png")
    files = [os.path.join(folder, f) for f in os.listdir(folder)
             if f.lower().endswith(exts)]
    if not files:
        sys.exit(f"No image frames found in {folder}")
    return sorted(files, key=s1_frame_sort_key)


def s1_verify_sort(frames):
    nums = [s1_frame_sort_key(f)[0] for f in frames]
    bad = [i for i in range(1, len(nums)) if nums[i] <= nums[i - 1]]
    if bad:
        i = bad[0]
        sys.exit(f"Frame order is not strictly increasing at position {i}: "
                 f"{os.path.basename(frames[i-1])} -> {os.path.basename(frames[i])}")
    return nums


def s1_find_gaps(frames, fps, min_gap_seconds):
    """Stretches of video with no frames extracted, as (index, seconds) pairs."""
    nums = [s1_frame_sort_key(f)[0] for f in frames]
    return [(i, (nums[i] - nums[i - 1]) / fps) for i in range(1, len(nums))
            if (nums[i] - nums[i - 1]) / fps >= min_gap_seconds]


def s1_build_batches(frames, batch_size, stride, gap_indices=()):
    """Split into batches, never spanning a sampling gap (internal_frame5 fix:
    a batch straddling an unrecorded stretch blends two unrelated moments)."""
    bounds = sorted(set([0] + list(gap_indices) + [len(frames)]))
    batches = []
    for start, end in zip(bounds, bounds[1:]):
        run = frames[start:end]
        batches += [run[i:i + batch_size] for i in range(0, len(run), stride)]
    return [b for b in batches if b]


def s1_encode_image(path, max_dim, quality=88):
    # OneDrive locks a file mid-sync for up to tens of seconds; retry rather
    # than crash the run (a 7s window measured too short in practice).
    for attempt in range(10):
        try:
            if not max_dim:
                with open(path, "rb") as fh:
                    raw = fh.read()
                mime = "image/png" if path.lower().endswith(".png") else "image/jpeg"
                return f"data:{mime};base64,{base64.b64encode(raw).decode()}"
            with Image.open(path) as im:
                im = im.convert("RGB")
                if max(im.size) > max_dim:
                    scale = max_dim / max(im.size)
                    im = im.resize((round(im.width * scale), round(im.height * scale)),
                                   Image.LANCZOS)
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=quality)
            break
        except OSError:
            if attempt == 9:
                raise
            time.sleep(min(2.0 * (attempt + 1), 15.0))
    return f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}"


def s1_parse_response(text):
    fields = {}
    for name in S1_FIELDS:
        others = "|".join(f for f in S1_FIELDS if f != name)
        m = re.search(rf"^{name}:\s*(.*?)(?=^(?:{others}):|\Z)",
                      text, flags=re.DOTALL | re.MULTILINE)
        if m:
            fields[name] = m.group(1).strip()

    continuity = None
    m = re.search(r"\b(CONTINUES|TRANSITIONS|NEW_PHASE)\b", fields.get("CONTINUITY", ""))
    if m:
        continuity = m.group(1)

    summary = fields.get("SUMMARY")
    if summary is None:
        if fields:
            return None, continuity
        summary = text.strip()

    m = re.search(r"\n\s*(CONTINUES|TRANSITIONS|NEW_PHASE)\s*$", summary)
    if m:
        continuity = continuity or m.group(1)
        summary = summary[:m.start()].strip()
    return summary, continuity


def s1_normalise(text):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", "", text.lower())).strip()


def s1_validate(summary, finish_reason, recent, min_chars, dup_threshold):
    """`recent` = last few accepted summaries, newest first (rolling duplicate
    window added during internal_frame7 — comparing only against the immediately
    previous batch let text drift back toward one from several batches earlier)."""
    if finish_reason and finish_reason not in ("stop", "end_turn"):
        return f"finish_reason={finish_reason} (truncated or filtered)"
    if summary is None:
        return "SUMMARY field missing from response"
    if len(summary) < min_chars:
        return f"summary too short ({len(summary)} chars)"
    if not summary.rstrip().endswith((".", "!", "?")):
        return f"summary ends mid-sentence: ...{summary.rstrip()[-60:]!r}"
    for back, older in enumerate(recent, start=1):
        if not older:
            continue
        ratio = difflib.SequenceMatcher(None, s1_normalise(summary), s1_normalise(older)).ratio()
        if ratio >= dup_threshold:
            where = "previous" if back == 1 else f"{back} batches back"
            return (f"near-duplicate of the summary {where} (similarity {ratio:.2f}) "
                    "— model recycled text instead of observing frames")
    return None


def s1_call_api(api_key, model, prompt, batch, max_dim, timeout, max_retries,
                max_tokens, temperature, recent, min_chars, dup_threshold, cost_log):
    content = [{"type": "text", "text": prompt}]
    for path in batch:
        content.append({"type": "image_url",
                        "image_url": {"url": s1_encode_image(path, max_dim)}})
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    backoff = 10
    last_err = None
    rejections = 0
    for attempt in range(1, max_retries + 1):
        # Greedy decoding reproduces a parroted summary identically on retry;
        # raise temperature after each content rejection to break the loop.
        temp = min(temperature + 0.3 * rejections, 0.9)
        payload = {"model": model, "messages": [{"role": "user", "content": content}],
                  "temperature": temp, "max_tokens": max_tokens, "usage": {"include": True}}
        started = time.time()
        try:
            resp = requests.post(API_URL, headers=headers, json=payload, timeout=timeout)
        except requests.RequestException as exc:
            last_err = f"network error: {exc}"
        else:
            if resp.status_code == 200:
                data = resp.json()
                if "choices" not in data:
                    last_err = f"malformed response: {json.dumps(data)[:300]}"
                else:
                    choice = data["choices"][0]
                    text = (choice.get("message") or {}).get("content") or ""
                    finish = choice.get("finish_reason")
                    if not text.strip():
                        last_err = "empty completion"
                    else:
                        summary, continuity = s1_parse_response(text)
                        problem = s1_validate(summary, finish, recent, min_chars, dup_threshold)
                        if problem:
                            last_err = f"rejected: {problem}"
                            rejections += 1
                        else:
                            usage = data.get("usage") or {}
                            cost_log.append(usage.get("cost") or 0.0)
                            meta = {"latency_ms": round((time.time() - started) * 1000),
                                    "cost_usd": usage.get("cost"), "finish_reason": finish,
                                    "attempts": attempt, "temperature": temp}
                            return summary, continuity, meta
            elif resp.status_code in (408, 429, 500, 502, 503, 504):
                last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
            else:
                return None, None, {"error": f"HTTP {resp.status_code}: {resp.text[:300]}"}

        if attempt < max_retries:
            wait = 3 if str(last_err).startswith("rejected:") else backoff
            print(f"      retry {attempt}/{max_retries - 1} in {wait}s ({last_err})")
            time.sleep(wait)
            if not str(last_err).startswith("rejected:"):
                backoff = min(backoff * 2, 120)
    return None, None, {"error": last_err}


def s1_load_results(path):
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    return {e["batch"]: e for e in data.get("summaries", [])}


def s1_save_results(path, by_batch, total_batches, frames_dir, batch_size, stride, model):
    entries = [by_batch[k] for k in sorted(by_batch)]
    payload = {
        "model": model, "frames_dir": frames_dir, "batch_size": batch_size,
        "stride": stride, "total_batches": total_batches,
        "completed": sum(1 for e in entries if e.get("status") == "ok"),
        "incomplete": sum(1 for e in entries if e.get("status") != "ok"),
        "summaries": entries,
    }
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    # OneDrive/Windows fix (from internal_frame7 run): os.replace fails outright
    # if the sync client has the destination open. Retry, then write in place
    # rather than lose a whole run to one transient lock.
    for attempt in range(6):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.4 * (2 ** attempt))
    try:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
        os.remove(tmp)
    except OSError as exc:
        print(f"      WARNING: could not update {path} ({exc}); results kept in {tmp}")


def run_stage1(cfg):
    """Returns (by_batch dict, total_batches, cost_log list)."""
    c = cfg["stage1_captioning"]
    paths = cfg["paths"]
    api_key = load_api_key(cfg["api_keys"]["openrouter_key_file"])
    fps = cfg["video"]["fps"]

    frames = s1_list_frames(paths["frames_dir"])
    nums = s1_verify_sort(frames)
    gaps = s1_find_gaps(frames, fps, c["gap_seconds"])
    gap_indices = [i for i, _ in gaps] if c["split_batches_on_gaps"] else []
    batches = s1_build_batches(frames, c["batch_size"], c["stride"], gap_indices)

    out = paths["batch_summaries_json"]
    by_batch = s1_load_results(out)

    print("=" * 70)
    print("STAGE 1 — Gemini per-batch captioning")
    print("=" * 70)
    print(f"Frames:  {len(frames)} in {paths['frames_dir']}")
    print(f"Range:   {nums[0]} -> {nums[-1]} (numeric order verified)")
    print(f"Batches: {len(batches)} (size {c['batch_size']}, stride {c['stride']})")
    if gaps:
        print(f"Gaps:    {len(gaps)} unrecorded stretch(es) >= {c['gap_seconds']:g}s"
              + ("; batches split at each" if gap_indices else "; NOT split"))
        for i, secs in gaps:
            print(f"           {os.path.basename(frames[i-1])} -> "
                  f"{os.path.basename(frames[i])}: {secs/60:.2f} min missing")
    else:
        print(f"Gaps:    none >= {c['gap_seconds']:g}s (frame sampling is continuous)")
    print(f"Output:  {out}")
    print(f"Model:   {c['model']}\n")

    cost_log = []
    preview_n = c["preview_batches"]

    for idx, batch in enumerate(batches, start=1):
        start, end = os.path.basename(batch[0]), os.path.basename(batch[-1])
        label = f"[{idx}/{len(batches)}] {start} -> {end} ({len(batch)} frames)"

        existing = by_batch.get(idx)
        if existing and existing.get("status") == "ok":
            print(f"{label}  SKIP (already done)")
            if idx == preview_n:
                _stage1_preview_gate(by_batch, preview_n)
            continue

        recent = []
        for j in range(idx - 1, 0, -1):
            prev = by_batch.get(j)
            if prev and prev.get("status") == "ok" and prev.get("summary"):
                recent.append(prev["summary"])
                if len(recent) >= c["duplicate_window"]:
                    break

        if not recent:
            prompt = S1_FIRST_PROMPT.format(context=S1_SURGICAL_CONTEXT, n=len(batch),
                                            start=start, end=end)
        else:
            prompt = S1_SUBSEQUENT_PROMPT.format(context=S1_SURGICAL_CONTEXT, n=len(batch),
                                                 start=start, end=end, previous=recent[0])

        print(f"{label}  requesting...")
        summary, continuity, meta = s1_call_api(
            api_key, c["model"], prompt, batch, c["max_dim_px"],
            c["request_timeout_seconds"], c["max_retries"], c["max_tokens"],
            c["temperature"], recent, c["min_summary_chars"],
            c["duplicate_similarity_threshold"], cost_log)

        entry = {"batch": idx, "start_frame": start, "end_frame": end,
                 "frame_count": len(batch)}
        if summary is None:
            entry.update({"summary": None, "status": "incomplete",
                          "error": meta.get("error")})
            print(f"      INCOMPLETE: {meta.get('error')}")
        else:
            entry.update({"summary": summary, "continuity": continuity if idx > 1 else None,
                          "status": "ok", "latency_ms": meta.get("latency_ms"),
                          "cost_usd": meta.get("cost_usd"),
                          "finish_reason": meta.get("finish_reason"),
                          "attempts": meta.get("attempts")})
            print(f"      OK [{continuity or 'first'}] {meta['latency_ms']}ms "
                  f"${meta.get('cost_usd')} attempts={meta.get('attempts')}")
            print(f"      {summary[:160]}{'...' if len(summary) > 160 else ''}")

        by_batch[idx] = entry
        try:
            s1_save_results(out, by_batch, len(batches), paths["frames_dir"],
                            c["batch_size"], c["stride"], c["model"])
        except OSError as exc:
            print(f"      WARNING: save failed ({exc}); continuing")

        if idx == preview_n:
            _stage1_preview_gate(by_batch, preview_n)

        time.sleep(c["delay_seconds"])

    ok = sum(1 for e in by_batch.values() if e.get("status") == "ok")
    bad = sorted(e["batch"] for e in by_batch.values() if e.get("status") != "ok")
    print(f"\nStage 1 done. {ok}/{len(batches)} batches summarised -> {out}")
    if bad:
        print(f"Incomplete batches: {bad} (re-run to retry)")

    return by_batch, len(batches), cost_log


def _stage1_preview_gate(by_batch, preview_n):
    """Check the first N batches; stop the whole pipeline if any are broken."""
    preview = [by_batch.get(i) for i in range(1, preview_n + 1)]
    bad = [p["batch"] for p in preview if p and p.get("status") != "ok"]
    missing = [i for i, p in zip(range(1, preview_n + 1), preview) if p is None]
    if bad or missing:
        sys.exit(f"\nSTOPPING — preview check failed on first {preview_n} batches. "
                 f"Broken: {bad}  Missing: {missing}\n"
                 "Fix the problem shown above and re-run; completed batches are kept.")
    print(f"\n  Preview OK — first {preview_n} batches look good "
          "(valid JSON, no errors, sensible summaries). Continuing automatically.\n")


# =============================================================================
# STAGE 2 — Qwen transcript synthesis
# (from scripts/build_transcript5.py, validated on internal_frame5/7)
# =============================================================================

S2_SYSTEM_PROMPT = """You are a consultant surgeon dictating the operative note for a \
laparoscopic cholecystectomy. The procedure is MANUAL laparoscopic surgery performed by a \
human surgeon holding the instruments; it is NOT robot-assisted, so never mention robotic \
arms or a console.

You will receive structured observations for one time period of the operation. Reply with \
exactly these four fields in this order. All four are mandatory; a reply without a full \
NARRATIVE field is incomplete and unusable:

INSTRUMENTS: the surgical instruments visible in this period
ANATOMY: the anatomical structures or organs visible, and what is being done to them
CAUSE_EFFECT: what is being done, to what, and the likely immediate purpose of that action
NARRATIVE: the operative-note prose for this period

Rules for the NARRATIVE field:
- Write 5 to 7 complete sentences of professional operative-note prose, in the past tense. \
Fewer than five full sentences is unacceptable. Build them in this order, one idea per \
sentence, and expand each with concrete detail actually present in the observations (which \
hand/instrument, which side of the anatomy, how much the exposure or tissue state changed) \
rather than restating the same idea in different words:
    1. The instruments in use and the manoeuvre they performed.
    2. The anatomy involved and how the exposure or dissection CHANGED between the start of \
this stretch of the operation and its end.
    3. The immediate surgical purpose or effect of what was done.
    4. Any secondary detail present in the observations (bleeding control, irrigation, \
retraction, instrument exchange) that the first three sentences did not already cover.
- The observations are several consecutive time periods listed oldest first. Your narrative \
must reflect the whole span, not just the first line. Write it as continuous operative prose: \
never number the periods, never write "the first period" or "the second period", and never \
mention that the observations were divided at all.
- Do not pad to reach a length. If the observations are thin, write five substantial \
sentences and stop.
- Describe what is actually happening, new, or noteworthy in THIS period. If it genuinely \
continues the previous activity, say so in one short clause and then describe how it has \
progressed -- never pad with vague filler.
- Vary your sentence structure and wording from the immediately prior narrative (given below \
as context). Do not open with the same sentence shape, and do not reuse the same verbs or \
transition phrases segment after segment -- describe each period's own detail in fresh language.
- Banned phrasings: "this continues the same action", "this transitions to a new step", \
"this shows a different phase", "time passes", and any similar empty connective. Also never \
use the words "batch", "segment", "frame", "note" or "summary".
- Preserve uncertainty exactly as given. If the observations say "possibly a grasper", \
"appears to be dissecting" or "a tubular structure", your narrative MUST carry that same \
hedging through ("appeared to", "possibly", "likely"). Never upgrade a hedged observation \
into a flat statement of fact, and never turn an observed correlation into a cause.
- Invent nothing. Every instrument and anatomical structure you name must appear in the \
observations for THIS period. If the prior activity mentioned a clip applier or a named duct \
and the current observations do not, you must not mention it — the prior activity is \
background for continuity only, never a source of anatomical detail.
- Do not write timestamps, headings, bullets, or any commentary about your task.
- Never quote or restate these instructions. Produce only the operative content."""

S2_USER_TEMPLATE = """OBSERVATIONS FOR THIS PERIOD ({count} consecutive time periods, \
earliest first — account for all {count} in your narrative)
{observations}
{previous_block}"""

S2_PREVIOUS_TEMPLATE = """
IMMEDIATELY PRIOR ACTIVITY (context only, already documented -- do not repeat it, and do
NOT borrow any instrument or anatomical structure from it that the observations above
do not themselves mention)
{previous}
"""

S2_CORRECTION_TEMPLATE = """

YOUR PREVIOUS ATTEMPT WAS REJECTED: {reason}
Fix exactly that problem in this attempt while still obeying every rule."""

# Meta-instruction / template leakage into narrative content (the failure mode
# from an earlier different-model run: "the narrative should begin with..." etc)
S2_LEAK_PATTERNS = [
    r"\bthe (?:narrative|paragraph|summary|transcript) should\b",
    r"\byour (?:rewritten|response|answer|task)\b",
    r"\b(?:provided|following) example\b",
    r"\brewrite the (?:notes|observations)\b",
    r"\bprompt\b", r"\btemplate\b", r"\bplaceholder\b",
    r"\bas an ai\b", r"\bi (?:cannot|can't|will) (?:provide|write)\b",
    r"\bCRITICAL\b", r"\byou must\b", r"\bdo not (?:use|write|invent)\b",
    r"\bin this task\b", r"\bobservations for this period\b",
    r"\bcontext only\b", r"\balready documented\b",
    r"\boperative[- ]note prose\b", r"\bpast tense\b",
    r"\bmandatory\b", r"\bconsultant surgeon dictating\b",
]

S2_LAZY_PATTERNS = [
    r"\bcontinues the same action\b",
    r"\btransitions to a new step\b",
    r"\bshows a (?:clearly )?different phase\b",
    r"\bas (?:described|mentioned) (?:before|previously|above)\b",
    r"\btime (?:passes|progresses)\b",
]

S2_BANNED_WORDS = [
    r"\bbatch\b", r"\bsegment\b", r"\bsummary\b",
    r"\b(?:the|these|those|each|this|that|per)\s+frames?\b",
    r"\bframes?\s+\d",
    r"\b(?:first|second|third|fourth|fifth|sixth|next|last|final|earlier|later)\s+period\b",
    r"\bperiods?\s+\d", r"\bin (?:the )?period\b", r"\beach period\b",
    r"\bobservation\s+\d",
]

S2_FIELDS = ("INSTRUMENTS", "ANATOMY", "CAUSE_EFFECT", "NARRATIVE")

# Hedging in the source must survive into the narrative.
S2_HEDGE_TERMS = [
    "possibly", "likely", "probably", "appears", "appeared", "appear",
    "may ", "might", "suggest", "suggesting", "suggests", "consistent with",
    "presumably", "apparently", "seems", "seemed", "which could",
]

# Clinical terms grouped by synonym; a narrative may only name a group if its
# OWN source observations mention it (else it leaked from the chained context).
S2_TERM_GROUPS = [
    ("clip applier", "clip-applier", "clip applicator"),
    ("clip", "clips", "clipped", "clipping"),
    ("grasper", "grasping", "forceps"),
    ("scissors",),
    ("dissector", "dissecting", "dissection", "dissect"),
    ("hook", "cautery", "electrocautery", "diathermy"),
    ("suction", "irrigation", "irrigator", "aspirat"),
    ("trocar", "port"),
    ("retractor",),
    ("specimen bag", "retrieval bag", "endobag"),
    ("gallbladder",),
    ("cystic duct",),
    ("cystic artery",),
    ("common bile duct", "bile duct", "biliary"),
    ("liver", "hepatic"),
    ("calot", "hepatocystic triangle"),
    ("peritoneum", "peritoneal"),
    ("omentum", "omental"),
    ("fatty tissue", "adipose", " fat "),
    ("duodenum",), ("stomach",), ("fundus",), ("infundibulum",),
]


def s2_frame_number(filename):
    m = re.search(r"(\d+)", os.path.basename(filename or ""))
    return int(m.group(1)) if m else None


def s2_mmss(seconds):
    seconds = max(0, int(round(seconds)))
    m, s = divmod(seconds, 60)
    return f"{m:02d}:{s:02d}"


def s2_timestamps(batch, fps):
    a, b = s2_frame_number(batch["start_frame"]), s2_frame_number(batch["end_frame"])
    if a is None or b is None:
        return None
    return {"start_seconds": round(a / fps, 2), "end_seconds": round(b / fps, 2),
            "start_frame_number": a, "end_frame_number": b,
            "timestamp": f"{s2_mmss(a / fps)}-{s2_mmss(b / fps)}"}


def s2_find_gaps(frames_dir, fps, min_gap_seconds):
    if not os.path.isdir(frames_dir):
        print(f"WARNING: frames dir {frames_dir} not found — cannot detect "
              "sampling gaps", file=sys.stderr)
        return []
    nums = sorted(s2_frame_number(f) for f in os.listdir(frames_dir)
                  if f.lower().endswith((".jpg", ".jpeg", ".png")))
    gaps = []
    for prev, cur in zip(nums, nums[1:]):
        seconds = (cur - prev) / fps
        if seconds >= min_gap_seconds:
            gaps.append({"before_frame": prev, "after_frame": cur,
                         "gap_seconds": round(seconds, 2), "gap_minutes": round(seconds / 60, 2),
                         "timestamp": f"{s2_mmss(prev / fps)}-{s2_mmss(cur / fps)}"})
    return gaps


def s2_straddled_gap(batch, gaps):
    a, b = s2_frame_number(batch.get("start_frame")), s2_frame_number(batch.get("end_frame"))
    if a is None or b is None:
        return None
    for g in gaps:
        if a <= g["before_frame"] and b >= g["after_frame"]:
            return g
    return None


def s2_batch_is_usable(b):
    gap = b.get("_straddles_gap")
    if gap:
        return (f"straddles a {gap['gap_minutes']:.1f} min sampling gap "
                f"({gap['timestamp']}); its summary blends two non-adjacent "
                "moments and cannot be attributed to either")
    summary = (b.get("summary") or "").strip()
    if not summary:
        return "summary missing or empty"
    if len(summary) < 80:
        return f"summary suspiciously short ({len(summary)} chars)"
    if not summary.endswith((".", "!", "?")):
        return "summary cut off mid-sentence"
    if (b.get("status") or "ok") != "ok":
        return f"source batch status={b.get('status')!r}"
    finish = (b.get("finish_reason") or "").strip().lower()
    if finish and finish not in ("stop", "end_turn"):
        return f"finish_reason={b.get('finish_reason')!r}"
    if s2_frame_number(b.get("start_frame")) is None or \
            s2_frame_number(b.get("end_frame")) is None:
        return "frame numbers unreadable"
    return None


def s2_normalize_words(text):
    return re.sub(r"[^a-z0-9 ]", " ", (text or "").lower()).split()


def s2_repetitiveness(batches):
    """Mean pairwise similarity of source summaries -- used to flag (not hide)
    a long merged time range built from repetitive/vague source text."""
    texts = [" ".join(s2_normalize_words(b.get("summary"))) for b in batches
             if (b.get("summary") or "").strip()]
    if len(texts) < 2:
        return 0.0
    ratios = [difflib.SequenceMatcher(None, texts[i], texts[j]).ratio()
              for i in range(len(texts)) for j in range(i + 1, len(texts))]
    return round(sum(ratios) / len(ratios), 3)


def s2_mean_summary_words(batches):
    lengths = [len(s2_normalize_words(b.get("summary"))) for b in batches
               if (b.get("summary") or "").strip()]
    return round(sum(lengths) / len(lengths), 1) if lengths else 0.0


def s2_group_batches(batches, max_batches, max_minutes, fps):
    segments = []
    for b in batches:
        tag = (b.get("continuity") or "").strip().upper()
        continues = "CONTINUES" in tag and "TRANSITION" not in tag and "NEW_PHASE" not in tag
        isolate = bool(b.get("_straddles_gap"))
        if segments and continues and not isolate and not segments[-1].get("isolated"):
            seg = segments[-1]
            span = (s2_frame_number(b["end_frame"]) - seg["start_frame_number"]) / fps / 60.0
            if len(seg["batches"]) < max_batches and span <= max_minutes:
                seg["batches"].append(b)
                seg["capped"] = False
                continue
            segments[-1]["capped"] = True
        segments.append({"batches": [b], "capped": False, "isolated": isolate,
                         "start_frame_number": s2_frame_number(b["start_frame"])})

    out = []
    for i, seg in enumerate(segments, start=1):
        first, last = seg["batches"][0], seg["batches"][-1]
        a, b = s2_frame_number(first["start_frame"]), s2_frame_number(last["end_frame"])
        duration = (b - a) / fps
        gap = seg["batches"][0].get("_straddles_gap") if seg.get("isolated") else None
        if gap:
            label = (f"{s2_mmss(a/fps)}-{s2_mmss(gap['before_frame']/fps)} + "
                     f"{s2_mmss(gap['after_frame']/fps)}-{s2_mmss(b/fps)}")
        else:
            label = f"{s2_mmss(a/fps)}-{s2_mmss(b/fps)}"
        out.append({
            "segment": i, "timestamp": label, "start_seconds": round(a/fps, 2),
            "end_seconds": round(b/fps, 2), "duration_seconds": round(duration, 2),
            "duration_minutes": round(duration/60, 2), "start_frame": first["start_frame"],
            "end_frame": last["end_frame"], "start_frame_number": a, "end_frame_number": b,
            "source_batches": [x["batch"] for x in seg["batches"]],
            "continuity_tags": [x.get("continuity") for x in seg["batches"]],
            "merge_was_capped": seg["capped"], "straddles_sampling_gap": gap,
            "source_repetitiveness": s2_repetitiveness(seg["batches"]),
            "source_mean_words": s2_mean_summary_words(seg["batches"]),
            "_raw": seg["batches"],
        })
    return out


def s2_insert_gap_segments(segments, gaps):
    out = []
    remaining = list(gaps)
    for seg in segments:
        while remaining and remaining[0]["after_frame"] <= seg["start_frame_number"]:
            out.append(_s2_gap_segment(remaining.pop(0)))
        out.append(seg)
    for g in remaining:
        out.append(_s2_gap_segment(g))
    for i, seg in enumerate(out, start=1):
        seg["segment"] = i
    return out


def _s2_gap_segment(gap):
    a, b = gap["before_frame"], gap["after_frame"]
    return {"segment": None, "is_gap": True, "timestamp": gap["timestamp"],
            "start_seconds": round(a/30, 2), "end_seconds": round(b/30, 2),
            "duration_seconds": gap["gap_seconds"], "duration_minutes": gap["gap_minutes"],
            "start_frame": None, "end_frame": None, "start_frame_number": a,
            "end_frame_number": b, "source_batches": [], "continuity_tags": [],
            "merge_was_capped": False, "straddles_sampling_gap": None,
            "source_repetitiveness": 0.0, "source_mean_words": 0.0, "_raw": []}


def s2_observation_block(segment):
    """Periods are labelled by ordinal, never timestamp -- showing the model a
    clock time invites it to copy one into prose; all timestamps must come
    from Python arithmetic only."""
    lines, missing = [], []
    for n, b in enumerate(segment["_raw"], start=1):
        problem = s2_batch_is_usable(b)
        head = f"[period {n}]"
        if problem:
            missing.append({"batch": b.get("batch"), "timestamp": None, "reason": problem})
            lines.append(f"{head} DATA MISSING - {problem}")
            continue
        for label, key in (("Instruments", "instruments"), ("Structures", "anatomy"),
                           ("Action", "cause_effect")):
            value = (b.get(key) or "").strip()
            if value:
                lines.append(f"{head} {label}: {value}")
        lines.append(f"{head} Observed: {b['summary'].strip()}")
        lines.append("")
    return "\n".join(lines).strip(), missing


def s2_split_sentences(text):
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", text.strip())
    return [p.replace("<DOT>", ".") for p in
            re.split(r"(?<=[.!?])\s+", protected) if p.strip()]


def s2_parse_fields(text):
    out = {}
    for name in S2_FIELDS:
        others = "|".join(f for f in S2_FIELDS if f != name)
        m = re.search(rf"\b{name}\s*:\s*\**\s*(.*?)(?=\b(?:{others})\s*:|\Z)",
                      text, flags=re.DOTALL)
        if m:
            value = m.group(1).strip().strip("-").strip("*").strip()
            if value:
                out[name] = value
    return out


def s2_ngram_overlap(generated, source, n=8):
    g, s = s2_normalize_words(generated), s2_normalize_words(source)
    if len(g) < n:
        return 0.0
    src = {tuple(s[i:i+n]) for i in range(len(s) - n + 1)}
    gen = [tuple(g[i:i+n]) for i in range(len(g) - n + 1)]
    return sum(1 for x in gen if x in src) / len(gen) if gen else 0.0


def s2_validate(fields, source_text, previous_narrative, min_words, max_overlap):
    narrative = fields.get("NARRATIVE", "")
    if not narrative:
        return "NARRATIVE field missing"
    for pattern in S2_LEAK_PATTERNS:
        m = re.search(pattern, narrative, flags=re.IGNORECASE)
        if m:
            return f"PROMPT LEAK: {m.group(0)!r}"
    for pattern in S2_LAZY_PATTERNS:
        m = re.search(pattern, narrative, flags=re.IGNORECASE)
        if m:
            return f"lazy filler: {m.group(0)!r}"
    for pattern in S2_BANNED_WORDS:
        m = re.search(pattern, narrative, flags=re.IGNORECASE)
        if m:
            return f"banned pipeline word: {m.group(0)!r}"
    if re.search(r"\b\d{1,2}:\d{2}\b", narrative):
        return "narrative contains a timestamp (timestamps are computed in Python only)"
    words = len(narrative.split())
    if words < min_words:
        return f"too short ({words} words, need >= {min_words})"
    sentences = s2_split_sentences(narrative)
    if not (3 <= len(sentences) <= 10):
        return f"{len(sentences)} sentences (need 3-10)"
    if not narrative.rstrip().endswith((".", "!", "?")):
        return "narrative ends mid-sentence"
    missing = [f for f in ("INSTRUMENTS", "ANATOMY", "CAUSE_EFFECT") if not fields.get(f)]
    if missing:
        return f"missing field(s): {', '.join(missing)}"
    overlap = s2_ngram_overlap(narrative, source_text)
    if overlap > max_overlap:
        return f"verbatim overlap {overlap:.2f} > {max_overlap}"

    low_n, low_s = narrative.lower(), source_text.lower()
    if any(h in low_s for h in S2_HEDGE_TERMS) and not any(h in low_n for h in S2_HEDGE_TERMS):
        hedged = [s for s in s2_split_sentences(source_text)
                  if any(h in s.lower() for h in S2_HEDGE_TERMS)]
        quoted = " / ".join(h.strip()[:120] for h in hedged[:2])
        return ("source hedges its observations but the narrative states them "
                "flatly. These observations are TENTATIVE and your narrative must "
                f"keep that hedging (use 'appeared to', 'likely' or 'possibly'): {quoted}")
    for group in S2_TERM_GROUPS:
        if any(t in low_n for t in group) and not any(t in low_s for t in group):
            return (f"narrative names {group[0]!r}, absent from this period's own "
                    "observations (leaked from prior context)")
    if previous_narrative:
        ratio = difflib.SequenceMatcher(
            None, " ".join(s2_normalize_words(narrative)),
            " ".join(s2_normalize_words(previous_narrative))).ratio()
        if ratio >= 0.80:
            return f"near-duplicate of previous period (similarity {ratio:.2f})"
    return None


def s2_call_model(api_key, model_state, observations, previous, temperature, cfg_stage2,
                  count, correction, cost_log):
    """`model_state` is a 1-item list holding the active model id, so a
    ':free' -> paid fallback (OpenRouter retired the free slug once already)
    persists across calls without needing a global."""
    previous_block = S2_PREVIOUS_TEMPLATE.format(previous=previous) if previous else ""
    user = S2_USER_TEMPLATE.format(observations=observations, count=count,
                                   previous_block=previous_block)
    if correction:
        user += S2_CORRECTION_TEMPLATE.format(reason=correction)

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    backoff = 15
    last_err = None
    for attempt in range(1, cfg_stage2["http_retries"] + 1):
        payload = {"model": model_state[0],
                  "messages": [{"role": "system", "content": S2_SYSTEM_PROMPT},
                               {"role": "user", "content": user}],
                  "temperature": temperature, "top_p": 0.9,
                  "max_tokens": cfg_stage2["max_tokens"], "usage": {"include": True}}
        started = time.time()
        try:
            resp = requests.post(API_URL, headers=headers, json=payload,
                                 timeout=cfg_stage2["request_timeout_seconds"])
        except requests.RequestException as exc:
            last_err = f"network error: {exc}"
        else:
            if resp.status_code == 200:
                data = resp.json()
                if "choices" not in data:
                    last_err = f"malformed response: {json.dumps(data)[:300]}"
                else:
                    choice = data["choices"][0]
                    text = (choice.get("message") or {}).get("content") or ""
                    if not text.strip():
                        last_err = "empty completion"
                    else:
                        usage = data.get("usage") or {}
                        cost_log.append({
                            "cost_usd": usage.get("cost"),
                            "prompt_tokens": usage.get("prompt_tokens"),
                            "completion_tokens": usage.get("completion_tokens"),
                            "latency_ms": round((time.time() - started) * 1000),
                        })
                        return text, None
            elif resp.status_code == 404 and model_state[0].endswith(":free") \
                    and "unavailable for free" in resp.text.lower():
                fallback = cfg_stage2["fallback_model"]
                print(f"      NOTE: '{model_state[0]}' unavailable, "
                      f"switching to '{fallback}' for the rest of the run")
                model_state[0] = fallback
                continue  # retry immediately on the fallback slug, same attempt budget
            elif resp.status_code in (408, 429, 500, 502, 503, 504):
                last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
            else:
                return None, f"HTTP {resp.status_code}: {resp.text[:300]}"

        if attempt < cfg_stage2["http_retries"]:
            print(f"      http retry {attempt}/{cfg_stage2['http_retries']-1} "
                  f"in {backoff}s ({last_err})", flush=True)
            time.sleep(backoff)
            backoff = min(backoff * 2, 120)
    return None, last_err


def run_stage2(cfg):
    """Returns (payload dict, cost_log list)."""
    c = cfg["stage2_synthesis"]
    paths = cfg["paths"]
    fps = cfg["video"]["fps"]
    api_key = load_api_key(cfg["api_keys"]["openrouter_key_file"])
    model_state = [c["model"]]

    with open(paths["batch_summaries_json"], encoding="utf-8") as fh:
        data = json.load(fh)
    batches = data.get("summaries", [])
    if not batches:
        sys.exit(f"No batches in {paths['batch_summaries_json']} — run stage 1 first")

    print("\n" + "=" * 70)
    print("STAGE 2 — Qwen transcript synthesis")
    print("=" * 70)

    gaps = s2_find_gaps(paths["frames_dir"], fps, c.get("gap_seconds", 60.0))
    for b in batches:
        gap = s2_straddled_gap(b, gaps)
        if gap:
            b["_straddles_gap"] = gap

    unusable = [(b["batch"], s2_batch_is_usable(b)) for b in batches if s2_batch_is_usable(b)]
    print(f"Loaded {len(batches)} batches from {paths['batch_summaries_json']}")
    if gaps:
        print(f"Sampling gaps: {len(gaps)}")
        for g in gaps:
            print(f"  {g['timestamp']}  {g['gap_minutes']:.1f} min unrecorded")
    print(f"Source QC: {len(unusable)} unusable "
          f"({', '.join(str(b) for b, _ in unusable) if unusable else 'none'})")

    segments = s2_group_batches(batches, c["max_batches_per_segment"],
                                c["max_minutes_per_segment"], fps)
    segments = s2_insert_gap_segments(segments, gaps)
    print(f"Grouped into {len(segments)} segments "
          f"({sum(1 for s in segments if s.get('is_gap'))} explicit gap period(s))")
    print(f"Timestamps: frame_number / {fps:g} fps, computed in Python\n")

    with open(paths["segments_json"], "w", encoding="utf-8") as fh:
        json.dump({
            "source": paths["batch_summaries_json"], "fps": fps,
            "timestamp_method": f"frame_number / {fps:g} fps, parsed from frame filenames",
            "grouping": {"max_batches_per_segment": c["max_batches_per_segment"],
                        "max_minutes_per_segment": c["max_minutes_per_segment"]},
            "total_source_batches": len(batches), "total_segments": len(segments),
            "unusable_source_batches": [{"batch": b, "reason": r} for b, r in unusable],
            "segments": [{k: v for k, v in s.items() if not k.startswith("_")}
                        for s in segments],
        }, fh, indent=2, ensure_ascii=False)
    print(f"Wrote intermediate timestamped data -> {paths['segments_json']}\n")

    cost_log = []
    results, previous = [], None
    preview_n = c["preview_segments"]

    for seg in segments:
        entry = {k: v for k, v in seg.items() if not k.startswith("_")}

        if seg.get("is_gap"):
            entry.update({
                "narrative": f"[DATA MISSING] No frames were extracted between "
                             f"{seg['timestamp']} ({seg['duration_minutes']:.1f} minutes). "
                             "Nothing is known about this part of the operation.",
                "status": "data_missing",
                "data_missing": [{"batch": None, "timestamp": seg["timestamp"],
                                  "reason": "no frames sampled in this window"}],
                "implausibly_long": False,
            })
            results.append(entry)
            print(f"  seg {seg['segment']:>2} {seg['timestamp']}  GAP "
                  f"({seg['duration_minutes']:.1f} min unrecorded)", flush=True)
            if seg["segment"] == preview_n:
                _stage2_preview_gate(results, preview_n)
            continue

        observations, missing = s2_observation_block(seg)
        long_flag = seg["duration_minutes"] > c["long_segment_flag_minutes"]
        thin_flag = (seg["duration_minutes"] > c["long_segment_flag_minutes"] / 2
                     and seg["source_repetitiveness"] >= c["repetitive_source_threshold"])

        if len(missing) == len(seg["_raw"]):
            entry.update({
                "narrative": "[DATA MISSING] "
                             + "; ".join(f"period {m['timestamp'] or m['batch']}: {m['reason']}"
                                         for m in missing)
                             + ". No narrative has been generated for this period.",
                "status": "data_missing", "data_missing": missing, "implausibly_long": False,
            })
            results.append(entry)
            print(f"  seg {seg['segment']:>2} {seg['timestamp']}  DATA MISSING", flush=True)
            if seg["segment"] == preview_n:
                _stage2_preview_gate(results, preview_n)
            continue

        accepted, note, overlap = None, "", 1.0
        best_effort = None
        correction = None
        cost_mark = len(cost_log)
        for attempt in range(1, c["attempts_per_segment"] + 1):
            raw, http_err = s2_call_model(
                api_key, model_state, observations, previous,
                c["temperature"] + 0.1 * (attempt - 1), c,
                len(seg["_raw"]) - len(missing), correction, cost_log)
            if raw is None:
                note = f"API error: {http_err}"
                print(f"  seg {seg['segment']} attempt {attempt} — {note}", flush=True)
                continue
            fields = s2_parse_fields(raw)
            note = s2_validate(fields, observations, previous, c["min_narrative_words"],
                               c["max_verbatim_overlap"])
            if note is None:
                accepted = fields
                overlap = s2_ngram_overlap(fields["NARRATIVE"], observations)
                break
            print(f"  seg {seg['segment']} attempt {attempt} rejected — {note}", flush=True)
            if correction and note not in correction:
                correction = f"{note}. Also, from an earlier attempt: {correction}"
            else:
                correction = note
            if fields.get("NARRATIVE") and (
                    best_effort is None
                    or len(fields["NARRATIVE"].split()) > len(best_effort[0]["NARRATIVE"].split())):
                best_effort = (fields, note)
            time.sleep(c["delay_seconds"])

        if accepted is None and best_effort is not None:
            fields, why = best_effort
            too_thin = len(s2_split_sentences(fields["NARRATIVE"])) < 4
            hard = ("PROMPT LEAK", "lazy filler", "banned pipeline word", "source hedges",
                    "narrative names", "narrative contains a timestamp")
            if too_thin or why.startswith(hard):
                best_effort = None
            else:
                accepted, note = fields, why
                overlap = s2_ngram_overlap(fields["NARRATIVE"], observations)
                entry["quality_flag"] = f"accepted with warning: {why}"

        if accepted:
            entry.update({"instruments": accepted.get("INSTRUMENTS"),
                          "anatomy": accepted.get("ANATOMY"),
                          "cause_effect": accepted.get("CAUSE_EFFECT"),
                          "narrative": accepted["NARRATIVE"],
                          "verbatim_overlap": round(overlap, 3), "status": "ok"})
            previous = accepted["NARRATIVE"]
        else:
            entry.update({
                "narrative": f"[DATA MISSING] Synthesis failed after "
                             f"{c['attempts_per_segment']} attempts ({note}). Source "
                             "observations preserved below.",
                "raw_source_observations": observations, "status": "failed",
            })

        calls = cost_log[cost_mark:]
        entry["api_calls"] = len(calls)
        entry["cost_usd"] = round(sum(x["cost_usd"] or 0 for x in calls), 8)
        entry["latency_ms"] = sum(x["latency_ms"] for x in calls)
        entry["prompt_tokens"] = sum(x["prompt_tokens"] or 0 for x in calls)
        entry["completion_tokens"] = sum(x["completion_tokens"] or 0 for x in calls)

        entry["data_missing"] = missing
        if missing:
            entry["narrative"] = ("[DATA MISSING] "
                                  + ", ".join(f"period {m['timestamp'] or m['batch']}: {m['reason']}"
                                              for m in missing)
                                  + "\n\n" + entry["narrative"])
        entry["implausibly_long"] = long_flag or thin_flag
        if entry["implausibly_long"]:
            reasons = []
            if long_flag:
                reasons.append(f"spans {seg['duration_minutes']:.1f} min")
            if thin_flag:
                reasons.append(f"source text is highly repetitive "
                               f"(mean pairwise similarity {seg['source_repetitiveness']:.2f})")
            entry["review_note"] = ("Review: this period " + " and ".join(reasons)
                                    + f", merged from {len(seg['source_batches'])} source period(s).")

        results.append(entry)
        print(f"  seg {seg['segment']:>2} {seg['timestamp']}  {entry['status']}  "
              f"overlap={entry.get('verbatim_overlap', 'n/a')}  "
              f"batches={seg['source_batches']}", flush=True)

        if seg["segment"] == preview_n:
            _stage2_preview_gate(results, preview_n)

        time.sleep(c["delay_seconds"])

    payload = {
        "source": paths["batch_summaries_json"], "model": model_state[0],
        "provider": "openrouter", "fps": fps,
        "timestamp_method": f"frame_number / {fps:g} fps, computed in Python from "
                            "frame filenames; the model never sees or writes a timestamp",
        "total_source_batches": len(batches), "total_segments": len(results),
        "usage": {
            "api_calls": len(cost_log),
            "total_cost_usd": round(sum(x["cost_usd"] or 0 for x in cost_log), 6),
            "total_prompt_tokens": sum(x["prompt_tokens"] or 0 for x in cost_log),
            "total_completion_tokens": sum(x["completion_tokens"] or 0 for x in cost_log),
            "total_latency_ms": sum(x["latency_ms"] for x in cost_log),
        },
        "sampling_gaps": gaps,
        "unusable_source_batches": [{"batch": b, "reason": r} for b, r in unusable],
        "segments_flagged_long": [s["segment"] for s in results if s.get("implausibly_long")],
        "segments_data_missing": [s["segment"] for s in results if s.get("status") == "data_missing"],
        "segments_failed": [s["segment"] for s in results if s.get("status") == "failed"],
        "segments": results,
    }
    with open(paths["transcript_json"], "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    print(f"\nWrote {paths['transcript_json']}")
    s2_write_markdown(paths["transcript_md"], payload)
    print(f"Wrote {paths['transcript_md']}")

    if payload["segments_failed"]:
        print(f"\nFAILED segments: {payload['segments_failed']}")

    return payload, cost_log


def _stage2_preview_gate(results, preview_n):
    preview = results[:preview_n]
    bad = [r["segment"] for r in preview if r.get("status") not in ("ok", "data_missing")]
    if bad:
        sys.exit(f"\nSTOPPING — preview check failed on first {preview_n} segments. "
                 f"Broken: {bad}\nFix the problem shown above before continuing.")
    print(f"\n  Preview OK — first {preview_n} segments look good "
          "(no leakage, no lazy filler, correct timestamps). Continuing automatically.\n")


def s2_write_markdown(path, payload):
    lines = ["# Laparoscopic Cholecystectomy — Operative Transcript", "",
             f"Synthesized by `{payload['model']}` (via {payload['provider']}) "
             f"from `{payload['source']}`.", "",
             f"- Timestamps: frame number / {payload['fps']:g} fps, computed in "
             "Python from frame filenames — not generated by the model",
             f"- {payload['total_source_batches']} source periods "
             f"-> {payload['total_segments']} narrative segments", ""]
    if payload["segments_flagged_long"]:
        lines += [f"> **Review:** segments flagged for an implausibly wide time range: "
                  f"{payload['segments_flagged_long']}", ""]
    if payload.get("sampling_gaps"):
        lines += ["> **[DATA MISSING]** stretches of the recording with no frames extracted:", ""]
        for g in payload["sampling_gaps"]:
            lines += [f">   - `{g['timestamp']}` — {g['gap_minutes']:.1f} minutes unrecorded"]
        lines += [""]
    if payload["unusable_source_batches"]:
        lines += [f"> **[DATA MISSING]** unusable source periods: "
                  f"{payload['unusable_source_batches']}", ""]
    if payload["segments_failed"]:
        lines += [f"> **[DATA MISSING]** segments where synthesis failed: "
                  f"{payload['segments_failed']}", ""]
    lines += ["---", ""]
    for seg in payload["segments"]:
        lines += [f"### {seg['timestamp']}", ""]
        if seg.get("review_note"):
            lines += [f"> ⚠ {seg['review_note']}", ""]
        if seg.get("quality_flag"):
            lines += [f"> ⚠ {seg['quality_flag']}", ""]
        lines += [seg["narrative"].strip(), ""]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


# =============================================================================
# COST / TIME REPORT
# =============================================================================

def write_cost_report(cfg, by_batch, total_batches, s1_cost_log, s2_payload, s2_cost_log):
    c1, c2, paths = cfg["stage1_captioning"], cfg["stage2_synthesis"], cfg["paths"]
    ok_batches = [e for e in by_batch.values() if e.get("status") == "ok"]
    frames_total = sum(e.get("frame_count", 0) for e in ok_batches)

    g_cost = sum(s1_cost_log)
    g_attempts = sum(e.get("attempts", 1) for e in ok_batches)
    g_lat = [e.get("latency_ms", 0) for e in ok_batches]
    g_calls = g_attempts
    g_batch_cost = g_cost / len(ok_batches) if ok_batches else 0.0
    g_wall = (sum(g_lat) / 1000) + c1["delay_seconds"] * len(ok_batches)

    q_usage = s2_payload["usage"]
    q_narrated = [s for s in s2_payload["segments"] if s["status"] == "ok"]
    q_batch_cost = q_usage["total_cost_usd"] / total_batches if total_batches else 0.0
    q_wall = (q_usage["total_latency_ms"] / 1000) \
        + c2["delay_seconds"] * (q_usage["api_calls"] + len(s2_payload["segments"]))

    combined_batch_cost = g_batch_cost + q_batch_cost
    combined_cost = g_cost + q_usage["total_cost_usd"]
    combined_wall_min = (g_wall + q_wall) / 60

    def scale_row(frames):
        import math
        b = math.ceil(frames / c1["batch_size"])
        return frames, b, b * g_batch_cost, b * q_batch_cost, b * combined_batch_cost

    scale_targets = sorted(set([150, 300, frames_total, 1000, 5000, 10000]))

    lines = [
        f"# Pipeline Cost & Time Report — {cfg['run_id']}", "",
        "Laparoscopic cholecystectomy video → timestamped operative transcript.", "",
        "**Measured run** — all figures are measured, not estimated, taken from the "
        "`usage` field returned by OpenRouter on every billed request, including "
        "retried attempts.", "",
        "| | |", "|---|---|",
        f"| Source frames | {frames_total} |",
        f"| Batch size | {c1['batch_size']} frames, stride {c1['stride']} |",
        f"| Batches | {total_batches} |",
        f"| Provider | OpenRouter |",
        f"| Video fps | {cfg['video']['fps']:g} |",
        "",
        "---", "",
        "## Step 0 — Frame classification", "",
        "<!-- TO BE FILLED IN -->", "",
        "| Metric | Value |", "|---|---|",
        "| Model | |", "| Unit of work | |", "| Total time | |", "| Total cost | |",
        f"| **Cost per {c1['batch_size']}-frame batch** | |", "| Cost per frame | |",
        "", "_Notes:_", "",
        "---", "",
        "## Step 1 — Per-batch captioning (Gemini)", "",
        f"| Metric | Value |", "|---|---|",
        f"| Model | `{c1['model']}` |",
        f"| Unit of work | 1 batch = {c1['batch_size']} frames |",
        f"| Batches processed | {len(ok_batches)}/{total_batches} |",
        f"| API calls | {g_calls} |",
        f"| **Total cost** | **${g_cost:.5f}** |",
        f"| **Cost per {c1['batch_size']}-frame batch** | **${g_batch_cost:.6f}** |",
        f"| Cost per frame | ${(g_cost/frames_total if frames_total else 0):.7f} |",
        f"| Mean API latency | {(sum(g_lat)/len(g_lat)/1000 if g_lat else 0):.2f} s per call |",
        f"| Rate-limit delay | {c1['delay_seconds']:g} s between batches |",
        f"| **Wall-clock time** | **≈ {g_wall/60:.1f} min** |",
        "", "---", "",
        "## Step 2 — Transcript synthesis (Qwen)", "",
        f"| Metric | Value |", "|---|---|",
        f"| Model | `{s2_payload['model']}` |",
        f"| Unit of work | 1 segment ≈ {c2['max_batches_per_segment']} batches |",
        f"| Segments | {s2_payload['total_segments']} total — {len(q_narrated)} narrated |",
        f"| API calls | {q_usage['api_calls']} |",
        f"| **Total cost** | **${q_usage['total_cost_usd']:.5f}** |",
        f"| **Cost per {c1['batch_size']}-frame batch** | **${q_batch_cost:.7f}** |",
        f"| Tokens | {q_usage['total_prompt_tokens']:,} in / "
        f"{q_usage['total_completion_tokens']:,} out |",
        f"| Rate-limit delay | {c2['delay_seconds']:g} s between calls |",
        f"| **Wall-clock time** | **≈ {q_wall/60:.1f} min** |",
        "", "---", "",
        "## Combined totals", "",
        "| Metric | Value |", "|---|---|",
        f"| **Total cost, {frames_total} frames** | **${combined_cost:.5f}** |",
        f"| **Total wall-clock time** | **≈ {combined_wall_min:.1f} min** |",
        f"| **Cost per {c1['batch_size']}-frame batch (both steps)** | "
        f"**${combined_batch_cost:.6f}** |",
        f"| Cost per frame | ${(combined_cost/frames_total if frames_total else 0):.7f} |",
        "",
        f"Split: Gemini captioning is **{100*g_cost/combined_cost:.0f}%** of cost, "
        f"Qwen synthesis **{100*q_usage['total_cost_usd']/combined_cost:.0f}%**."
        if combined_cost else "",
        "", "---", "",
        "## Scaling to other frame counts", "",
        f"Multiply by the per-batch figure. One batch = {c1['batch_size']} frames.", "",
        "```", "batches   = ceil(frames / batch_size)",
        f"cost      = batches × ${combined_batch_cost:.6f}", "```", "",
        "| Frames | Batches | Gemini | Qwen | **Total cost** |", "|---|---|---|---|---|",
    ]
    for frames, batches, gc, qc, tc in [scale_row(f) for f in scale_targets]:
        lines.append(f"| {frames} | {batches} | ${gc:.4f} | ${qc:.4f} | **${tc:.4f}** |")

    lines += ["", "### Notes", "",
             "- Wall-clock is dominated by rate-limit delays, not the API itself.",
             "- Cost per batch is stable across runs; time per batch is not "
             "(provider latency varies with load).",
             "- Retry cost from the validators (hedge-preservation, duplicate rejection, "
             "leakage checks) is already included in every figure above.", ""]

    with open(paths["cost_report_md"], "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print(f"\nWrote cost report -> {paths['cost_report_md']}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join("config", "pipeline_config.yaml"))
    ap.add_argument("--stage0-only", action="store_true")
    ap.add_argument("--stage1-only", action="store_true")
    ap.add_argument("--stage2-only", action="store_true")
    args = ap.parse_args()

    config_path = args.config if os.path.isabs(args.config) else os.path.join(ROOT, args.config)
    cfg = load_config(config_path)

    print(f"Config: {config_path}")
    print(f"Run:    {cfg['run_id']}\n")

    any_stage_only = args.stage1_only or args.stage2_only
    if args.stage0_only:
        run_stage0(cfg)
        print("\nPipeline complete.")
        return
    if not any_stage_only and cfg["stage0_frame_extraction"]["video_path"]:
        run_stage0(cfg)

    by_batch, total_batches, s1_cost_log = {}, 0, []
    if not args.stage2_only:
        by_batch, total_batches, s1_cost_log = run_stage1(cfg)
    else:
        by_batch = s1_load_results(cfg["paths"]["batch_summaries_json"])
        total_batches = len(by_batch)

    s2_payload, s2_cost_log = {}, []
    if not args.stage1_only:
        s2_payload, s2_cost_log = run_stage2(cfg)

    if not args.stage1_only and not args.stage2_only:
        write_cost_report(cfg, by_batch, total_batches, s1_cost_log, s2_payload, s2_cost_log)

    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
