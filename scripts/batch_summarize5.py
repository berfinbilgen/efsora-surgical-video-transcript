#!/usr/bin/env python3
"""
Per-batch Gemini captioning of laparoscopic cholecystectomy frames (internal_frame5).

Frames are sorted by their embedded numeric frame index, split into
non-overlapping batches of 15, and each batch is sent to Gemini as a single
multi-image request. From batch 2 onward the previous batch's summary is passed
as background context, with the model instructed to prioritise fresh
observation of the current frames.

Results accumulate into a single JSON file (summary_batch5.json). The file is
rewritten after every batch, so an interrupted run loses nothing and re-running
resumes where it left off. A failed batch is recorded as incomplete and the run
continues.

Usage:
    python scripts/batch_summarize5.py --limit 3      # first 3 batches only
    python scripts/batch_summarize5.py                # all remaining batches
    python scripts/batch_summarize5.py --only 7 --force
"""

import argparse
import base64
import difflib
import io
import json
import os
import re
import sys
import time

import requests
from PIL import Image

API_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "google/gemini-2.5-flash-lite"

SURGICAL_CONTEXT = """You are analysing frames from a real laparoscopic cholecystectomy \
(gallbladder removal). This is MANUAL laparoscopic surgery performed by a human surgeon \
holding the instruments — it is NOT robot-assisted surgery, so never describe robotic arms, \
robotic wrists, or a surgeon console.

Ground rules:
- Only name anatomical structures, organs, or instruments you can CLEARLY identify. If \
something is ambiguous, describe it generically (e.g. "a grasping instrument", "a tubular \
structure") rather than guessing a specific name.
- Describe progression ACROSS the sequence of frames, not each frame one by one.
- Do not speculate about parts of the procedure that are not visible in these frames."""

FIRST_PROMPT = """{context}

The {n} images below are consecutive frames from this surgery, in chronological order \
(frames {start} through {end}). This is the very beginning of the analysis, so there is no \
previous context.

Answer the fields below IN ORDER, all from direct observation of these frames.

INSTRUMENTS — Which medical/surgical instruments are visible? Name only what you can clearly \
identify; write "none clearly visible" if that is the case.
ANATOMY — Which anatomical structures or organs are visible, and what is happening to them?
SUMMARY — Combine the above into 2-3 sentences describing what surgical action occurs across \
this batch: the instruments in use, the anatomy involved, and what is being done to it.

The SUMMARY must be 2-3 complete sentences, each ending with a period.

Respond in exactly this format and nothing else:

INSTRUMENTS: <...>
ANATOMY: <...>
SUMMARY: <2-3 complete sentences>"""

SUBSEQUENT_PROMPT = """{context}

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
SUMMARY — Combine the above into 2-3 sentences describing what surgical action occurs across \
the current batch: the instruments in use, the anatomy involved, and what is being done to it.
CONTINUITY — Compare your own observations against the previous summary and choose ONE:
  CONTINUES   — the same action from the previous summary is still ongoing
  TRANSITIONS — the action is moving into a new step of the same phase
  NEW_PHASE   — this shows a clearly different phase of the surgery

HARD CONSTRAINTS ON THE SUMMARY FIELD — these override everything else:
1. Do NOT copy or lightly reword any sentence from the previous summary. Every sentence must \
be newly written from what you observed in the current frames.
2. The first sentence must describe something you observed in the CURRENT frames. Never open \
by restating what the previous summary already said.
3. If the current frames genuinely show the same action continuing, say so in new words and \
describe how it has PROGRESSED — do not re-describe it from scratch.
4. The SUMMARY must be 2-3 complete sentences, each ending with a period.

Respond in exactly this format and nothing else:

INSTRUMENTS: <...>
ANATOMY: <...>
SUMMARY: <2-3 complete sentences>
CONTINUITY: <CONTINUES or TRANSITIONS or NEW_PHASE>

=== BACKGROUND CONTEXT — previous batch summary, reference only ===
{previous}
=== END BACKGROUND CONTEXT ==="""


# ---------- frames ----------

def frame_sort_key(path):
    """Sort by the numeric frame index embedded in the filename."""
    m = re.search(r"(\d+)", os.path.basename(path))
    return (int(m.group(1)) if m else 0, os.path.basename(path))


def list_frames(folder):
    exts = (".jpg", ".jpeg", ".png")
    files = [
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith(exts)
    ]
    if not files:
        sys.exit(f"No image frames found in {folder}")
    return sorted(files, key=frame_sort_key)


def verify_sort(frames):
    """Confirm the numeric indices are strictly increasing; abort if not."""
    nums = [frame_sort_key(f)[0] for f in frames]
    bad = [i for i in range(1, len(nums)) if nums[i] <= nums[i - 1]]
    if bad:
        i = bad[0]
        sys.exit(
            f"Frame order is not strictly increasing at position {i}: "
            f"{os.path.basename(frames[i - 1])} -> {os.path.basename(frames[i])}"
        )
    return nums


def find_gaps(frames, fps, min_gap_seconds):
    """Stretches of video with no frames extracted, as (index, seconds) pairs.

    `index` is the position of the first frame AFTER the gap.
    """
    nums = [frame_sort_key(f)[0] for f in frames]
    return [(i, (nums[i] - nums[i - 1]) / fps)
            for i in range(1, len(nums))
            if (nums[i] - nums[i - 1]) / fps >= min_gap_seconds]


def build_batches(frames, batch_size, stride, gap_indices=()):
    """Split frames into batches, never spanning a sampling gap.

    A batch straddling a gap is not one continuous action: its summary silently
    blends two moments far apart in the operation and cannot be attributed to
    either. Starting a fresh batch at each gap keeps every batch contiguous.
    """
    bounds = sorted(set([0] + list(gap_indices) + [len(frames)]))
    batches = []
    for start, end in zip(bounds, bounds[1:]):
        run = frames[start:end]
        batches += [run[i:i + batch_size] for i in range(0, len(run), stride)]
    return [b for b in batches if b]


def encode_image(path, max_dim, quality=88):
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
    return f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}"


# ---------- response handling ----------

VALID_CONTINUITY = {"CONTINUES", "TRANSITIONS", "NEW_PHASE"}
MIN_SUMMARY_CHARS = 80
FIELDS = ("INSTRUMENTS", "ANATOMY", "SUMMARY", "CONTINUITY")
# Above this normalised similarity to the previous batch, treat the summary as
# parroted context rather than fresh observation.
MAX_SIMILARITY = 0.85


def parse_response(text):
    """Pull SUMMARY and CONTINUITY out of the labelled response.

    The observation fields (INSTRUMENTS/ANATOMY) exist only to force the model to
    look at the current frames before writing the summary; they are not saved.
    """
    fields = {}
    for name in FIELDS:
        others = "|".join(f for f in FIELDS if f != name)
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
            # Labels were used but SUMMARY is missing — caller rejects and retries.
            return None, continuity
        summary = text.strip()

    # The model sometimes ends with a bare CONTINUES/TRANSITIONS/NEW_PHASE token
    # instead of the labelled field; strip it and use it if we have nothing else.
    m = re.search(r"\n\s*(CONTINUES|TRANSITIONS|NEW_PHASE)\s*$", summary)
    if m:
        continuity = continuity or m.group(1)
        summary = summary[:m.start()].strip()

    return summary, continuity


def normalise(text):
    """Lowercase, strip punctuation and collapse whitespace, for similarity checks."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", "", text.lower())).strip()


def validate(summary, finish_reason, recent=()):
    """`recent` is the last few accepted summaries, newest first.

    Comparing against only the immediately previous batch lets a summary drift
    back toward one from several batches earlier, which reads as the model
    recycling text rather than observing; a rolling window catches that.
    """
    if finish_reason and finish_reason not in ("stop", "end_turn"):
        return f"finish_reason={finish_reason} (truncated or filtered)"
    if summary is None:
        return "SUMMARY field missing from response"
    if len(summary) < MIN_SUMMARY_CHARS:
        return f"summary too short ({len(summary)} chars)"
    if not summary.rstrip().endswith((".", "!", "?")):
        return f"summary ends mid-sentence: ...{summary.rstrip()[-60:]!r}"
    for back, older in enumerate(recent, start=1):
        if not older:
            continue
        ratio = difflib.SequenceMatcher(
            None, normalise(summary), normalise(older)).ratio()
        if ratio >= MAX_SIMILARITY:
            where = "previous" if back == 1 else f"{back} batches back"
            return (f"near-duplicate of the summary {where} (similarity "
                    f"{ratio:.2f}) — model recycled text instead of observing frames")
    return None


# ---------- API ----------

def load_api_key(key_file):
    if os.environ.get("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"]
    if os.path.exists(key_file):
        with open(key_file) as fh:
            m = re.search(r"sk-or-v1-\S+", fh.read())
            if m:
                return m.group(0)
    sys.exit(f"No OpenRouter key found in {key_file} or OPENROUTER_API_KEY")


def call_api(api_key, prompt, batch, max_dim, timeout, max_retries,
             max_tokens, temperature, recent=()):
    content = [{"type": "text", "text": prompt}]
    for path in batch:
        content.append({"type": "image_url",
                        "image_url": {"url": encode_image(path, max_dim)}})

    headers = {"Authorization": f"Bearer {api_key}",
               "Content-Type": "application/json"}

    backoff = 10
    last_err = None
    rejections = 0
    for attempt in range(1, max_retries + 1):
        # Greedy decoding reproduces a parroted summary identically on every
        # retry, so raise the temperature after each content rejection.
        temp = min(temperature + 0.3 * rejections, 0.9)
        payload = {
            "model": MODEL,
            "messages": [{"role": "user", "content": content}],
            "temperature": temp,
            "max_tokens": max_tokens,
            "usage": {"include": True},
        }
        started = time.time()
        try:
            resp = requests.post(API_URL, headers=headers, json=payload,
                                 timeout=timeout)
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
                        summary, continuity = parse_response(text)
                        problem = validate(summary, finish, recent)
                        if problem:
                            last_err = f"rejected: {problem}"
                            rejections += 1
                        else:
                            meta = {
                                "latency_ms": round((time.time() - started) * 1000),
                                "cost_usd": (data.get("usage") or {}).get("cost"),
                                "finish_reason": finish,
                                "attempts": attempt,
                                "temperature": temp,
                            }
                            return summary, continuity, meta
            elif resp.status_code in (408, 429, 500, 502, 503, 504):
                last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
            else:
                return None, None, {"error": f"HTTP {resp.status_code}: {resp.text[:300]}"}

        if attempt < max_retries:
            # Content rejections are not rate limits — retry quickly.
            wait = 3 if str(last_err).startswith("rejected:") else backoff
            print(f"      retry {attempt}/{max_retries - 1} in {wait}s ({last_err})")
            time.sleep(wait)
            if not str(last_err).startswith("rejected:"):
                backoff = min(backoff * 2, 120)

    return None, None, {"error": last_err}


# ---------- results file ----------

def load_results(path):
    if not os.path.exists(path):
        return {}
    with open(path) as fh:
        data = json.load(fh)
    return {e["batch"]: e for e in data.get("summaries", [])}


def save_results(path, by_batch, total_batches, frames_dir, batch_size, stride):
    entries = [by_batch[k] for k in sorted(by_batch)]
    payload = {
        "model": MODEL,
        "frames_dir": frames_dir,
        "batch_size": batch_size,
        "stride": stride,
        "total_batches": total_batches,
        "completed": sum(1 for e in entries if e.get("status") == "ok"),
        "incomplete": sum(1 for e in entries if e.get("status") != "ok"),
        "summaries": entries,
    }
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)

    # On Windows os.replace fails outright if anything holds the destination
    # open. Inside a OneDrive folder the sync client grabs each new version to
    # upload it, so a rewrite after every batch will eventually collide. Retry,
    # then fall back to writing in place -- losing a whole run to a transient
    # file lock is far worse than briefly giving up atomicity.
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
        print(f"      WARNING: could not update {path} ({exc}); "
              f"results kept in {tmp}")


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", default="internal_frame5")
    ap.add_argument("--out", default=os.path.join("batch_summaries",
                                                  "summary_batch5.json"))
    ap.add_argument("--batch-size", type=int, default=15)
    ap.add_argument("--stride", type=int, default=15)
    ap.add_argument("--delay", type=float, default=6.0,
                    help="seconds between requests (rate limiting)")
    ap.add_argument("--max-dim", type=int, default=768,
                    help="downscale long edge to this many px (0 = originals)")
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--max-retries", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=700,
                    help="output cap; covers the observation fields plus summary")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=0, help="stop after N batches")
    ap.add_argument("--only", type=int, default=0, help="run only this batch")
    ap.add_argument("--force", action="store_true", help="redo existing batches")
    ap.add_argument("--key-file", default=os.path.join("config", "api_keys.md"))
    ap.add_argument("--fps", type=float, default=30.0,
                    help="only used to report sampling gaps in seconds")
    ap.add_argument("--gap-seconds", type=float, default=60.0,
                    help="unrecorded stretch this long forces a batch boundary")
    ap.add_argument("--no-split-on-gaps", action="store_true",
                    help="allow a batch to span a sampling gap (not recommended)")
    ap.add_argument("--dup-window", type=int, default=3,
                    help="how many recent summaries a new one must not duplicate")
    args = ap.parse_args()

    api_key = load_api_key(args.key_file)
    frames = list_frames(args.frames)
    nums = verify_sort(frames)

    gaps = find_gaps(frames, args.fps, args.gap_seconds)
    gap_indices = [] if args.no_split_on_gaps else [i for i, _ in gaps]
    batches = build_batches(frames, args.batch_size, args.stride, gap_indices)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    by_batch = load_results(args.out)

    print(f"Frames:  {len(frames)} in {args.frames}")
    print(f"Range:   {nums[0]} -> {nums[-1]} (numeric order verified)")
    print(f"Batches: {len(batches)} (size {args.batch_size}, stride {args.stride})")
    if gaps:
        print(f"Gaps:    {len(gaps)} unrecorded stretch(es) >= {args.gap_seconds:g}s"
              + ("; batches split at each" if gap_indices else "; NOT split (--no-split-on-gaps)"))
        for i, secs in gaps:
            print(f"           {os.path.basename(frames[i-1])} -> "
                  f"{os.path.basename(frames[i])}: {secs/60:.2f} min missing")
    else:
        print(f"Gaps:    none >= {args.gap_seconds:g}s (frame sampling is continuous)")
    print(f"Output:  {args.out}")
    print(f"Model:   {MODEL}\n")

    processed = 0
    for idx, batch in enumerate(batches, start=1):
        if args.only and idx != args.only:
            continue
        if args.limit and not args.only and processed >= args.limit:
            break

        start, end = os.path.basename(batch[0]), os.path.basename(batch[-1])
        label = f"[{idx}/{len(batches)}] {start} -> {end} ({len(batch)} frames)"

        existing = by_batch.get(idx)
        if existing and existing.get("status") == "ok" and not args.force:
            print(f"{label}  SKIP (already done)")
            continue

        # Chain from the most recent successful summary before this batch, and
        # collect a few more back as the duplicate-detection window.
        recent = []
        for j in range(idx - 1, 0, -1):
            prev = by_batch.get(j)
            if prev and prev.get("status") == "ok" and prev.get("summary"):
                recent.append(prev["summary"])
                if len(recent) >= args.dup_window:
                    break
        previous = recent[0] if recent else None

        if previous is None:
            prompt = FIRST_PROMPT.format(context=SURGICAL_CONTEXT, n=len(batch),
                                         start=start, end=end)
        else:
            prompt = SUBSEQUENT_PROMPT.format(context=SURGICAL_CONTEXT, n=len(batch),
                                              start=start, end=end, previous=previous)

        print(f"{label}  requesting...")
        summary, continuity, meta = call_api(
            api_key, prompt, batch, args.max_dim, args.timeout, args.max_retries,
            args.max_tokens, args.temperature, recent=recent)
        processed += 1

        entry = {
            "batch": idx,
            "start_frame": start,
            "end_frame": end,
            "frame_count": len(batch),
        }
        if summary is None:
            entry.update({"summary": None, "status": "incomplete",
                          "error": meta.get("error")})
            print(f"      INCOMPLETE: {meta.get('error')}")
        else:
            entry.update({
                "summary": summary,
                "continuity": continuity if idx > 1 else None,
                "status": "ok",
                "latency_ms": meta.get("latency_ms"),
                "cost_usd": meta.get("cost_usd"),
                "finish_reason": meta.get("finish_reason"),
                "attempts": meta.get("attempts"),
            })
            print(f"      OK [{continuity or 'first'}] {meta['latency_ms']}ms "
                  f"${meta.get('cost_usd')} attempts={meta.get('attempts')}")
            print(f"      {summary[:160]}{'...' if len(summary) > 160 else ''}")

        by_batch[idx] = entry
        try:
            save_results(args.out, by_batch, len(batches), args.frames,
                         args.batch_size, args.stride)
        except OSError as exc:
            # Never lose a whole run to one bad write; the next batch retries.
            print(f"      WARNING: save failed ({exc}); continuing")
        time.sleep(args.delay)

    ok = sum(1 for e in by_batch.values() if e.get("status") == "ok")
    bad = [e["batch"] for e in by_batch.values() if e.get("status") != "ok"]
    print(f"\nDone. {ok}/{len(batches)} batches summarised -> {args.out}")
    if bad:
        print(f"Incomplete batches: {sorted(bad)}  (re-run to retry)")


if __name__ == "__main__":
    main()
