#!/usr/bin/env python3
"""
Sequential batch summarization of laparoscopic cholecystectomy video frames.

Frames are sorted chronologically and split into non-overlapping batches of N
(default 15). Each batch is sent to Gemini 2.5 Flash (via OpenRouter) as a
single multi-image request. From batch 2 onward the prompt carries the previous
batch's summary as background context, while explicitly forcing fresh
observation of the current frames first (steps a-d) to avoid anchoring bias.

Each batch is written to its own file: summary_1.md, summary_2.md, ...
Re-running skips batches that already have a summary file, so an interrupted
run resumes where it left off.

Usage:
    python batch_summarize.py
    python batch_summarize.py --frames internal_frame --out summaries --delay 6
    python batch_summarize.py --only 12          # regenerate a single batch
    python batch_summarize.py --max-dim 1280     # downscale frames before upload
"""

import argparse
import base64
import io
import json
import os
import re
import sys
import time

import requests
from PIL import Image

API_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "google/gemini-2.5-flash"

SURGICAL_CONTEXT = """You are analysing frames from a real laparoscopic cholecystectomy \
(gallbladder removal). This is MANUAL laparoscopic surgery performed by a human surgeon \
holding the instruments — it is NOT robot-assisted surgery, so never describe robotic arms, \
robotic wrists, or a surgeon console.

Ground rules for every answer:
- Only name anatomical structures, organs, or instruments that you can CLEARLY identify in \
the frames. If something is ambiguous, describe it generically (e.g. "a grasping instrument", \
"a tubular structure") rather than guessing a specific name.
- Describe progression and change ACROSS the sequence of frames, not each frame one by one.
- Do not speculate about parts of the procedure that are not visible in these frames."""

FIRST_PROMPT = """{context}

The {n} images below are consecutive frames from this surgery, in chronological order \
(frames {start} through {end}). This is the very beginning of the analysis, so there is no \
previous context.

Answer the fields below IN ORDER, all from direct observation of these frames.

INSTRUMENTS — Which medical/surgical instruments are visible? Name only what you can clearly \
identify; write "none clearly visible" if that is the case.
ANATOMY — Which anatomical structures or organs are visible, and what action or manipulation \
is happening to or around them?
CAUSE_EFFECT — Combine the above into a short cause-and-effect account: what is being done, to \
what, and what the likely immediate consequence or purpose of that action is.
SUMMARY — Describe what surgical action occurs across this sequence of frames, focusing on \
what changes or progresses from the first frame to the last.

HARD CONSTRAINT — the SUMMARY field must be EXACTLY 4 or 5 complete sentences. Not 3, not 6. \
Count them before answering. Every sentence must be complete and end with a period.

Respond in exactly this format and nothing else:

INSTRUMENTS: <...>
ANATOMY: <...>
CAUSE_EFFECT: <...>
SUMMARY: <exactly 4-5 complete sentences>"""

SUBSEQUENT_PROMPT = """{context}

The {n} images below are consecutive frames from this surgery, in chronological order \
(frames {start} through {end}).

CRITICAL INSTRUCTION ON HOW TO ANSWER:
You will be given a summary of the PREVIOUS batch of frames at the very end of this prompt. \
That summary describes DIFFERENT frames than the ones you are looking at. Your answer must be \
driven by DIRECT OBSERVATION of the current frames. The previous summary is background only.

Answer the four fields below IN ORDER. Fields (a), (b) and (c) must be written from the \
current frames ALONE — while writing them, act as if you had never seen the previous summary. \
Only field (d) may refer to it.

INSTRUMENTS — (a) Which medical/surgical instruments are visible in the current frames? Name \
only what you can clearly identify; write "none clearly visible" if that is the case.
ANATOMY — (b) Which anatomical structures or organs are visible in the current frames, and \
what action or manipulation is happening to or around them in THIS batch specifically?
CAUSE_EFFECT — (c) Combine (a) and (b) into a short cause-and-effect account: what is being \
done, to what, and what the likely immediate consequence or purpose of that action is.
CONTINUITY — Compare your own observations above against the previous summary and choose ONE:
  CONTINUES   — the same action from the previous summary is still ongoing
  TRANSITIONS — the action is moving into a new step of the same phase
  NEW_PHASE   — this shows a clearly different phase of the surgery
SUMMARY — (d) One combined running summary, 4-5 sentences, reflecting the surgery so far \
updated with what you just observed.

HARD CONSTRAINTS ON THE SUMMARY FIELD — these override everything else:
1. Do NOT copy or lightly reword any sentence from the previous summary. Every sentence must \
be newly written.
2. The FIRST sentence must describe something you observed in the CURRENT frames. Never open \
by restating what the previous summary already said.
3. The SUMMARY must be EXACTLY 4 or 5 complete sentences — not 3, not 6. Count them before \
answering. At least three of them must be about the current frames; compress all prior context \
into at most one brief clause. Every sentence must be complete and end with a period.
4. If the current frames genuinely show the same action continuing, say so in new words and \
describe how it has PROGRESSED — do not re-describe it from scratch.
5. The CONTINUITY field is mandatory and must be exactly one of the three allowed values.

Respond in exactly this format and nothing else:

INSTRUMENTS: <...>
ANATOMY: <...>
CAUSE_EFFECT: <...>
CONTINUITY: <CONTINUES or TRANSITIONS or NEW_PHASE>
SUMMARY: <4-5 sentences>

=== BACKGROUND CONTEXT — previous batch summary, reference only ===
{previous}
=== END BACKGROUND CONTEXT ==="""


# ---------- frame handling ----------

def frame_sort_key(path):
    """Sort by the numeric frame index in the filename, falling back to name."""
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


def encode_image(path, max_dim=0, quality=88):
    """Return a base64 data URL for the frame, optionally downscaled."""
    if not max_dim:
        with open(path, "rb") as fh:
            raw = fh.read()
        mime = "image/png" if path.lower().endswith(".png") else "image/jpeg"
        return f"data:{mime};base64,{base64.b64encode(raw).decode()}"

    with Image.open(path) as im:
        im = im.convert("RGB")
        if max(im.size) > max_dim:
            scale = max_dim / max(im.size)
            im = im.resize(
                (round(im.width * scale), round(im.height * scale)),
                Image.LANCZOS,
            )
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality)
    return f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}"


# ---------- summary files ----------

def summary_path(out_dir, idx):
    return os.path.join(out_dir, f"summary_{idx}.md")


def write_summary(out_dir, idx, batch, summary, continuity, observations, meta,
                  is_first):
    """Write summary_N.md. Body after the '---' line is the summary text itself.

    Observations (a-c) are kept below the summary so they stay reviewable but are
    never fed forward — only the summary prose is chained to the next batch.
    """
    start, end = os.path.basename(batch[0]), os.path.basename(batch[-1])
    if is_first:
        continuity_label = "N/A (first batch)"
    else:
        continuity_label = continuity or "UNSPECIFIED (model omitted the field)"

    lines = [
        f"# Summary {idx}",
        "",
        f"- Batch: {idx}",
        f"- Start frame: {start}",
        f"- End frame: {end}",
        f"- Frame count: {len(batch)}",
        f"- Continuity: {continuity_label}",
        f"- Model: {MODEL}",
        f"- Latency: {meta.get('latency_ms')} ms",
        f"- Cost (USD): {meta.get('cost_usd')}",
        f"- Finish reason: {meta.get('finish_reason')}",
        f"- Attempts: {meta.get('attempts')}",
        "",
        "---",
        "",
        summary.strip(),
        "",
    ]
    if observations:
        lines += ["", "<!-- fresh-observation fields; not fed to the next batch -->", ""]
        for key in ("INSTRUMENTS", "ANATOMY", "CAUSE_EFFECT"):
            if observations.get(key):
                lines += [f"**{key}:** {observations[key]}", ""]

    with open(summary_path(out_dir, idx), "w") as fh:
        fh.write("\n".join(lines))


def read_summary_text(out_dir, idx):
    """Read back summary_N.md and return only the summary prose (after '---')."""
    path = summary_path(out_dir, idx)
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        content = fh.read()
    parts = re.split(r"^---\s*$", content, maxsplit=1, flags=re.MULTILINE)
    text = parts[1] if len(parts) > 1 else content
    # Keep only the summary prose — drop the observation fields below it.
    text = text.split("<!-- fresh-observation")[0].strip()
    return text or None


# ---------- API ----------

def load_api_key(explicit, key_file):
    if explicit:
        return explicit
    if os.environ.get("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"]
    if os.path.exists(key_file):
        with open(key_file) as fh:
            m = re.search(r"sk-or-v1-\S+", fh.read())
            if m:
                return m.group(0)
    sys.exit(
        "No API key found. Pass --api-key, set OPENROUTER_API_KEY, "
        f"or put an 'sk-or-v1-...' key in {key_file}"
    )


FIELDS = ("INSTRUMENTS", "ANATOMY", "CAUSE_EFFECT", "CONTINUITY", "SUMMARY")
VALID_CONTINUITY = {"CONTINUES", "TRANSITIONS", "NEW_PHASE"}


def parse_response(text):
    """Pull the observation fields, CONTINUITY and SUMMARY out of the output."""
    out = {}
    for name in FIELDS:
        # Capture up to the next known field label or end of text.
        others = "|".join(f for f in FIELDS if f != name)
        m = re.search(
            rf"^{name}:\s*(.*?)(?=^(?:{others}):|\Z)",
            text, flags=re.DOTALL | re.MULTILINE,
        )
        if m:
            out[name] = m.group(1).strip()

    continuity = out.get("CONTINUITY", "")
    m = re.search(r"\b(CONTINUES|TRANSITIONS|NEW_PHASE)\b", continuity)
    continuity = m.group(1) if m else None

    summary = out.get("SUMMARY") or text.strip()
    observations = {k: v for k, v in out.items()
                    if k in ("INSTRUMENTS", "ANATOMY", "CAUSE_EFFECT") and v}
    return summary, continuity, observations


MIN_SUMMARY_CHARS = 120
MIN_SUMMARY_SENTENCES = 4
MAX_SUMMARY_SENTENCES = 5


def split_sentences(text):
    """Split on sentence terminators, ignoring decimals and common abbreviations."""
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", text.strip())
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", protected) if s.strip()]
    return [p.replace("<DOT>", ".") for p in parts]


def validate_response(text, finish_reason, is_first):
    """Reject truncated or degraded output. Returns None if OK, else a reason.

    A truncated summary is worse than a failed request: it gets chained into the
    next batch's prompt and corrupts every summary after it.
    """
    if finish_reason and finish_reason not in ("stop", "end_turn"):
        return f"finish_reason={finish_reason} (truncated or filtered)"

    summary, continuity, observations = parse_response(text)

    if len(summary) < MIN_SUMMARY_CHARS:
        return f"summary too short ({len(summary)} chars)"
    if not summary.rstrip().endswith((".", "!", "?")):
        return f"summary ends mid-sentence: ...{summary.rstrip()[-60:]!r}"

    sentences = split_sentences(summary)
    if not (MIN_SUMMARY_SENTENCES <= len(sentences) <= MAX_SUMMARY_SENTENCES):
        return (f"{len(sentences)} sentence(s), required "
                f"{MIN_SUMMARY_SENTENCES}-{MAX_SUMMARY_SENTENCES}")

    missing = [f for f in ("INSTRUMENTS", "ANATOMY", "CAUSE_EFFECT")
               if f not in observations]
    if missing:
        return f"missing required field(s): {', '.join(missing)}"

    if not is_first and continuity is None:
        return "CONTINUITY field missing or invalid"

    for field, value in observations.items():
        if not value.rstrip().endswith((".", "!", "?", ")")) and len(value) > 200:
            return f"{field} ends mid-sentence"
    return None


def call_api(api_key, prompt, batch, max_dim, timeout, max_retries,
             is_first=False, max_tokens=900, temperature=0.0):
    content = [{"type": "text", "text": prompt}]
    for path in batch:
        content.append(
            {"type": "image_url", "image_url": {"url": encode_image(path, max_dim)}}
        )

    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": content}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "usage": {"include": True},
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    backoff = 10
    last_err = None
    for attempt in range(1, max_retries + 1):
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
                        problem = validate_response(text, finish, is_first)
                        if problem:
                            # Do NOT save this — a truncated summary would be
                            # chained forward and poison every later batch.
                            last_err = f"rejected: {problem}"
                        else:
                            meta = {
                                "latency_ms": round((time.time() - started) * 1000),
                                "cost_usd": (data.get("usage") or {}).get("cost"),
                                "finish_reason": finish,
                                "attempts": attempt,
                            }
                            return text, meta
            elif resp.status_code in (408, 429, 500, 502, 503, 504):
                last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
            else:
                # Non-retryable (401 bad key, 400 bad request, 402 out of credits).
                return None, {"error": f"HTTP {resp.status_code}: {resp.text[:300]}"}

        if attempt < max_retries:
            # Content rejections are not rate limits — retry quickly.
            wait = 3 if str(last_err).startswith("rejected:") else backoff
            print(f"      retry {attempt}/{max_retries - 1} in {wait}s ({last_err})")
            time.sleep(wait)
            if not str(last_err).startswith("rejected:"):
                backoff = min(backoff * 2, 120)

    return None, {"error": last_err}


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", default="internal_frame", help="folder of frames")
    ap.add_argument("--out", default="summaries", help="output folder for summary_N.md")
    ap.add_argument("--batch-size", type=int, default=15)
    ap.add_argument("--stride", type=int, default=15)
    ap.add_argument("--delay", type=float, default=6.0,
                    help="seconds to sleep between successful requests")
    ap.add_argument("--max-dim", type=int, default=0,
                    help="downscale frames so the long edge is at most this many px "
                         "(0 = send originals)")
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--max-retries", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=900,
                    help="output token cap per request")
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="0 = deterministic/greedy decoding")
    ap.add_argument("--json", default="summaries2_final.json",
                    help="consolidated results JSON")
    ap.add_argument("--max-cost", type=float, default=1.0,
                    help="stop once this much USD has been spent (0 = no cap)")
    ap.add_argument("--limit", type=int, default=0, help="stop after N batches (0 = all)")
    ap.add_argument("--only", type=int, default=0, help="run only this batch number")
    ap.add_argument("--force", action="store_true", help="regenerate existing summaries")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--key-file", default="api_keys.md")
    args = ap.parse_args()

    api_key = load_api_key(args.api_key, args.key_file)
    frames = list_frames(args.frames)
    os.makedirs(args.out, exist_ok=True)

    batches = [
        frames[i:i + args.batch_size]
        for i in range(0, len(frames), args.stride)
    ]
    batches = [b for b in batches if b]

    print(f"Frames:  {len(frames)} in {args.frames}")
    print(f"Batches: {len(batches)} (size {args.batch_size}, stride {args.stride})")
    print(f"Output:  {args.out}/summary_N.md")
    print(f"Model:   {MODEL}\n")

    failures = []
    spent = 0.0
    for idx, batch in enumerate(batches, start=1):
        if args.only and idx != args.only:
            continue
        if args.limit and not args.only and idx > args.limit:
            break

        start, end = os.path.basename(batch[0]), os.path.basename(batch[-1])
        label = f"[{idx}/{len(batches)}] {start} -> {end} ({len(batch)} frames)"

        if os.path.exists(summary_path(args.out, idx)) and not args.force:
            print(f"{label}  SKIP (already exists)")
            continue

        # Requirement 6: read the previous summary back off disk each time.
        previous = read_summary_text(args.out, idx - 1) if idx > 1 else None
        if idx > 1 and previous is None:
            print(f"{label}  SKIP — summary_{idx - 1}.md missing; run batch "
                  f"{idx - 1} first (chain must stay in order)")
            failures.append((idx, "missing previous summary"))
            continue

        if previous is None:
            prompt = FIRST_PROMPT.format(
                context=SURGICAL_CONTEXT, n=len(batch), start=start, end=end
            )
        else:
            prompt = SUBSEQUENT_PROMPT.format(
                context=SURGICAL_CONTEXT, n=len(batch), start=start, end=end,
                previous=previous,
            )

        if args.max_cost and spent >= args.max_cost:
            print(f"{label}  STOP — cost cap ${args.max_cost} reached (spent ${spent:.4f})")
            break

        print(f"{label}  requesting...")
        text, meta = call_api(
            api_key, prompt, batch, args.max_dim, args.timeout, args.max_retries,
            is_first=(previous is None), max_tokens=args.max_tokens,
            temperature=args.temperature,
        )

        if text is None:
            print(f"      FAILED: {meta.get('error')}")
            failures.append((idx, meta.get("error")))
            # Stop rather than break the chain — later batches need this summary.
            print("      Stopping. Fix the error and re-run; completed summaries are kept.")
            break

        summary, continuity, observations = parse_response(text)
        spent += meta.get("cost_usd") or 0.0

        write_summary(args.out, idx, batch, summary, continuity, observations, meta,
                      is_first=(previous is None))
        print(f"      OK [{continuity or 'first'}] {meta['latency_ms']}ms "
              f"${meta.get('cost_usd')} finish={meta.get('finish_reason')} "
              f"attempts={meta.get('attempts')}")
        print(f"      {summary[:150]}{'...' if len(summary) > 150 else ''}")

        time.sleep(args.delay)

    build_index(args.out, batches, args.json)

    done = [b for b in range(1, len(batches) + 1)
            if os.path.exists(summary_path(args.out, b))]
    print(f"\nDone. {len(done)}/{len(batches)} summaries present in {args.out}/")
    print(f"Cost this run: ${spent:.4f}")

    # Integrity sweep — catch anything incomplete that reached disk.
    suspect = []
    for b in done:
        text = read_summary_text(args.out, b) or ""
        if len(text) < MIN_SUMMARY_CHARS:
            suspect.append((b, f"too short ({len(text)} chars)"))
        elif not text.rstrip().endswith((".", "!", "?")):
            suspect.append((b, f"ends mid-sentence: ...{text.rstrip()[-50:]!r}"))
    if suspect:
        print(f"\nINTEGRITY WARNING — {len(suspect)} summary file(s) look incomplete:")
        for b, why in suspect:
            print(f"  summary_{b}.md: {why}")
        print("  Regenerate with: --only <N> --force")
    else:
        print("Integrity check: all summaries end in complete sentences.")

    if failures:
        print("Failures:")
        for idx, err in failures:
            print(f"  batch {idx}: {err}")
        sys.exit(1)


def to_num(value, cast):
    """Pull the leading number out of a header value like '5531 ms'."""
    if value is None:
        return None
    m = re.search(r"-?\d+(?:\.\d+)?", str(value))
    return cast(float(m.group(0))) if m else None


def build_index(out_dir, batches, json_path):
    """Write the consolidated results JSON for every completed batch."""
    entries = []
    total_cost = 0.0
    for idx, batch in enumerate(batches, start=1):
        path = summary_path(out_dir, idx)
        if not os.path.exists(path):
            continue
        with open(path) as fh:
            content = fh.read()

        def field(name):
            m = re.search(rf"^- {re.escape(name)}: (.+)$", content, flags=re.MULTILINE)
            return m.group(1).strip() if m else None

        def obs(name):
            m = re.search(rf"^\*\*{re.escape(name)}:\*\* (.+?)$", content,
                          flags=re.MULTILINE)
            return m.group(1).strip() if m else None

        summary = read_summary_text(out_dir, idx)
        cost = field("Cost (USD)")
        try:
            total_cost += float(cost)
        except (TypeError, ValueError):
            pass

        entries.append({
            "batch": idx,
            "file": os.path.basename(path),
            "start_frame": os.path.basename(batch[0]),
            "end_frame": os.path.basename(batch[-1]),
            "frame_count": len(batch),
            "frames": [os.path.basename(f) for f in batch],
            "continuity": field("Continuity"),
            "instruments": obs("INSTRUMENTS"),
            "anatomy": obs("ANATOMY"),
            "cause_effect": obs("CAUSE_EFFECT"),
            "summary": summary,
            "sentence_count": len(split_sentences(summary)) if summary else 0,
            "latency_ms": to_num(field("Latency"), int),
            "cost_usd": to_num(cost, float),
            "finish_reason": field("Finish reason"),
            "attempts": to_num(field("Attempts"), int),
        })

    payload = {
        "model": MODEL,
        "total_batches": len(batches),
        "completed": len(entries),
        "total_cost_usd": round(total_cost, 6),
        "sentence_range_required": [MIN_SUMMARY_SENTENCES, MAX_SUMMARY_SENTENCES],
        "summaries": entries,
    }
    for target in (os.path.join(out_dir, "index.json"), json_path):
        with open(target, "w") as fh:
            json.dump(payload, fh, indent=2)
    return json_path


if __name__ == "__main__":
    main()
