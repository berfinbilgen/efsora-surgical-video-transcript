#!/usr/bin/env python3
"""
Synthesize summary_batch5.json into a timestamped operative transcript using
Qwen2.5-7B-Instruct via OpenRouter.

Timestamps are computed HERE, in Python, from the frame numbers embedded in the
frame filenames at 30 fps (confirmed with the operator). The model never sees a
frame number and is never asked to produce a timestamp -- it only writes prose
for a period whose time range this script already fixed.

Anti-leakage design (a real failure mode of an earlier run with a different
model): ALL instructions live in the system message; the user message carries
only observation data. Output is validated against leak / lazy-filler / banned
word patterns and rejected + retried on any hit.

Usage:
    python build_transcript5.py --limit 3      # small subset test
    python build_transcript5.py                # full run
"""

import argparse
import difflib
import json
import os
import re
import sys
import time

import requests

FPS = 30.0
API_URL = "https://openrouter.ai/api/v1/chat/completions"
# The ":free" variant of this model was retired by OpenRouter (HTTP 404 pointing
# here); this is the same Qwen2.5-7B-Instruct on the paid slug.
MODEL_NAME = "qwen/qwen-2.5-7b-instruct"

SYSTEM_PROMPT = """You are a consultant surgeon dictating the operative note for a \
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
- Write 3 to 5 complete sentences of professional operative-note prose, in the past tense. \
Fewer than three full sentences is unacceptable. Build them in this order, one idea per \
sentence, and you will naturally reach three:
    1. The instruments in use and the manoeuvre they performed.
    2. The anatomy involved and how the exposure or dissection CHANGED between the start of \
this stretch of the operation and its end.
    3. The immediate surgical purpose or effect of what was done.
- The observations are several consecutive time periods listed oldest first. Your narrative \
must reflect the whole span, not just the first line. Write it as continuous operative prose: \
never number the periods, never write "the first period" or "the second period", and never \
mention that the observations were divided at all.
- Do not pad to reach a length. If the observations are thin, write three substantial \
sentences and stop.
- Describe what is actually happening, new, or noteworthy in THIS period. If it genuinely \
continues the previous activity, say so in one short clause and then describe how it has \
progressed -- never pad with vague filler.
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

USER_TEMPLATE = """OBSERVATIONS FOR THIS PERIOD ({count} consecutive time periods, \
earliest first — account for all {count} in your narrative)
{observations}
{previous_block}"""

PREVIOUS_TEMPLATE = """
IMMEDIATELY PRIOR ACTIVITY (context only, already documented -- do not repeat it, and do
NOT borrow any instrument or anatomical structure from it that the observations above
do not themselves mention)
{previous}
"""

# Phrases that mean the prompt leaked into the output, or the model is talking
# about the task instead of the operation.
LEAK_PATTERNS = [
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
    # NB: "field" is deliberately NOT here — "the surgical field" is ordinary
    # operative vocabulary and appears in the source summaries themselves.
]

LAZY_PATTERNS = [
    r"\bcontinues the same action\b",
    r"\btransitions to a new step\b",
    r"\bshows a (?:clearly )?different phase\b",
    r"\bas (?:described|mentioned) (?:before|previously|above)\b",
    r"\btime (?:passes|progresses)\b",
]

BANNED_WORDS = [
    r"\bbatch\b", r"\bsegment\b", r"\bsummary\b",
    # "time frame" is ordinary prose; only pipeline-style references are banned.
    r"\b(?:the|these|those|each|this|that|per)\s+frames?\b",
    r"\bframes?\s+\d",
    # The internal grouping must never surface as narrative content.
    r"\b(?:first|second|third|fourth|fifth|sixth|next|last|final|earlier|later)\s+period\b",
    r"\bperiods?\s+\d", r"\bin (?:the )?period\b", r"\beach period\b",
    r"\bobservation\s+\d",
]

FIELDS = ("INSTRUMENTS", "ANATOMY", "CAUSE_EFFECT", "NARRATIVE")

# Hedging in the source must survive into the narrative: the frames only ever
# supported a tentative reading, and asserting it flatly overstates the evidence.
HEDGE_TERMS = [
    "possibly", "likely", "probably", "appears", "appeared", "appear",
    "may ", "might", "suggest", "suggesting", "suggests", "consistent with",
    "presumably", "apparently", "seems", "seemed", "which could",
]

# Clinical terms grouped by synonym. A narrative may only name a group if that
# group appears in its OWN source observations -- otherwise the detail has bled
# in from the chained previous-period context, which is invention.
TERM_GROUPS = [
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
    ("duodenum",),
    ("stomach",),
    ("fundus",),
    ("infundibulum",),
]


# ---------- timestamps (computed here, never by the model) ----------

def frame_number(filename):
    m = re.search(r"(\d+)", os.path.basename(filename or ""))
    return int(m.group(1)) if m else None


def mmss(seconds):
    """MM:SS, with minutes allowed to exceed 59 so the format stays uniform."""
    seconds = max(0, int(round(seconds)))
    m, s = divmod(seconds, 60)
    return f"{m:02d}:{s:02d}"


def timestamps(batch):
    a, b = frame_number(batch["start_frame"]), frame_number(batch["end_frame"])
    if a is None or b is None:
        return None
    return {"start_seconds": round(a / FPS, 2), "end_seconds": round(b / FPS, 2),
            "start_frame_number": a, "end_frame_number": b,
            "timestamp": f"{mmss(a / FPS)}-{mmss(b / FPS)}"}


# ---------- sampling gaps ----------

def find_gaps(frames_dir, min_gap_seconds):
    """Locate stretches of the video where no frames were extracted at all.

    A batch whose 15 frames straddle such a gap is not one continuous action:
    its summary silently blends two moments far apart in the operation, so the
    time range it appears to cover is not real coverage.
    """
    if not os.path.isdir(frames_dir):
        print(f"WARNING: frames dir {frames_dir} not found — cannot detect "
              "sampling gaps", file=sys.stderr)
        return []
    nums = sorted(frame_number(f) for f in os.listdir(frames_dir)
                  if f.lower().endswith((".jpg", ".jpeg", ".png")))
    gaps = []
    for prev, cur in zip(nums, nums[1:]):
        seconds = (cur - prev) / FPS
        if seconds >= min_gap_seconds:
            gaps.append({"before_frame": prev, "after_frame": cur,
                         "gap_seconds": round(seconds, 2),
                         "gap_minutes": round(seconds / 60, 2),
                         "timestamp": f"{mmss(prev / FPS)}-{mmss(cur / FPS)}"})
    return gaps


def straddled_gap(batch, gaps):
    """Return the gap this batch spans across, if any."""
    a, b = frame_number(batch.get("start_frame")), frame_number(batch.get("end_frame"))
    if a is None or b is None:
        return None
    for g in gaps:
        if a <= g["before_frame"] and b >= g["after_frame"]:
            return g
    return None


# ---------- source QC ----------

def batch_is_usable(b):
    """Return None if usable, else the reason it is missing/incomplete."""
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
    if frame_number(b.get("start_frame")) is None or \
            frame_number(b.get("end_frame")) is None:
        return "frame numbers unreadable"
    return None


# ---------- grouping ----------

def normalize_words(text):
    return re.sub(r"[^a-z0-9 ]", " ", (text or "").lower()).split()


def repetitiveness(batches):
    """Mean pairwise similarity of the source summaries in a segment.

    Used to justify -- or challenge -- a long merged time range: a wide span
    built from near-identical, vague source text is exactly the upstream-merge
    flaw worth flagging rather than silently smoothing over.
    """
    texts = [" ".join(normalize_words(b.get("summary"))) for b in batches
             if (b.get("summary") or "").strip()]
    if len(texts) < 2:
        return 0.0
    ratios = [difflib.SequenceMatcher(None, texts[i], texts[j]).ratio()
              for i in range(len(texts)) for j in range(i + 1, len(texts))]
    return round(sum(ratios) / len(ratios), 3)


def mean_summary_words(batches):
    lengths = [len(normalize_words(b.get("summary"))) for b in batches
               if (b.get("summary") or "").strip()]
    return round(sum(lengths) / len(lengths), 1) if lengths else 0.0


def group_batches(batches, max_batches, max_minutes, gaps=()):
    """Group consecutive batches into segments.

    Consecutive CONTINUES batches are grouped, but capped by count and duration.
    An uncapped merge of a long CONTINUES run produces a single implausibly long
    segment; the cap prevents it and the overflow is recorded on the segment.

    A batch straddling a sampling gap is isolated into its own segment so that no
    narrative segment ever spans a stretch of the video with no frames.
    """
    segments = []
    for b in batches:
        tag = (b.get("continuity") or "").strip().upper()
        continues = "CONTINUES" in tag and "TRANSITION" not in tag \
            and "NEW_PHASE" not in tag
        isolate = bool(b.get("_straddles_gap"))

        if segments and continues and not isolate and not segments[-1].get("isolated"):
            seg = segments[-1]
            span = (frame_number(b["end_frame"]) -
                    seg["start_frame_number"]) / FPS / 60.0
            if len(seg["batches"]) < max_batches and span <= max_minutes:
                seg["batches"].append(b)
                seg["capped"] = False
                continue
            segments[-1]["capped"] = True
        segments.append({"batches": [b], "capped": False, "isolated": isolate,
                         "start_frame_number": frame_number(b["start_frame"])})

    out = []
    for i, seg in enumerate(segments, start=1):
        first, last = seg["batches"][0], seg["batches"][-1]
        a, b = frame_number(first["start_frame"]), frame_number(last["end_frame"])
        duration = (b - a) / FPS
        gap = seg["batches"][0].get("_straddles_gap") if seg.get("isolated") else None
        if gap:
            # Its frames sit on both sides of an unrecorded stretch, so a single
            # continuous range would overstate what was actually observed.
            label = (f"{mmss(a / FPS)}-{mmss(gap['before_frame'] / FPS)} + "
                     f"{mmss(gap['after_frame'] / FPS)}-{mmss(b / FPS)}")
        else:
            label = f"{mmss(a / FPS)}-{mmss(b / FPS)}"
        out.append({
            "segment": i,
            "timestamp": label,
            "start_seconds": round(a / FPS, 2),
            "end_seconds": round(b / FPS, 2),
            "duration_seconds": round(duration, 2),
            "duration_minutes": round(duration / 60, 2),
            "start_frame": first["start_frame"],
            "end_frame": last["end_frame"],
            "start_frame_number": a,
            "end_frame_number": b,
            "source_batches": [x["batch"] for x in seg["batches"]],
            "continuity_tags": [x.get("continuity") for x in seg["batches"]],
            "merge_was_capped": seg["capped"],
            "straddles_sampling_gap": gap,
            "source_repetitiveness": repetitiveness(seg["batches"]),
            "source_mean_words": mean_summary_words(seg["batches"]),
            "_raw": seg["batches"],
        })
    return out


def insert_gap_segments(segments, gaps):
    """Add an explicit [DATA MISSING] period for each unsampled stretch.

    Without this the transcript would jump silently from one timestamp to
    another, implying continuous coverage of time that was never recorded.
    """
    out = []
    remaining = list(gaps)
    for seg in segments:
        while remaining and remaining[0]["after_frame"] <= seg["start_frame_number"]:
            out.append(_gap_segment(remaining.pop(0)))
        out.append(seg)
    for g in remaining:
        out.append(_gap_segment(g))
    for i, seg in enumerate(out, start=1):
        seg["segment"] = i
    return out


def _gap_segment(gap):
    a, b = gap["before_frame"], gap["after_frame"]
    return {
        "segment": None,
        "is_gap": True,
        "timestamp": gap["timestamp"],
        "start_seconds": round(a / FPS, 2),
        "end_seconds": round(b / FPS, 2),
        "duration_seconds": gap["gap_seconds"],
        "duration_minutes": gap["gap_minutes"],
        "start_frame": None,
        "end_frame": None,
        "start_frame_number": a,
        "end_frame_number": b,
        "source_batches": [],
        "continuity_tags": [],
        "merge_was_capped": False,
        "straddles_sampling_gap": None,
        "source_repetitiveness": 0.0,
        "source_mean_words": 0.0,
        "_raw": [],
    }


def observation_block(segment):
    """Render a segment's source observations, marking unusable batches.

    Periods are labelled by ordinal, never by timestamp: showing the model a
    clock time invites it to copy one into the prose, and every timestamp in the
    transcript must come from the Python arithmetic instead.
    """
    lines, missing = [], []
    for n, b in enumerate(segment["_raw"], start=1):
        problem = batch_is_usable(b)
        ts = timestamps(b)
        head = f"[period {n}]"
        if problem:
            missing.append({"batch": b.get("batch"),
                            "timestamp": ts["timestamp"] if ts else None,
                            "reason": problem})
            lines.append(f"{head} DATA MISSING - {problem}")
            continue
        for label, key in (("Instruments", "instruments"),
                           ("Structures", "anatomy"),
                           ("Action", "cause_effect")):
            value = (b.get(key) or "").strip()
            if value:
                lines.append(f"{head} {label}: {value}")
        lines.append(f"{head} Observed: {b['summary'].strip()}")
        lines.append("")
    return "\n".join(lines).strip(), missing


# ---------- validation ----------

def split_sentences(text):
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", text.strip())
    return [p.replace("<DOT>", ".") for p in
            re.split(r"(?<=[.!?])\s+", protected) if p.strip()]


def parse_fields(text):
    """Extract the four fields; labels may appear anywhere, not just line starts."""
    out = {}
    for name in FIELDS:
        others = "|".join(f for f in FIELDS if f != name)
        m = re.search(rf"\b{name}\s*:\s*\**\s*(.*?)(?=\b(?:{others})\s*:|\Z)",
                      text, flags=re.DOTALL)
        if m:
            value = m.group(1).strip().strip("-").strip("*").strip()
            if value:
                out[name] = value
    return out


def ngram_overlap(generated, source, n=8):
    g, s = normalize_words(generated), normalize_words(source)
    if len(g) < n:
        return 0.0
    src = {tuple(s[i:i + n]) for i in range(len(s) - n + 1)}
    gen = [tuple(g[i:i + n]) for i in range(len(g) - n + 1)]
    return sum(1 for x in gen if x in src) / len(gen) if gen else 0.0


def validate(fields, source_text, previous_narrative, min_words, max_overlap):
    narrative = fields.get("NARRATIVE", "")
    if not narrative:
        return "NARRATIVE field missing"

    for pattern in LEAK_PATTERNS:
        m = re.search(pattern, narrative, flags=re.IGNORECASE)
        if m:
            return f"PROMPT LEAK: {m.group(0)!r}"
    for pattern in LAZY_PATTERNS:
        m = re.search(pattern, narrative, flags=re.IGNORECASE)
        if m:
            return f"lazy filler: {m.group(0)!r}"
    for pattern in BANNED_WORDS:
        m = re.search(pattern, narrative, flags=re.IGNORECASE)
        if m:
            return f"banned pipeline word: {m.group(0)!r}"

    if re.search(r"\b\d{1,2}:\d{2}\b", narrative):
        return "narrative contains a timestamp (timestamps are computed in Python only)"

    words = len(narrative.split())
    if words < min_words:
        return f"too short ({words} words, need >= {min_words})"
    sentences = split_sentences(narrative)
    if not (3 <= len(sentences) <= 10):
        return f"{len(sentences)} sentences (need 3-10)"
    if not narrative.rstrip().endswith((".", "!", "?")):
        return "narrative ends mid-sentence"

    missing = [f for f in ("INSTRUMENTS", "ANATOMY", "CAUSE_EFFECT")
               if not fields.get(f)]
    if missing:
        return f"missing field(s): {', '.join(missing)}"

    overlap = ngram_overlap(narrative, source_text)
    if overlap > max_overlap:
        return f"verbatim overlap {overlap:.2f} > {max_overlap}"

    low_n, low_s = narrative.lower(), source_text.lower()

    # Hedged observations must stay hedged. Naming the exact hedged sentence
    # makes the retry actionable — a generic complaint just gets ignored.
    if any(h in low_s for h in HEDGE_TERMS) and \
            not any(h in low_n for h in HEDGE_TERMS):
        hedged = [s for s in split_sentences(source_text)
                  if any(h in s.lower() for h in HEDGE_TERMS)]
        quoted = " / ".join(h.strip()[:120] for h in hedged[:2])
        return ("source hedges its observations but the narrative states them "
                "flatly. These observations are TENTATIVE and your narrative must "
                f"keep that hedging (use 'appeared to', 'likely' or 'possibly'): {quoted}")

    # Nothing may be named that this period's own observations do not mention.
    for group in TERM_GROUPS:
        if any(t in low_n for t in group) and not any(t in low_s for t in group):
            return (f"narrative names {group[0]!r}, absent from this period's own "
                    "observations (leaked from prior context)")

    # Near-verbatim repetition of the previous period is the lazy-filler failure
    # in a form the phrase patterns above cannot catch.
    if previous_narrative:
        ratio = difflib.SequenceMatcher(
            None, " ".join(normalize_words(narrative)),
            " ".join(normalize_words(previous_narrative))).ratio()
        if ratio >= 0.80:
            return f"near-duplicate of previous period (similarity {ratio:.2f})"
    return None


# ---------- API ----------

def load_api_key(key_file):
    """Pick the OpenRouter key out of a file that may hold several services."""
    if os.environ.get("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"]
    if os.path.exists(key_file):
        with open(key_file) as fh:
            text = fh.read()
        # OpenRouter keys are the sk-or-v1-... form; other services' keys differ.
        m = re.search(r"sk-or-v1-\S+", text)
        if m:
            return m.group(0)
        sys.exit(f"{key_file} exists but holds no OpenRouter (sk-or-v1-...) key")
    sys.exit(f"No key file at {key_file} and OPENROUTER_API_KEY unset")


# Every billed request, including rejected attempts — the true cost of a segment
# is all its attempts, not just the one that was accepted.
COST_LOG = []


CORRECTION_TEMPLATE = """

YOUR PREVIOUS ATTEMPT WAS REJECTED: {reason}
Fix exactly that problem in this attempt while still obeying every rule."""


def call_model(api_key, observations, previous, temperature, args, count=1,
               correction=None):
    previous_block = PREVIOUS_TEMPLATE.format(previous=previous) if previous else ""
    user = USER_TEMPLATE.format(observations=observations, count=count,
                                previous_block=previous_block)
    # Blind retries repeat the same mistake; naming the fault fixes it in one.
    if correction:
        user += CORRECTION_TEMPLATE.format(reason=correction)
    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                     {"role": "user", "content": user}],
        "temperature": temperature,
        "top_p": 0.9,
        "max_tokens": args.max_tokens,
        "usage": {"include": True},
    }
    headers = {"Authorization": f"Bearer {api_key}",
               "Content-Type": "application/json"}

    backoff = 15
    last_err = None
    for attempt in range(1, args.http_retries + 1):
        started = time.time()
        try:
            resp = requests.post(API_URL, headers=headers, json=payload,
                                 timeout=args.timeout)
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
                        COST_LOG.append({
                            "cost_usd": usage.get("cost"),
                            "prompt_tokens": usage.get("prompt_tokens"),
                            "completion_tokens": usage.get("completion_tokens"),
                            "latency_ms": round((time.time() - started) * 1000),
                        })
                        return text, None
            elif resp.status_code in (408, 429, 500, 502, 503, 504):
                # The :free tier rate-limits aggressively; wait it out.
                last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
            else:
                return None, f"HTTP {resp.status_code}: {resp.text[:300]}"

        if attempt < args.http_retries:
            print(f"      http retry {attempt}/{args.http_retries - 1} "
                  f"in {backoff}s ({last_err})", flush=True)
            time.sleep(backoff)
            backoff = min(backoff * 2, 120)
    return None, last_err


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=os.path.join("batch_summaries",
                                                   "summary_batch5.json"))
    ap.add_argument("--segments-out",
                    default=os.path.join("outputs", "timestamped_segments5.json"),
                    help="intermediate timestamped/merged data, no narratives")
    ap.add_argument("--out", default=os.path.join("outputs",
                                                  "surgical_transcript5.json"))
    ap.add_argument("--md-out", default=os.path.join("outputs",
                                                     "surgical_transcript5.md"))
    ap.add_argument("--frames", default="internal_frame5",
                    help="frame folder, read only to detect sampling gaps")
    ap.add_argument("--gap-seconds", type=float, default=60.0,
                    help="a stretch with no frames this long is a sampling gap")
    ap.add_argument("--limit", type=int, default=0, help="only first N segments")
    ap.add_argument("--max-batches", type=int, default=4)
    ap.add_argument("--max-minutes", type=float, default=5.0)
    ap.add_argument("--long-flag-minutes", type=float, default=8.0)
    ap.add_argument("--repetitive-threshold", type=float, default=0.60)
    # The source summaries are only 2-3 sentences each, so demanding a long
    # narrative would force the model to pad or invent — the opposite of the goal.
    # The real substance gate is the 3-sentence minimum; this is just a floor
    # against three trivially short sentences.
    ap.add_argument("--min-words", type=int, default=32)
    # Narratives are only ~40 words and the sources are terse, so a handful of
    # shared 8-grams is unavoidable clinical vocabulary rather than copying.
    # Too strict a bound here fights the hedge-preservation rule directly.
    ap.add_argument("--max-overlap", type=float, default=0.30)
    ap.add_argument("--max-tokens", type=int, default=700)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--attempts", type=int, default=5)
    ap.add_argument("--http-retries", type=int, default=5)
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--delay", type=float, default=4.0)
    ap.add_argument("--key-file", default=os.path.join("config", "api_keys.md"))
    ap.add_argument("--debug-raw", default=None)
    args = ap.parse_args()

    api_key = load_api_key(args.key_file)
    with open(args.json, encoding="utf-8") as fh:
        data = json.load(fh)
    batches = data.get("summaries", [])
    if not batches:
        sys.exit(f"No batches in {args.json}")

    gaps = find_gaps(args.frames, args.gap_seconds)
    for b in batches:
        gap = straddled_gap(b, gaps)
        if gap:
            b["_straddles_gap"] = gap

    unusable = [(b["batch"], batch_is_usable(b)) for b in batches
                if batch_is_usable(b)]
    print(f"Loaded {len(batches)} batches from {args.json}")
    if gaps:
        print(f"Sampling gaps (>= {args.gap_seconds:g}s with no frames): {len(gaps)}")
        for g in gaps:
            print(f"  {g['timestamp']}  {g['gap_minutes']:.1f} min unrecorded")
    print(f"Source QC: {len(unusable)} unusable "
          f"({', '.join(str(b) for b, _ in unusable) if unusable else 'none'})")

    segments = group_batches(batches, args.max_batches, args.max_minutes, gaps)
    segments = insert_gap_segments(segments, gaps)
    print(f"Grouped into {len(segments)} segments "
          f"(cap {args.max_batches} batches / {args.max_minutes} min, "
          f"{sum(1 for s in segments if s.get('is_gap'))} explicit gap period(s))")
    print(f"Timestamps: frame_number / {FPS:g} fps, computed in Python\n")

    # Write the intermediate timestamped/merged data before any model call, so it
    # is inspectable independently of the narrative.
    os.makedirs(os.path.dirname(args.segments_out) or ".", exist_ok=True)
    with open(args.segments_out, "w", encoding="utf-8") as fh:
        json.dump({
            "source": args.json,
            "fps": FPS,
            "timestamp_method": f"frame_number / {FPS:g} fps, parsed from frame "
                                "filenames; frames are sparsely sampled so segments "
                                "are not evenly spaced in time",
            "grouping": {"max_batches_per_segment": args.max_batches,
                         "max_minutes_per_segment": args.max_minutes},
            "total_source_batches": len(batches),
            "total_segments": len(segments),
            "unusable_source_batches": [{"batch": b, "reason": r}
                                        for b, r in unusable],
            "segments": [{k: v for k, v in s.items() if not k.startswith("_")}
                         for s in segments],
        }, fh, indent=2, ensure_ascii=False)
    print(f"Wrote intermediate timestamped data -> {args.segments_out}\n")

    if args.limit:
        segments = segments[:args.limit]
        print(f"SUBSET TEST: first {len(segments)} segment(s)\n")

    results, previous = [], None
    for seg in segments:
        entry = {k: v for k, v in seg.items() if not k.startswith("_")}

        # An unrecorded stretch of video: state the hole, never narrate it.
        if seg.get("is_gap"):
            entry.update({
                "narrative": f"[DATA MISSING] No frames were extracted between "
                             f"{seg['timestamp']} ({seg['duration_minutes']:.1f} "
                             "minutes). Nothing is known about this part of the "
                             "operation and no narrative has been generated for it.",
                "status": "data_missing",
                "data_missing": [{"batch": None, "timestamp": seg["timestamp"],
                                  "reason": "no frames sampled in this window"}],
                "implausibly_long": False,
            })
            results.append(entry)
            print(f"  seg {seg['segment']:>2} {seg['timestamp']}  GAP "
                  f"({seg['duration_minutes']:.1f} min unrecorded)", flush=True)
            continue

        observations, missing = observation_block(seg)
        # Flag a wide time range only when its sources cannot support it: long
        # AND repetitive/vague is the upstream-merge flaw worth surfacing.
        long_flag = seg["duration_minutes"] > args.long_flag_minutes
        thin_flag = (seg["duration_minutes"] > args.long_flag_minutes / 2
                     and seg["source_repetitiveness"] >= args.repetitive_threshold)

        # Every source period here is unusable — there is nothing to synthesize
        # from, so record the hole rather than asking the model to fill it.
        if len(missing) == len(seg["_raw"]):
            entry.update({
                "narrative": "[DATA MISSING] "
                             + "; ".join(f"period {m['timestamp'] or m['batch']}: "
                                         f"{m['reason']}" for m in missing)
                             + ". No narrative has been generated for this period.",
                "status": "data_missing",
                "data_missing": missing,
                "implausibly_long": False,
            })
            results.append(entry)
            print(f"  seg {seg['segment']:>2} {seg['timestamp']}  DATA MISSING "
                  f"(all {len(missing)} source period(s) unusable)", flush=True)
            continue

        accepted, note, overlap = None, "", 1.0
        best_effort = None
        correction = None
        cost_mark = len(COST_LOG)
        for attempt in range(1, args.attempts + 1):
            raw, http_err = call_model(
                api_key, observations, previous,
                args.temperature + 0.1 * (attempt - 1), args,
                count=len(seg["_raw"]) - len(missing), correction=correction)
            if raw is None:
                note = f"API error: {http_err}"
                print(f"  seg {seg['segment']} attempt {attempt} — {note}", flush=True)
                continue
            fields = parse_fields(raw)
            note = validate(fields, observations, previous,
                            args.min_words, args.max_overlap)
            if note is None:
                accepted = fields
                overlap = ngram_overlap(fields["NARRATIVE"], observations)
                break
            print(f"  seg {seg['segment']} attempt {attempt} rejected — {note}",
                  flush=True)
            # Carry the previous distinct fault forward too: the model otherwise
            # fixes the newest complaint by re-breaking the one before it.
            if correction and note not in correction:
                correction = f"{note}. Also, from an earlier attempt: {correction}"
            else:
                correction = note
            if fields.get("NARRATIVE") and (
                    best_effort is None
                    or len(fields["NARRATIVE"].split())
                    > len(best_effort[0]["NARRATIVE"].split())):
                best_effort = (fields, note)
            if args.debug_raw:
                with open(args.debug_raw, "a", encoding="utf-8") as dbg:
                    dbg.write("\n" + "=" * 70 + "\n")
                    dbg.write(f"SEG {seg['segment']} ATTEMPT {attempt} REJECTED: {note}\n")
                    dbg.write("=" * 70 + "\n" + raw + "\n")
            time.sleep(args.delay)

        if accepted is None and best_effort is not None:
            # These failure classes are exactly what this run must not emit, so
            # they can never come back in through the best-effort door.
            fields, why = best_effort
            # A one- or two-sentence reply is too thin to stand as a period's
            # record; keeping it would understate the gap rather than show it.
            too_thin = len(split_sentences(fields["NARRATIVE"])) < 3
            hard = ("PROMPT LEAK", "lazy filler", "banned pipeline word",
                    "source hedges", "narrative names", "narrative contains a timestamp")
            if too_thin or why.startswith(hard):
                best_effort = None
            else:
                accepted, note = fields, why
                overlap = ngram_overlap(fields["NARRATIVE"], observations)
                entry["quality_flag"] = f"accepted with warning: {why}"

        if accepted:
            entry.update({
                "instruments": accepted.get("INSTRUMENTS"),
                "anatomy": accepted.get("ANATOMY"),
                "cause_effect": accepted.get("CAUSE_EFFECT"),
                "narrative": accepted["NARRATIVE"],
                "verbatim_overlap": round(overlap, 3),
                "status": "ok",
            })
            previous = accepted["NARRATIVE"]
        else:
            entry.update({
                "narrative": f"[DATA MISSING] Synthesis failed after "
                             f"{args.attempts} attempts ({note}). Source "
                             f"observations preserved below.",
                "raw_source_observations": observations,
                "status": "failed",
            })
            # Do not chain a failed narrative forward as context.

        calls = COST_LOG[cost_mark:]
        entry["api_calls"] = len(calls)
        entry["cost_usd"] = round(sum(c["cost_usd"] or 0 for c in calls), 8)
        entry["latency_ms"] = sum(c["latency_ms"] for c in calls)
        entry["prompt_tokens"] = sum(c["prompt_tokens"] or 0 for c in calls)
        entry["completion_tokens"] = sum(c["completion_tokens"] or 0 for c in calls)

        entry["data_missing"] = missing
        if missing:
            entry["narrative"] = ("[DATA MISSING] "
                                  + ", ".join(f"period {m['timestamp'] or m['batch']}: "
                                              f"{m['reason']}" for m in missing)
                                  + "\n\n" + entry["narrative"])
        entry["implausibly_long"] = long_flag or thin_flag
        if entry["implausibly_long"]:
            reasons = []
            if long_flag:
                reasons.append(f"spans {seg['duration_minutes']:.1f} min")
            if thin_flag:
                reasons.append(
                    f"source text is highly repetitive "
                    f"(mean pairwise similarity {seg['source_repetitiveness']:.2f}, "
                    f"mean {seg['source_mean_words']:.0f} words per source period)")
            entry["review_note"] = (
                "Review: this period " + " and ".join(reasons)
                + f", merged from {len(seg['source_batches'])} source period(s). "
                "The time range may be wider than the underlying observations can "
                "genuinely support.")

        results.append(entry)
        print(f"  seg {seg['segment']:>2} {seg['timestamp']}  {entry['status']}  "
              f"overlap={entry.get('verbatim_overlap', 'n/a')}  "
              f"batches={seg['source_batches']}", flush=True)
        time.sleep(args.delay)

    payload = {
        "source": args.json,
        "model": MODEL_NAME,
        "provider": "openrouter",
        "fps": FPS,
        "timestamp_method": f"frame_number / {FPS:g} fps, computed in Python from "
                            "frame filenames; the model never sees or writes a "
                            "timestamp",
        "total_source_batches": len(batches),
        "total_segments": len(results),
        "usage": {
            "api_calls": len(COST_LOG),
            "total_cost_usd": round(sum(c["cost_usd"] or 0 for c in COST_LOG), 6),
            "total_prompt_tokens": sum(c["prompt_tokens"] or 0 for c in COST_LOG),
            "total_completion_tokens": sum(c["completion_tokens"] or 0
                                           for c in COST_LOG),
            "total_latency_ms": sum(c["latency_ms"] for c in COST_LOG),
        },
        "sampling_gaps": gaps,
        "unusable_source_batches": [{"batch": b, "reason": r} for b, r in unusable],
        "segments_flagged_long": [s["segment"] for s in results
                                  if s.get("implausibly_long")],
        "segments_data_missing": [s["segment"] for s in results
                                  if s.get("status") == "data_missing"],
        "segments_failed": [s["segment"] for s in results
                            if s.get("status") == "failed"],
        "segments": results,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    print(f"\nWrote {args.out}")
    write_markdown(args.md_out, payload)
    print(f"Wrote {args.md_out}")

    failed = payload["segments_failed"]
    if failed:
        print(f"\nFAILED segments: {failed}")


def write_markdown(path, payload):
    lines = ["# Laparoscopic Cholecystectomy — Operative Transcript", "",
             f"Synthesized by `{payload['model']}` (via {payload['provider']}) "
             f"from `{payload['source']}`.", "",
             f"- Timestamps: frame number / {payload['fps']:g} fps, computed in "
             "Python from frame filenames — not generated by the model",
             f"- {payload['total_source_batches']} source periods "
             f"-> {payload['total_segments']} narrative segments", ""]
    if payload["segments_flagged_long"]:
        lines += [f"> **Review:** segments flagged for an implausibly wide time "
                  f"range relative to their sources: "
                  f"{payload['segments_flagged_long']}", ""]
    if payload.get("sampling_gaps"):
        lines += ["> **[DATA MISSING]** stretches of the recording with no frames "
                  "extracted, so no narrative exists for them:", ""]
        for g in payload["sampling_gaps"]:
            lines += [f">   - `{g['timestamp']}` — {g['gap_minutes']:.1f} minutes "
                      "unrecorded"]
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
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


if __name__ == "__main__":
    main()
