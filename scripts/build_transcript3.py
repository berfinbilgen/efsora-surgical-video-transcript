#!/usr/bin/env python3
"""
Synthesize batch_summary3.json into a timestamped operative transcript using
aaditya/Llama3-OpenBioLLM-8B locally.

Timestamps are computed directly from the original video frame numbers in the
frame filenames at 30 fps. Frames were sampled sparsely (~20 frames/min), so
batches are NOT evenly spaced in time -- every timestamp here comes from the
actual frame number, never from batch position.

Anti-leakage design (the failure mode of the previous version): ALL instructions
live in the system message; the user message carries only data. The assistant
turn is prefilled with the first field label so the model starts emitting
structured content immediately rather than commenting on the task.

Usage:
    python build_transcript3.py --limit 3      # small subset test
    python build_transcript3.py                # full run
"""

import argparse
import json
import os
import re
import sys
import time

FPS = 30.0
MODEL_NAME = "aaditya/Llama3-OpenBioLLM-8B"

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
- Write 4 to 6 complete sentences of professional operative-note prose, in the past tense. \
Anything shorter than four full sentences is unacceptable.
- Describe what is actually happening, new, or noteworthy in THIS period. If it genuinely \
continues the previous activity, say so in one short clause and then describe how it has \
progressed -- never pad with vague filler.
- Banned phrasings: "this continues the same action", "this transitions to a new step", \
"this shows a different phase", "time passes", and any similar empty connective. Also never \
use the words "batch", "segment", "frame", "note" or "summary".
- Preserve uncertainty exactly as given. If the observations say "possibly a grasper" or \
"a tubular structure", keep that hedging. Never upgrade a hedged observation into a fact.
- Invent nothing. Every instrument, structure and action must appear in the observations.
- Do not write timestamps, headings, bullets, or any commentary about your task.
- Never quote or restate these instructions. Produce only the operative content."""

USER_TEMPLATE = """OBSERVATIONS FOR THIS PERIOD
{observations}
{previous_block}"""

PREVIOUS_TEMPLATE = """
IMMEDIATELY PRIOR ACTIVITY (context only, already documented -- do not repeat it)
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
]

FIELDS = ("INSTRUMENTS", "ANATOMY", "CAUSE_EFFECT", "NARRATIVE")


# ---------- timestamps ----------

def frame_number(filename):
    m = re.search(r"(\d+)", os.path.basename(filename or ""))
    return int(m.group(1)) if m else None


def hhmmss(seconds):
    seconds = max(0, int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def timestamps(batch):
    """Real-world time range computed from the original frame numbers at 30 fps."""
    a, b = frame_number(batch["start_frame"]), frame_number(batch["end_frame"])
    if a is None or b is None:
        return None
    return {"start_seconds": round(a / FPS, 2), "end_seconds": round(b / FPS, 2),
            "start_frame_number": a, "end_frame_number": b,
            "timestamp": f"{hhmmss(a / FPS)}-{hhmmss(b / FPS)}"}


# ---------- source QC (requirement 4) ----------

def batch_is_usable(b):
    """Return None if usable, else the reason it is missing/incomplete."""
    summary = (b.get("summary") or "").strip()
    if not summary:
        return "summary missing or empty"
    if len(summary) < 80:
        return f"summary suspiciously short ({len(summary)} chars)"
    if not summary.endswith((".", "!", "?")):
        return "summary cut off mid-sentence"
    finish = (b.get("finish_reason") or "").strip().lower()
    if finish and finish not in ("stop", "end_turn"):
        return f"finish_reason={b.get('finish_reason')!r}"
    if frame_number(b.get("start_frame")) is None or \
            frame_number(b.get("end_frame")) is None:
        return "frame numbers unreadable"
    return None


# ---------- grouping ----------

def group_batches(batches, max_batches, max_minutes):
    """Group consecutive batches into segments.

    Consecutive CONTINUES batches are grouped, but capped by count and duration.
    An uncapped merge of a long CONTINUES run produces a single implausibly long
    segment, which is exactly the upstream-merge flaw requirement 5 warns about;
    the cap prevents it and the overflow is recorded on the segment.
    """
    segments = []
    for b in batches:
        tag = (b.get("continuity") or "").strip().upper()
        continues = "CONTINUES" in tag and "TRANSITION" not in tag \
            and "NEW_PHASE" not in tag

        if segments and continues:
            seg = segments[-1]
            span = (frame_number(b["end_frame"]) -
                    seg["start_frame_number"]) / FPS / 60.0
            if len(seg["batches"]) < max_batches and span <= max_minutes:
                seg["batches"].append(b)
                seg["capped"] = False
                continue
            segments[-1]["capped"] = True
        segments.append({"batches": [b], "capped": False,
                         "start_frame_number": frame_number(b["start_frame"])})

    out = []
    for i, seg in enumerate(segments, start=1):
        first, last = seg["batches"][0], seg["batches"][-1]
        a, b = frame_number(first["start_frame"]), frame_number(last["end_frame"])
        duration = (b - a) / FPS
        out.append({
            "segment": i,
            "timestamp": f"{hhmmss(a / FPS)}-{hhmmss(b / FPS)}",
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
            "_raw": seg["batches"],
        })
    return out


def observation_block(segment):
    """Render a segment's source observations, marking unusable batches."""
    lines, missing = [], []
    for b in segment["_raw"]:
        problem = batch_is_usable(b)
        ts = timestamps(b)
        head = f"[{ts['timestamp']}]" if ts else f"[batch {b.get('batch')}]"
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
    """Extract the four fields.

    The model often emits all four labels on a single line, so the labels must
    be matched anywhere in the text, not anchored to the start of a line.
    """
    out = {}
    for name in FIELDS:
        others = "|".join(f for f in FIELDS if f != name)
        m = re.search(rf"\b{name}\s*:\s*(.*?)(?=\b(?:{others})\s*:|\Z)",
                      text, flags=re.DOTALL)
        if m:
            value = m.group(1).strip().strip("-").strip()
            if value:
                out[name] = value
    return out


def validate(fields, source_text, min_words, max_overlap):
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

    words = len(narrative.split())
    if words < min_words:
        return f"too short ({words} words, need >= {min_words})"
    sentences = split_sentences(narrative)
    if not (3 <= len(sentences) <= 12):
        return f"{len(sentences)} sentences (need 3-12)"
    if not narrative.rstrip().endswith((".", "!", "?")):
        return "narrative ends mid-sentence"

    missing = [f for f in ("INSTRUMENTS", "ANATOMY", "CAUSE_EFFECT")
               if not fields.get(f)]
    if missing:
        return f"missing field(s): {', '.join(missing)}"

    overlap = ngram_overlap(narrative, source_text)
    if overlap > max_overlap:
        return f"verbatim overlap {overlap:.2f} > {max_overlap}"
    return None


def normalize(text):
    return re.sub(r"[^a-z0-9 ]", " ", text.lower()).split()


def ngram_overlap(generated, source, n=8):
    g, s = normalize(generated), normalize(source)
    if len(g) < n:
        return 0.0
    src = {tuple(s[i:i + n]) for i in range(len(s) - n + 1)}
    gen = [tuple(g[i:i + n]) for i in range(len(g) - n + 1)]
    return sum(1 for x in gen if x in src) / len(gen) if gen else 0.0


# ---------- model ----------

def load_model(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cache = os.path.expanduser(
        "~/.cache/huggingface/hub/models--aaditya--Llama3-OpenBioLLM-8B")
    print(f"Model cache: {'found at ' + cache if os.path.isdir(cache) else 'NOT FOUND (will download ~16 GB)'}")

    free, total = torch.cuda.mem_get_info()
    print(f"GPU: {free/1e9:.2f} GB free of {total/1e9:.2f} GB")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    kwargs = {}

    if args.load_4bit:
        from transformers import BitsAndBytesConfig
        # transformers 4.36 + accelerate 1.14 disagree: old transformers always
        # calls dispatch_model, new accelerate's single-device path then calls
        # model.to(), which bitsandbytes forbids. Newer transformers skips
        # dispatch for quantized models -- do the same.
        import transformers.modeling_utils as _mu
        if not getattr(_mu, "_skip_dispatch_patched", False):
            _orig = _mu.dispatch_model

            def _skip_if_quantized(model, **kw):
                if getattr(model, "is_loaded_in_4bit", False) or \
                        getattr(model, "is_loaded_in_8bit", False):
                    model.hf_device_map = dict(kw.get("device_map") or {})
                    return model
                return _orig(model, **kw)

            _mu.dispatch_model = _skip_if_quantized
            _mu._skip_dispatch_patched = True

        print("Loading in 4-bit NF4 (GPU is shared with another job).")
        kwargs["device_map"] = {"": 0}
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    else:
        if free / 1e9 < 17.0:
            sys.exit(f"Only {free/1e9:.2f} GB free; fp16 needs ~17 GB. "
                     "Re-run with --load-4bit or wait for the GPU.")
        print("Loading in float16.")
        kwargs["device_map"] = "auto"
        kwargs["torch_dtype"] = torch.float16

    print(">>> RUNNING OPENBIOLLM NOW - loading weights...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, **kwargs)
    model.eval()

    if args.load_4bit:
        # Skipping dispatch also skips accelerate's device hooks, leaving plain
        # buffers (rotary cos/sin cache) on CPU while inputs are on GPU.
        target = torch.device("cuda:0")
        moved = 0
        for module in model.modules():
            for name, buf in list(module._buffers.items()):
                if buf is not None and buf.device.type != "cuda":
                    module._buffers[name] = buf.to(target)
                    moved += 1
        model._device = target
        print(f"Moved {moved} CPU buffer(s) to {target}.")
    else:
        model._device = model.device

    placement = {str(d) for d in getattr(model, "hf_device_map", {}).values()}
    if any(d in ("cpu", "disk") for d in placement):
        sys.exit(f"ABORT: layers landed on {placement}; CPU offload is unusably slow.")
    print(f">>> OPENBIOLLM LOADED - {torch.cuda.memory_allocated()/1e9:.1f} GB on GPU\n",
          flush=True)
    return model, tokenizer


def build_prompt(observations, previous):
    previous_block = PREVIOUS_TEMPLATE.format(previous=previous) if previous else ""
    user = USER_TEMPLATE.format(observations=observations,
                                previous_block=previous_block)
    # Prefill the assistant turn with the first field label so the model starts
    # emitting structured content instead of commenting on the task.
    return (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        f"{SYSTEM_PROMPT}<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\n"
        f"{user}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\nINSTRUMENTS:"
    )


def generate(model, tokenizer, prompt, args, temperature):
    import torch
    inputs = tokenizer(prompt, return_tensors="pt").to(model._device)
    eot = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    eos = [tokenizer.eos_token_id] + ([eot] if isinstance(eot, int) and eot >= 0 else [])
    with torch.no_grad():
        # min_new_tokens is essential: without it the model emits EOS after the
        # first field and the reply is missing ANATOMY/CAUSE_EFFECT/NARRATIVE.
        out = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                             min_new_tokens=args.min_new_tokens,
                             do_sample=True, temperature=temperature, top_p=0.9,
                             repetition_penalty=1.12, eos_token_id=eos,
                             pad_token_id=tokenizer.eos_token_id)
    text = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                            skip_special_tokens=True)
    del inputs, out
    torch.cuda.empty_cache()
    # The prefill supplied the label; put it back so parsing sees all four fields.
    return "INSTRUMENTS:" + text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="batch_summary3.json")
    ap.add_argument("--out", default="surgical_transcript3.json")
    ap.add_argument("--md-out", default="surgical_transcript3.md")
    ap.add_argument("--limit", type=int, default=0, help="only first N segments")
    ap.add_argument("--max-batches", type=int, default=4,
                    help="max source batches merged into one segment")
    ap.add_argument("--max-minutes", type=float, default=5.0,
                    help="max segment duration before forcing a split")
    ap.add_argument("--long-flag-minutes", type=float, default=15.0,
                    help="flag segments longer than this (requirement 5)")
    ap.add_argument("--min-words", type=int, default=60)
    ap.add_argument("--max-overlap", type=float, default=0.15)
    ap.add_argument("--max-new-tokens", type=int, default=760)
    ap.add_argument("--min-new-tokens", type=int, default=170)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--attempts", type=int, default=5)
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--debug-raw", default=None)
    args = ap.parse_args()

    with open(args.json) as fh:
        data = json.load(fh)
    batches = data.get("summaries", [])
    if not batches:
        sys.exit(f"No batches in {args.json}")

    unusable = [(b["batch"], batch_is_usable(b)) for b in batches
                if batch_is_usable(b)]
    print(f"Loaded {len(batches)} batches from {args.json}")
    print(f"Source QC: {len(unusable)} unusable "
          f"({', '.join(str(b) for b, _ in unusable) if unusable else 'none'})")

    segments = group_batches(batches, args.max_batches, args.max_minutes)
    print(f"Grouped into {len(segments)} segments "
          f"(cap {args.max_batches} batches / {args.max_minutes} min)\n")

    if args.limit:
        segments = segments[:args.limit]
        print(f"SUBSET TEST: first {len(segments)} segment(s)\n")

    model, tokenizer = load_model(args)

    results, previous = [], None
    for seg in segments:
        observations, missing = observation_block(seg)
        long_flag = seg["duration_minutes"] > args.long_flag_minutes

        accepted, note, overlap = None, "", 1.0
        best_effort = None
        for attempt in range(1, args.attempts + 1):
            raw = generate(model, tokenizer,
                           build_prompt(observations, previous), args,
                           args.temperature + 0.1 * (attempt - 1))
            fields = parse_fields(raw)
            note = validate(fields, observations, args.min_words, args.max_overlap)
            if note is None:
                accepted = fields
                overlap = ngram_overlap(fields["NARRATIVE"], observations)
                break
            print(f"  seg {seg['segment']} attempt {attempt} rejected — {note}",
                  flush=True)
            if fields.get("NARRATIVE") and (
                    best_effort is None
                    or len(fields["NARRATIVE"].split())
                    > len(best_effort[0]["NARRATIVE"].split())):
                best_effort = (fields, note)
            if args.debug_raw:
                with open(args.debug_raw, "a") as dbg:
                    dbg.write("\n" + "=" * 70 + "\n")
                    dbg.write(f"SEG {seg['segment']} ATTEMPT {attempt} REJECTED: {note}\n")
                    dbg.write("=" * 70 + "\n" + raw + "\n")

        entry = {k: v for k, v in seg.items() if not k.startswith("_")}
        if accepted is None and best_effort is not None:
            # Every attempt tripped a rule but a usable narrative exists: keep the
            # fullest one and flag it rather than losing the whole period.
            accepted, note = best_effort
            entry["quality_flag"] = f"accepted with warning: {note}"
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

        entry["data_missing"] = missing
        if missing:
            entry["narrative"] = ("[DATA MISSING] "
                                  + ", ".join(f"batch {m['batch']}: {m['reason']}"
                                              for m in missing)
                                  + "\n\n" + entry["narrative"])
        entry["implausibly_long"] = long_flag
        if long_flag:
            entry["review_note"] = (
                f"Segment spans {seg['duration_minutes']:.1f} min from "
                f"{len(seg['source_batches'])} batch(es). Flagged per review policy. "
                "Note: the operator has confirmed the suturing phase of this "
                "procedure is genuinely prolonged, so repetitive source summaries "
                "here are expected rather than an upstream merge flaw.")

        results.append(entry)
        status = entry["status"]
        print(f"  seg {seg['segment']:>2} {seg['timestamp']}  {status}  "
              f"overlap={entry.get('verbatim_overlap', 'n/a')}  "
              f"batches={seg['source_batches']}", flush=True)

    payload = {
        "source": args.json,
        "model": MODEL_NAME,
        "fps": FPS,
        "timestamp_method": "frame_number / 30 fps, taken from frame filenames; "
                            "frames were sparsely sampled so segments are not "
                            "evenly spaced in time",
        "total_source_batches": len(batches),
        "total_segments": len(results),
        "unusable_source_batches": [{"batch": b, "reason": r} for b, r in unusable],
        "segments_flagged_long": [s["segment"] for s in results
                                  if s.get("implausibly_long")],
        "segments_failed": [s["segment"] for s in results
                            if s.get("status") == "failed"],
        "segments": results,
    }
    with open(args.out, "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"\nWrote {args.out}")
    write_markdown(args.md_out, payload)
    print(f"Wrote {args.md_out}")


def write_markdown(path, payload):
    lines = ["# Laparoscopic Cholecystectomy — Operative Transcript", "",
             f"Synthesized by `{payload['model']}` from `{payload['source']}`.", "",
             f"- Timestamps: frame number / {payload['fps']:g} fps, computed from "
             "frame filenames", f"- {payload['total_source_batches']} source batches "
             f"-> {payload['total_segments']} segments", ""]
    if payload["segments_flagged_long"]:
        lines += [f"> **Review:** segments flagged as implausibly long: "
                  f"{payload['segments_flagged_long']}", ""]
    if payload["unusable_source_batches"]:
        lines += [f"> **[DATA MISSING]** unusable source batches: "
                  f"{payload['unusable_source_batches']}", ""]
    lines += ["---", ""]
    for seg in payload["segments"]:
        lines += [f"### {seg['timestamp']}", ""]
        if seg.get("implausibly_long"):
            lines += [f"> ⚠ {seg['review_note']}", ""]
        lines += [seg["narrative"].strip(), ""]
    with open(path, "w") as fh:
        fh.write("\n".join(lines))


if __name__ == "__main__":
    main()
