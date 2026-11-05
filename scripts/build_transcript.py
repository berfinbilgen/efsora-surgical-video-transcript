#!/usr/bin/env python3
"""
Turn summaries2_final.json into a synthesized operative transcript.

Pipeline:
  1. QC   — flag batches with a non-clean finish_reason, zero/near-zero cost,
            or a missing/empty summary.
  2. Time — frame filename -> MM:SS using --fps (default 30).
  3. Merge — consecutive batches tagged CONTINUES fold into one segment;
            TRANSITIONS / NEW_PHASE start a new segment.
  4. Synth — OpenBioLLM rewrites the merged segments into flowing prose.
  5. Guard — reject and retry once if the output copies the source wording.
  6. Write — surgical_transcript_v2.md + merged_segments_v2.json

Usage:
    python build_transcript.py --report-only     # step 1 only
    python build_transcript.py --skip-llm        # steps 1-3, writes merged JSON
    python build_transcript.py                   # everything
"""

import argparse
import json
import os
import re
import sys

CONTINUE_TAGS = {"CONTINUES"}
BREAK_TAGS = {"TRANSITIONS", "NEW_PHASE"}

MODEL_NAME = "aaditya/Llama3-OpenBioLLM-8B"

SYSTEM_PROMPT = """You are a surgical documentation specialist writing the operative \
narrative for a laparoscopic (manual, non-robotic) procedure. You write in clean, flowing \
clinical prose."""

BASE_INSTRUCTION = """Below are observation notes covering one continuous stretch of a \
laparoscopic operation. Rewrite them as ONE flowing paragraph of operative narrative prose.

RULES:
1. Invent nothing. Every instrument, structure and action must come from the notes.
2. PRESERVE UNCERTAINTY. Keep hedging such as "possibly" or "what appears to be" exactly as \
hedged. Never upgrade a hedged observation into a stated fact.
3. Do NOT copy the notes' wording or sentence structure. Paraphrase fully in your own words.
4. Never use the words "portion", "batch", "segment", "frame", "note", "continues" or \
"transitions". Do not label or number anything.
5. Write NO timestamps, NO headings, NO markers, NO bullet points.
6. Write in the past tense, as one continuous paragraph of an operative record.
{transition}
NOTES:
{segments}

Write the paragraph now. No preamble, no commentary, no closing remarks."""

TRANSITION_HINT = """7. The immediately preceding part of the operation ended with: \
"{previous}" — open your paragraph with a natural narrative transition from that (for example \
"Attention then turned to..."), but do NOT repeat its wording or restate its content.
"""

RETRY_SUFFIX = """

CRITICAL — YOUR PREVIOUS ATTEMPT FAILED because it reproduced the notes almost word for word. \
Paraphrase completely this time. Change the verbs, the clause order and the sentence structure. \
If a note reads "A grasping instrument is manipulating adipose tissue", write something like \
"Fatty tissue was teased aside with a grasper" — same clinical meaning, same hedging, visibly \
different wording."""

# Meta-language the model sometimes leaks despite rule 4.
META_PATTERNS = [
    r"^\s*(?:portion|paragraph|segment|batch)\s*\d*\s*(?:rewritten|narrative)?[^:\n]*:\s*",
    r"^\s*(?:here is|here's)[^:\n]*:\s*",
    r"\bthis (?:portion|batch|segment)\b",
    r"\bthe frames? (?:show|reveal)\b",
]


def clean_paragraph(text):
    """Strip leaked meta-labels and pipeline vocabulary from a generated paragraph."""
    out = text.strip()
    for pattern in META_PATTERNS[:2]:
        out = re.sub(pattern, "", out, flags=re.IGNORECASE | re.MULTILINE)
    out = re.sub(r"\bPortion\s+\d+\b", "The operation", out)
    out = re.sub(r"\s{2,}", " ", out)
    return out.strip()


# ---------- step 1: QC ----------

def frame_number(filename):
    m = re.search(r"(\d+)", os.path.basename(filename or ""))
    return int(m.group(1)) if m else None


def qc_report(batches, min_cost=1e-6):
    """Flag batches that look incomplete or unreliable."""
    problems = {}

    def flag(batch, reason):
        problems.setdefault(batch, []).append(reason)

    for b in batches:
        idx = b.get("batch")
        finish = (b.get("finish_reason") or "").strip().lower()
        if finish not in ("stop", "end_turn"):
            flag(idx, f"finish_reason={b.get('finish_reason')!r} (not a clean stop)")

        cost = b.get("cost_usd")
        try:
            cost = float(cost)
        except (TypeError, ValueError):
            cost = None
        if cost is None:
            flag(idx, "cost missing")
        elif cost <= min_cost:
            flag(idx, f"cost is zero/near-zero ({cost})")

        summary = (b.get("summary") or "").strip()
        if not summary:
            flag(idx, "summary missing or empty")
        else:
            if not summary.endswith((".", "!", "?")):
                flag(idx, f"summary ends mid-sentence: ...{summary[-50:]!r}")
            n = b.get("sentence_count")
            if isinstance(n, int) and not (4 <= n <= 5):
                flag(idx, f"sentence_count={n} (outside 4-5)")

        if frame_number(b.get("start_frame")) is None or \
                frame_number(b.get("end_frame")) is None:
            flag(idx, "start/end frame filename has no frame number")

    return problems


def print_qc(batches, problems):
    print("=" * 72)
    print("STEP 1 — BATCH RELIABILITY REPORT")
    print("=" * 72)
    print(f"Batches loaded: {len(batches)}")
    if not problems:
        print("\nNo incomplete or unreliable batches found.")
        print("  - all finish_reason values are a clean 'stop'")
        print("  - all costs are non-zero")
        print("  - all summaries are present, non-empty and end mid-sentence-free")
    else:
        print(f"\n{len(problems)} batch(es) look incomplete or unreliable:\n")
        for idx in sorted(problems):
            print(f"  batch {idx}:")
            for reason in problems[idx]:
                print(f"      - {reason}")
        print("\nRegenerate any of these with:")
        print("  python batch_summarize.py --only <N> --force --out summaries_final")
    print("=" * 72)


# ---------- step 2: timestamps ----------

def mmss(seconds):
    return f"{int(seconds // 60):02d}:{int(seconds % 60):02d}"


def timestamp_range(start_frame, end_frame, fps):
    a, b = frame_number(start_frame), frame_number(end_frame)
    return f"{mmss(a / fps)}-{mmss(b / fps)}", a / fps, b / fps


# ---------- step 3: merge ----------

def merge_segments(batches, fps):
    """Fold consecutive CONTINUES batches into one segment."""
    segments = []
    for b in batches:
        tag = (b.get("continuity") or "").strip().upper()
        is_continuation = (
            segments is not None
            and len(segments) > 0
            and any(t in tag for t in CONTINUE_TAGS)
            and not any(t in tag for t in BREAK_TAGS)
        )

        if is_continuation:
            seg = segments[-1]
            seg["batches"].append(b["batch"])
            seg["end_frame"] = b["end_frame"]
            seg["summaries"].append(b.get("summary", ""))
            for key, field in (("instruments", "instruments"),
                               ("anatomy", "anatomy"),
                               ("cause_effect", "cause_effect")):
                value = (b.get(field) or "").strip()
                if value:
                    seg[key].append(value)
        else:
            segments.append({
                "batches": [b["batch"]],
                "start_frame": b["start_frame"],
                "end_frame": b["end_frame"],
                "continuity": b.get("continuity"),
                "summaries": [b.get("summary", "")],
                "instruments": [(b.get("instruments") or "").strip()] if b.get("instruments") else [],
                "anatomy": [(b.get("anatomy") or "").strip()] if b.get("anatomy") else [],
                "cause_effect": [(b.get("cause_effect") or "").strip()] if b.get("cause_effect") else [],
            })

    for i, seg in enumerate(segments, start=1):
        span, start_s, end_s = timestamp_range(seg["start_frame"], seg["end_frame"], fps)
        seg["segment"] = i
        seg["timestamp"] = span
        seg["start_seconds"] = round(start_s, 2)
        seg["end_seconds"] = round(end_s, 2)
        seg["duration_seconds"] = round(end_s - start_s, 2)
        seg["batch_count"] = len(seg["batches"])
        seg["text"] = " ".join(s.strip() for s in seg["summaries"] if s.strip())
        seg["instruments"] = dedupe_phrases(seg["instruments"])
        seg["anatomy"] = dedupe_phrases(seg["anatomy"])
    return segments


def dedupe_phrases(values):
    """Split comma-separated observation strings into a deduped, ordered list."""
    seen, out = set(), []
    for value in values:
        for item in re.split(r",|;", value):
            item = item.strip().rstrip(".")
            key = item.lower()
            if item and key not in seen:
                seen.add(key)
                out.append(item)
    return out


# ---------- step 5: copy detection ----------

def normalize(text):
    return re.sub(r"[^a-z0-9 ]", " ", text.lower()).split()


def ngram_overlap(generated, source, n=8):
    """Fraction of the generated text's n-grams that appear verbatim in the source."""
    g, s = normalize(generated), normalize(source)
    if len(g) < n:
        return 0.0
    src = {tuple(s[i:i + n]) for i in range(len(s) - n + 1)}
    gen = [tuple(g[i:i + n]) for i in range(len(g) - n + 1)]
    if not gen:
        return 0.0
    return sum(1 for x in gen if x in src) / len(gen)


# ---------- step 4: synthesis ----------

def format_segments(seg):
    """Render one merged segment as observation notes."""
    lines = []
    if seg["instruments"]:
        lines.append(f"Instruments: {', '.join(seg['instruments'])}")
    if seg["anatomy"]:
        lines.append(f"Structures: {', '.join(seg['anatomy'])}")
    lines.append(f"Raw observations: {seg['text']}")
    return "\n".join(lines)


def build_prompt(seg, previous=None, retry=False):
    transition = ""
    if previous:
        tail = previous.strip().split(". ")[-1].strip().rstrip(".")
        transition = TRANSITION_HINT.format(previous=tail[:200])
    instruction = BASE_INSTRUCTION.format(
        segments=format_segments(seg), transition=transition
    )
    if retry:
        instruction += RETRY_SUFFIX
    # Llama-3 chat format written out manually: transformers 4.36 predates
    # Llama 3 and this tokenizer ships no chat_template.
    return (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        f"{SYSTEM_PROMPT}<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\n"
        f"{instruction}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )


def generate(model, tokenizer, prompt, max_new_tokens, temperature, rep_penalty):
    import torch
    device = getattr(model, "_transcript_device", None) or model.device
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    eot = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    eos_ids = [tokenizer.eos_token_id] + ([eot] if isinstance(eot, int) and eot >= 0 else [])
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=0.9,
            repetition_penalty=rep_penalty,
            eos_token_id=eos_ids,
            pad_token_id=tokenizer.eos_token_id,
        )
    text = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    del inputs, out
    torch.cuda.empty_cache()
    return text.strip()


def load_model(args):
    """Load OpenBioLLM, refusing to start if it would silently offload to CPU."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    free, total = torch.cuda.mem_get_info()
    free_gb, total_gb = free / 1e9, total / 1e9
    print(f"GPU: {free_gb:.2f} GB free of {total_gb:.2f} GB")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    kwargs = {"device_map": "auto"}

    if args.load_4bit:
        from transformers import BitsAndBytesConfig
        print("Loading in 4-bit (NF4) — deviates from the fp16 spec, needed for "
              "GPU headroom.")
        # This env pairs transformers 4.36.2 with accelerate 1.14.0. Old
        # transformers calls dispatch_model unconditionally; new accelerate's
        # single-device path then calls model.to(), which bitsandbytes forbids.
        # Newer transformers skips dispatch for quantized models -- do the same.
        # bnb already places Params4bit on the target device while loading, so
        # there is nothing left to dispatch.
        import transformers.modeling_utils as _mu
        if not getattr(_mu, "_skip_dispatch_patched", False):
            _original_dispatch = _mu.dispatch_model

            def _dispatch_unless_quantized(model, **kw):
                if getattr(model, "is_loaded_in_4bit", False) or \
                        getattr(model, "is_loaded_in_8bit", False):
                    model.hf_device_map = dict(kw.get("device_map") or {})
                    return model
                return _original_dispatch(model, **kw)

            _mu.dispatch_model = _dispatch_unless_quantized
            _mu._skip_dispatch_patched = True

        kwargs["device_map"] = {"": 0}
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    else:
        if free_gb < args.min_free_gb:
            sys.exit(
                f"\nABORTING BEFORE LOAD: only {free_gb:.2f} GB free, need "
                f"~{args.min_free_gb:.1f} GB for fp16 without CPU offload.\n"
                "Another process is holding the GPU. Options:\n"
                "  - wait for it to finish, then re-run unchanged\n"
                "  - re-run with --load-4bit (fits in ~5.5 GB)\n"
            )
        print("Loading in float16 (as specified in openbiollm_test.py).")
        kwargs["torch_dtype"] = torch.float16

    print(">>> RUNNING OPENBIOLLM NOW — loading weights, ~2 minutes...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, **kwargs)
    model.eval()

    # Skipping dispatch_model also skips accelerate's device hooks, so buffers
    # created outside the quantized weights (rotary cos/sin cache) can be left on
    # CPU while the tensors indexing them are on GPU. Move them explicitly.
    if args.load_4bit:
        target = torch.device("cuda:0")
        moved = 0
        for module in model.modules():
            for name, buf in list(module._buffers.items()):
                if buf is not None and buf.device.type != "cuda":
                    module._buffers[name] = buf.to(target)
                    moved += 1
        model._transcript_device = target
        print(f"Moved {moved} CPU buffer(s) onto {target}.")

    devices = {str(d) for d in getattr(model, "hf_device_map", {}).values()}
    if any(d in ("cpu", "disk") for d in devices):
        sys.exit(
            f"\nABORTING: parts of the model were placed on {devices}. "
            "CPU offload makes generation unusably slow. Re-run with --load-4bit "
            "or wait for the GPU to free up.\n"
        )
    print(f">>> OPENBIOLLM LOADED — {torch.cuda.memory_allocated()/1e9:.1f} GB on GPU, "
          f"all layers on {devices or {'gpu'}}\n", flush=True)
    return model, tokenizer


def synthesize(segments, args):
    """One generation call per merged segment: mapping is exact, no splitting."""
    import time
    model, tokenizer = load_model(args)

    total = len(segments)
    print(f"Synthesizing {total} segments, one OpenBioLLM call each.")
    print(f"Progress reported every {args.progress_step}%.\n", flush=True)

    results, previous, flagged = [], None, []
    started = time.time()
    next_mark = args.progress_step

    for done, seg in enumerate(segments, start=1):
        source = format_segments(seg)
        best, best_overlap, note = None, 1.0, ""

        for attempt in (1, 2):
            retry = attempt == 2
            text = generate(
                model, tokenizer,
                build_prompt(seg, previous=previous, retry=retry),
                args.max_new_tokens,
                args.temperature if not retry else min(args.temperature + 0.2, 1.0),
                args.rep_penalty,
            )
            para = clean_paragraph(text)
            overlap = ngram_overlap(para, source)

            if len(para) < args.min_chars:
                note = f"too short ({len(para)} chars)"
            elif overlap > args.overlap_threshold:
                note = f"verbatim overlap {overlap:.2f} > {args.overlap_threshold}"
            else:
                best, best_overlap, note = para, overlap, ""
                break

            if len(para) >= args.min_chars and overlap < best_overlap:
                best, best_overlap = para, overlap
            if attempt == 1:
                print(f"    segment {seg['segment']} retry — {note}", flush=True)

        if best is None:
            raise RuntimeError(
                f"segment {seg['segment']} ({seg['timestamp']}) failed twice: {note}."
            )
        if note:
            flagged.append(seg["segment"])

        results.append({"segment": seg["segment"], "timestamp": seg["timestamp"],
                        "text": best, "overlap": round(best_overlap, 3)})
        previous = best

        pct = done / total * 100
        if pct >= next_mark or done == total:
            elapsed = time.time() - started
            eta = elapsed / done * (total - done)
            print(f"  [{pct:5.1f}%] {done}/{total} segments  "
                  f"elapsed {elapsed/60:.1f}m  eta {eta/60:.1f}m  "
                  f"(last overlap {best_overlap:.2f})", flush=True)
            while next_mark <= pct:
                next_mark += args.progress_step

    if flagged:
        print(f"\nWARNING: segments still above overlap threshold: {flagged}")
    return results


# ---------- output ----------

def write_markdown(path, segments, pieces, args, problems):
    by_seg = {p["segment"]: p for p in pieces}
    lines = [
        "# Laparoscopic Cholecystectomy — Operative Transcript",
        "",
        f"Synthesized from frame-batch observations by `{MODEL_NAME}`.",
        "",
        f"- Source: `{args.json}`",
        f"- Frame rate assumed: {args.fps:g} fps",
        f"- {args.batch_total} batches merged into {len(segments)} segments",
        f"- Covered span: {segments[0]['timestamp'].split('-')[0]}"
        f"-{segments[-1]['timestamp'].split('-')[1]}",
        "",
    ]
    if problems:
        lines += [f"> **Data quality note:** batches flagged as unreliable: "
                  f"{', '.join(str(i) for i in sorted(problems))}.", ""]
    lines += ["---", "", "## Operative Narrative", ""]

    for seg in segments:
        piece = by_seg.get(seg["segment"])
        if not piece:
            continue
        lines += [f"### {seg['timestamp']}", "", piece["text"].strip(), ""]

    lines += ["---", "", "## Segment Index", "",
              "| Segment | Time | Batches | Continuity | Instruments noted |",
              "|---|---|---|---|---|"]
    for seg in segments:
        instruments = ", ".join(seg["instruments"][:4]) or "—"
        lines.append(
            f"| {seg['segment']} | {seg['timestamp']} | "
            f"{seg['batches'][0]}-{seg['batches'][-1]} ({seg['batch_count']}) | "
            f"{seg['continuity']} | {instruments} |"
        )
    lines.append("")
    with open(path, "w") as fh:
        fh.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", default="summaries2_final.json")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--merged", default="merged_segments_v2.json")
    ap.add_argument("--out", default="surgical_transcript2.md")
    ap.add_argument("--chunk", type=int, default=3,
                    help="segments per generation call")
    ap.add_argument("--max-new-tokens", type=int, default=600)
    ap.add_argument("--temperature", type=float, default=0.7,
                    help="sampling is required; greedy makes this model copy the source")
    ap.add_argument("--rep-penalty", type=float, default=1.1)
    ap.add_argument("--min-chars", type=int, default=150,
                    help="reject generations shorter than this")
    ap.add_argument("--load-4bit", action="store_true",
                    help="4-bit NF4 load (~5.5 GB) instead of fp16")
    ap.add_argument("--min-free-gb", type=float, default=17.0,
                    help="required free VRAM for an fp16 load")
    ap.add_argument("--progress-step", type=float, default=10.0,
                    help="report progress every N percent")
    ap.add_argument("--overlap-threshold", type=float, default=0.15,
                    help="max fraction of 8-grams shared with the source")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--skip-llm", action="store_true")
    args = ap.parse_args()

    with open(args.json) as fh:
        data = json.load(fh)
    batches = data.get("summaries", data if isinstance(data, list) else [])
    if not batches:
        sys.exit(f"No batch entries found in {args.json}")
    args.batch_total = len(batches)

    # Step 1
    problems = qc_report(batches)
    print_qc(batches, problems)
    if args.report_only:
        return

    # Steps 2-3
    segments = merge_segments(batches, args.fps)
    merged_payload = {
        "source": args.json,
        "fps": args.fps,
        "total_batches": len(batches),
        "total_segments": len(segments),
        "flagged_batches": {str(k): v for k, v in problems.items()},
        "segments": segments,
    }
    with open(args.merged, "w") as fh:
        json.dump(merged_payload, fh, indent=2)

    merged_away = len(batches) - len(segments)
    print(f"\nSTEP 2-3 — {len(batches)} batches merged into {len(segments)} segments "
          f"({merged_away} CONTINUES batches folded in)")
    print(f"  wrote {args.merged}")
    for seg in segments:
        print(f"  segment {seg['segment']:>2}  {seg['timestamp']}  "
              f"batches {seg['batches'][0]}-{seg['batches'][-1]:<3} "
              f"({seg['batch_count']}x)  {seg['continuity']}")

    if args.skip_llm:
        print("\n--skip-llm set; stopping before synthesis.")
        return

    # Steps 4-5
    pieces = synthesize(segments, args)

    # Step 6
    write_markdown(args.out, segments, pieces, args, problems)
    print(f"\nWrote {args.out}")
    print(f"Wrote narrative for {len(pieces)}/{len(segments)} segments.")


if __name__ == "__main__":
    main()
