---
title: "Surgical Transcript — Pipeline Diagnosis & Independent Frame Verification"
subtitle: "Review of surgical_transcript.md against the source video frames"
date: "30 July 2026"
---

# Executive summary

Two separate pieces of work are recorded here.

**Part A — why the pipeline produced no output.** `generate_transcript.py` was a truncated file: it built the LLM prompt and then stopped, with no generation or file-writing code. Three further defects surfaced while fixing it (a missing chat template, a CUDA out-of-memory failure caused by a shared GPU, and a generation-length cap that cut the transcript mid-sentence). All four are now fixed and the pipeline runs end to end.

**Part B — whether the resulting transcript is accurate.** It is not. The transcript describes a laparoscopic cholecystectomy. Approximately 205 frames sampled across the full 103-minute video — reviewed by me and four independent reviewers working blind to one another — contain **no liver, no gallbladder, no cystic duct or artery, and no surgical clip of any kind**. Roughly 40 minutes of the video has no extracted frames at all, yet the transcript narrates those minutes with the same confidence as fully-evidenced stretches.

The single most dangerous property of this output is that its confidence is uniform. A claim backed by sixty sharp frames and a claim backed by zero frames read identically.

---

# Part A — Pipeline diagnosis

## A.1 The "half-cut" run: why no surgical_transcript.md appeared

The script file itself was truncated. `generate_transcript.py` ended at the closing quotes of the `synthesis_prompt` string. There was no code after it to tokenize the prompt, call `model.generate`, or write `OUTPUT_TRANSCRIPT`.

Every run therefore did exactly what the code said: it parsed the JSON, wrote `merged_segments.json`, loaded the 8B model onto the GPU, built the prompt string, and exited cleanly with status 0. It was never an out-of-memory kill or a crash. The "half" that ran was the whole file.

## A.2 Environment defect: wrong interpreter

The system `python3` has no `transformers` installed. The script must be run with the project virtualenv:

    EndoChat/endochat_env/bin/python generate_transcript.py

That environment has transformers 4.36.2 and torch 2.13.0+cu130 with CUDA available.

## A.3 Defect: missing Llama-3 chat template

The venv's transformers 4.36.2 has no `chat_template` registered for this tokenizer and silently fell back to ChatML. The model received a malformed prompt and replied with a 65-character non-answer: *"I'm ready to receive the final transcript. Please provide it now."*

Fixed by hard-coding the Llama-3 instruct format with explicit `<|begin_of_text|>`, `<|start_header_id|>` and `<|eot_id|>` tokens, and passing `<|eot_id|>` as a terminator.

## A.4 Defect: CUDA out-of-memory on a shared GPU

The L4 has 23 GB. OpenBioLLM-8B in fp16 occupies about 16 GB, which fits comfortably in isolation. However:

- A training job (`train.py`) was running concurrently and held 2.7–3.0 GB.
- transformers 4.36 materialises a full fp32 logits tensor over the entire prompt inside `model.generate` — roughly 1.9 GB for the 3,801-token prompt.

Together these exceeded capacity and the run died with `torch.OutOfMemoryError: Tried to allocate 1.82 GiB`.

Fixed by replacing `model.generate` with a manual loop that prefills the prompt in 512-token chunks and then generates token-by-token, keeping peak memory well below the available headroom. Also run with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to limit fragmentation.

## A.5 Defect: generation cap truncated the transcript

The first successful run capped generation at 2,048 tokens and stopped mid-sentence at roughly the 75-minute mark of the surgery. Raising the cap to 4,096 tokens (prompt ~3.8k + generation 4k, within the 8k context limit) produced a complete 13,496-character transcript ending on a full sentence.

## A.6 Structural defects found by diffing the output against its own input

Comparing `surgical_transcript.md` against `merged_segments.json` — that is, checking the LLM's fidelity to the data it was given, independently of whether that data is correct:

| Defect | Detail |
|---|---|
| Dropped segment | 24:46–25:28 never appears in the output |
| Dropped segment | 97:10–97:57 never appears in the output |
| Timestamp misattribution | The final four entries are shifted by one segment |
| Truncated record | Output ends at 97:07; the video runs to 103:00 |

The misattribution is why the transcript's knot-tying claim lands on a timestamp where no instrument is visible. Specifically:

- Text placed at 92:30–93:22 actually belongs to input segment 93:26–94:15.
- Text placed at 93:26–94:15 (the suture/knot description) actually belongs to 94:23–97:07.
- Text placed at 94:15–97:07 actually belongs to 97:57–103:00.

The range 94:15–97:07 does not exist in the input at all — the model invented it.

---

# Part B — Independent frame verification

## B.1 Method

Frames live in `/home/ubuntu/ekim_workspace/testing/GeminiTest/`, 1,173 files spanning frame_0000178 to frame_0185416 (00:00 to 103:00 at 30 fps). This is the same frame set the upstream pipeline summarised, confirmed by matching the filenames in `combined_summary.json`.

Coverage was split into four windows, each assigned to an independent reviewer given the specific transcript claims for that window and instructed to be skeptical and cite frame filenames. I separately examined fourteen frames directly. Approximately 205 frames were viewed in total — about 17% of the set — distributed across every claim in the transcript.

## B.2 The headline finding

**The transcript describes a laparoscopic cholecystectomy. The frames do not show one.**

No liver, no gallbladder, no cystic duct or artery, and not one surgical clip appears in any frame reviewed. All four reviewers reached this independently.

What the frames do show: congested small-bowel loops, a large lobulated hemorrhagic mass, pelvic structures, gloved fingers working directly on tissue, and intracorporeal suturing at the end.

The reviewers disagreed on what the procedure actually is. One read the 40–70 minute anatomy as gynecologic (a uterus-like organ plus fimbriated tissue at frame_0118803). Another read the opening as manual handling of exteriorised bowel. Single-frame organ identification is genuinely uncertain and I will not assert what the operation is. What is not uncertain is what it is not.

## B.3 Frame coverage — roughly 40 minutes has no evidence at all

This finding required no image review; it follows from the frame numbering alone.

| Blind gap | Duration |
|---|---|
| 06:54 → 17:06 | 10.2 minutes, zero frames |
| 41:04 → 66:00 | 24.9 minutes, zero frames |
| 98:02 → 103:00 | 5.0 minutes, zero frames |

About 40 of the video's 103 minutes has no extracted frames in existence. No amount of review could verify transcript claims covering those spans.

---

## B.4 What the transcript gets right

**The gross rhythm and chronology.** Tissue handled manually early, an obscured middle stretch, instruments entering later, suturing at the end — that sequence is real.

**Gloved fingers at 17:31–18:31.** The transcript's most accurate segment. frame_0031707 (17:36) shows unmistakable fingers gripping tissue; confirmed at frame_0032143 and frame_0033331. It correctly notes the field is obscured first (frame_0031935, frame_0033199).

**The suture and knot-tying are real.** This is the claim most likely to have been hallucinated, and it holds up. frame_0171875 (95:29) clearly shows a violet monofilament and a fine needle in tissue. frame_0168859 shows a serrated jaw gripping the thread mid-throw. The description is accurate — it is simply attached to the wrong timestamp.

**Small intestine identification** is often correct: frame_0062246 (34:34) shows textbook bowel loops with mesenteric vessels.

**Obscured and dark stretches are honestly flagged.** frame_0036116 (20:03) really is a defocused blur; frame_0174590 really is nearly black.

**Hedging language survived synthesis.** The instruction to preserve "possibly" and "likely" rather than stating things as fact was followed.

---

## B.5 What the transcript gets wrong or overstates

### The anatomy is confabulated

"Freeing the gallbladder from its attachments", "the gallbladder bed", "possibly the cystic duct or artery" — none of this exists in any frame. The large congested mass dominating the video from about 32:00 onward (frame_0060787, frame_0072834) is the most salient object present, and the transcript only ever calls it "the gallbladder".

### Every clip claim is false

The transcript asserts clip application at 19:21, 21:27, 23:25, 27:10, 75:24, 76:16 and 77:40. No clip is applied and no clip is left on tissue in any frame reviewed.

- **19:21–20:04** — the "clip applier" is a blunt-tipped rod with a stepped collar, no jaws and no cartridge (frame_0035396, frame_0035706).
- **27:10–30:04** — the "white cylindrical object" genuinely exists (frame_0053142, frame_0049332, frame_0051243) but reads as the white pusher of an endoloop or pre-tied ligature, not a clip cartridge. No clip appears on tissue afterward.
- **75:24–76:12** — the "clip applier" is a very large-bore polished cylinder roughly ten times the diameter of the other instruments, with no jaws at all (frame_0135889).

### The cautery smoke and charring never happen

Three nearly word-for-word identical sentences cover 24:07–24:43, 25:30–26:10 and 26:10–27:07, each claiming "visible smoke and charring". Fourteen frames sampled across that range show neither (frame_0043616, frame_0045090, frame_0046732). The dark regions are wet clotted blood, not dry char. These are not three distinct events — it is one boilerplate sentence repeated three times.

### A grasper is invented in the opening six minutes

The transcript says "a surgical instrument, likely a grasper" retracts bowel from 00:05. It is bare gloved fingers (frame_0000228, frame_0003926, frame_0005163). No articulated instrument appears at all in that window.

### Specific choreography is fabricated

"Initially pulling it downwards and to the right, then releasing it, and finally re-grasping and pulling it to the left" (36:13–36:58) describes frames that contain no instrument (frame_0066373).

### All five "DATA MISSING" labels are wrong

Frames exist in every one of those ranges and most are clear, well-exposed surgical video.

| Range labelled missing | Reality |
|---|---|
| 37:00–37:47 | 14 usable frames (frame_0066702, frame_0067099) |
| 70:59–71:47 | 14 frames (frame_0128452) |
| 73:10–73:58 | ~13 frames (frame_0132336) |
| 86:50–87:30 | 15 frames (frame_0157335) |
| 90:40–92:29 | ~28 frames, blurred but present |

The cause is in `is_incomplete()`: it flags a batch as missing when the *summary text* looks truncated, and never checks whether frames exist. It reports blindness that is not there.

### Two segments are near-verbatim duplicates

40:10–66:12 and 66:24–67:08 tell the same story twice in almost identical words.

---

## B.6 What is missing from the transcript

**Human hands, repeatedly.** Fingers dominate the first six minutes and reappear at 17:36 and 67:14, where frame_0121017 shows gloved fingers, a purple vessel loop or catheter, and a grey specimen-bag-like surface. The transcript calls that moment "a grasper manipulating tissue".

**The scope leaving the body — twice.** frame_0012142 (06:44) and frame_0160625 (89:20) show the operating-room environment and a hand holding a labelled object. The transcript narrates continuous intra-abdominal work through both.

**The ligature.** A glistening strand across the base of the mass (frame_0056189), plus the endoloop pusher assembly — arguably the key surgical manoeuvre in that stretch, described instead as clip application.

**Trocars and cannulas** appear repeatedly (frame_0118803, frame_0147300) and are never mentioned, nor is the large-bore cylindrical device at 75:24–77:40.

**Genuine cautery evidence in the wrong place.** Black eschar is visible at frame_0119541 and frame_0124343, proving cautery was used at some point — but not during the three intervals where the transcript claims to see it happening.

**Suturing starts earlier and runs later** than the transcript's single 49-second window: from about 93:11 (frame_0167336) through at least 98:01 (frame_0176454).

**The operation has no visible conclusion.** No specimen extraction, no bagging, no port closure under vision appears anywhere — and the transcript does not flag that its record simply stops mid-procedure.

**Other unmentioned content:** a raw red dissection bed (frame_0143549), a loose black cylindrical object (frame_0040536), extensive clotted-blood fields (frame_0045090, frame_0045514), teal/green material with paired instrument shafts at 97:33 (frame_0175588), and a serrated alligator-type grasper (frame_0044607, frame_0068008).

---

## B.7 Segments too long or too vague for the evidence

### 40:10–66:12 — the worst offender

This 26-minute segment rests on **15 frames, 14 of which fall in the first 54 seconds** (40:10–41:04). Then a 24.9-minute gap containing zero frames, then one frame at 66:00. About **96% of the segment has no visual evidence in existence.**

The two ends do not even show the same scene: 40:10 is a probe on a pale globular organ (frame_0072834); 66:00 is a bloody dissection field with a trocar and fimbriated tissue (frame_0118803).

### 06:14–17:30

Same defect. 14 frames clustered at 06:14–06:54 and 17:06–17:19, with a 10.2-minute hole between. Eleven minutes of "a gloved hand manipulating the small intestine" rests on roughly 50 seconds of footage at each end.

### 79:20–86:50

Compresses 7.5 minutes into one sentence about an instrument pushing bowel aside, while the frames contain an ongoing raw dissection bed (frame_0143549), a trocar sleeve (frame_0147300), and continuous varied work.

### 27:10–30:04

Narrates "deploys a clip, then withdraws" over a nearly static three-minute scene where the same instrument sits essentially unchanged.

### 31:34–33:51

Claims active grasper work, but several frames within it contain no instrument at all (frame_0058003, frame_0060787).

### Root cause

This is structural, not linguistic. Frame extraction was scene-change-driven, so a quiet or unchanging stretch yields almost no frames. But the merge logic keys purely on the "(a)" continuation marker and welds batches into a single segment spanning the gap. The output then presents 54 seconds of evidence as a confident 26-minute clinical narrative, with nothing marking the difference.

---

# Recommendations

In order of value:

1. **Cap segment duration against actual frame coverage.** If a segment spans more wall-clock time than its frames can support, split it and emit an explicit "no frames captured between X and Y" line. This alone removes the 26-minute and 11-minute fabrications.

2. **Fix `is_incomplete()` to check frame existence**, not summary text length, so "DATA MISSING" means what it says.

3. **Remove the procedure name from the prompt.** The synthesis prompt tells the model this is a laparoscopic cholecystectomy. That single phrase is very likely why "gallbladder", "cystic duct" and "clip applier" appear throughout a video containing none of them — and the upstream batch summaries inherited the same framing. Ask for a procedure-agnostic description and see what the model produces unprompted. That would also be a far better test of whether the vision stage is working at all.

4. **Strip the "(a)/(b)/(c)" continuation markers before synthesis.** They leaked into the final prose verbatim.

5. **Assert that every input segment appears exactly once in the output.** This would have caught both dropped segments and the off-by-one timestamp shift automatically.

6. **Consider attaching a confidence or evidence-density figure to each segment** — frames per minute, say — so a reader can tell at a glance which passages are observation and which are interpolation.

---

# Appendix — files

| File | Role |
|---|---|
| `generate_transcript.py` | Pipeline script; four defects fixed |
| `combined_summary.json` | Upstream per-batch Gemini summaries, 79 batches |
| `merged_segments.json` | Intermediate merged segments, 50 entries |
| `surgical_transcript.md` | Final output, 13,496 characters |
| `/home/ubuntu/ekim_workspace/testing/GeminiTest/` | 1,173 source frames |
