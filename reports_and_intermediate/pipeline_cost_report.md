# Pipeline Cost & Time Report

Laparoscopic cholecystectomy video → timestamped operative transcript.

**Measured run:** 593 frames, 60 min 41 s of video, 30 fps.
All figures below are **measured**, not estimated — taken from the `usage` field
returned by OpenRouter on every billed request, including retried attempts.

| | |
|---|---|
| Source frames | 593 |
| Video duration | 60:41 (30 fps) |
| Batch size | 15 frames, stride 15 (no overlap) |
| Batches | 40 |
| Provider | OpenRouter |
| Date measured | 2026-08-06 |

---

## Step 0 — Frame classification

<!-- TO BE FILLED IN -->

| Metric | Value |
|---|---|
| Model | |
| Unit of work | |
| Total time | |
| Total cost | |
| **Cost per 15-frame batch** | |
| Cost per frame | |

_Notes:_

---

## Step 1 — Per-batch captioning (Gemini)

Each batch of 15 consecutive frames is sent as a single multi-image request.
From batch 2 onward the previous batch's summary is passed as context.

| Metric | Value |
|---|---|
| Model | `google/gemini-2.5-flash-lite` |
| Unit of work | 1 batch = 15 frames |
| Batches processed | 40 |
| API calls | 49 (40 batches + 9 retries) |
| **Total cost** | **$0.01845** |
| **Cost per 15-frame batch** | **$0.000461** |
| Cost per frame | $0.0000311 |
| Mean API latency | 3.70 s per call |
| Latency range | 1.79 s – 16.77 s |
| Total API time | 148 s |
| Rate-limit delay | 6 s between batches (240 s total) |
| **Wall-clock time** | **≈ 6.5 min** |

**Retries:** 9 of 49 calls (18%) were retries, driven by the near-duplicate guard
rejecting summaries that parroted the previous batch's text.

---

## Step 2 — Transcript synthesis (Qwen)

Batches are grouped into segments (max 4 batches / 5 min), timestamps are computed
in Python, and each segment is synthesized into operative-note prose.

| Metric | Value |
|---|---|
| Model | `qwen/qwen-2.5-7b-instruct` |
| Unit of work | 1 segment ≈ 4 batches ≈ 60 frames |
| Segments | 12 total — 10 narrated, 2 `[DATA MISSING]` (no API call) |
| API calls | 18 (10 accepted + 8 rejected attempts) |
| **Total cost** | **$0.00252** |
| Cost per narrated segment | $0.000252 |
| **Cost per 15-frame batch** | **$0.000063** |
| Tokens | 18,094 in / 2,525 out |
| Mean API latency | 3.23 s per call |
| Total API time | 58 s |
| Rate-limit delay | 4 s between calls (≈120 s total) |
| **Wall-clock time** | **≈ 3.0 min** |

**Retries:** 8 of 18 calls (44%) were rejected and retried — mostly the
hedge-preservation and source-grounding validators. Retry cost is already included
in every figure above. Per-segment cost ranged $0.000115 (first attempt accepted)
to $0.000602 (4 attempts).

---

## Combined totals

| Metric | Value |
|---|---|
| **Total cost, 593 frames** | **$0.0210** |
| **Total wall-clock time** | **≈ 9.5 min** |
| **Cost per 15-frame batch (both steps)** | **$0.000524** |
| Cost per frame | $0.0000354 |
| Cost per minute of video | $0.000346 |

Split: Gemini captioning is **88%** of cost, Qwen synthesis **12%**.

---

## Scaling to other frame counts

Multiply by the per-batch figure. One batch = 15 frames.

```
batches   = ceil(frames / 15)
cost      = batches × $0.000524
```

| Frames | Batches | Gemini | Qwen | **Total cost** | Wall-clock |
|---|---|---|---|---|---|
| 150 | 10 | $0.0046 | $0.0006 | **$0.005** | ≈ 2.5 min |
| 300 | 20 | $0.0092 | $0.0013 | **$0.011** | ≈ 5 min |
| 593 | 40 | $0.0184 | $0.0025 | **$0.021** | ≈ 9.5 min |
| 1,000 | 67 | $0.0309 | $0.0042 | **$0.035** | ≈ 16 min |
| 5,000 | 334 | $0.1540 | $0.0210 | **$0.175** | ≈ 80 min |
| 10,000 | 667 | $0.3075 | $0.0420 | **$0.350** | ≈ 160 min |

### Caveats on scaling

- **Wall-clock is dominated by the rate-limit delays, not the API.** Of the ~9.5
  min measured, only ~3.4 min was actual API time; the other ~6 min was the
  fixed 6 s / 4 s sleeps. Lowering `--delay` shortens runs roughly linearly until
  the provider rate-limits.
- **Cost per batch is stable; time per batch is not.** Gemini latency varied 1.8–16.8 s
  per call depending on provider load.
- **Retry rate drives real cost.** These figures embed an 18% (Gemini) and 44% (Qwen)
  retry rate from the quality validators. Looser validation would cost less and
  produce worse output.
- **Image size matters for Gemini, not Qwen.** Frames are downscaled to 768 px on
  the long edge before upload. Sending originals raises Gemini cost and latency
  substantially; Qwen sees only text, so its cost scales with batch count, not
  image size.
- Qwen cost per batch assumes the same grouping (≈4 batches per segment). Segments
  covering more batches spread the per-segment cost further.
