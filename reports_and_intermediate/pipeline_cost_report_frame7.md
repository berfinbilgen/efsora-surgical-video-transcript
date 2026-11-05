# Pipeline Cost & Time Report — internal_frame7

Laparoscopic cholecystectomy video → timestamped operative transcript.

**Measured run:** 826 frames, spanning 08:52–51:19 of video (30 fps), no sampling gaps.
All figures below are **measured**, not estimated — taken from the `usage` field
returned by OpenRouter on every billed request, including retried attempts.

| | |
|---|---|
| Source frames | 826 |
| Frame span covered | 08:52 – 51:19 (30 fps) |
| Batch size | 15 frames, stride 15 (no overlap) |
| Batches | 56 |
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
| Batches processed | 56 |
| API calls | 59 (56 batches + 3 retries) |
| **Total cost** | **$0.02665** |
| **Cost per 15-frame batch** | **$0.000476** |
| Cost per frame | $0.0000323 |
| Mean API latency | 3.02 s per call |
| Latency range | 1.45 s – 7.82 s |
| Total API time | 169 s |
| Rate-limit delay | 6 s between batches (336 s total) |
| **Wall-clock time** | **≈ 8.4 min** |

**Retries:** 3 of 59 calls (5%) — the rolling duplicate-detection window (checks the
last 3 accepted summaries, an improvement made for this run) caught one recycled
summary and forced a re-generation.

---

## Step 2 — Transcript synthesis (Qwen)

Batches are grouped into segments (max 4 batches / 5 min), timestamps are computed
in Python, and each segment is synthesized into operative-note prose.

| Metric | Value |
|---|---|
| Model | `qwen/qwen-2.5-7b-instruct` |
| Unit of work | 1 segment ≈ 4 batches ≈ 60 frames |
| Segments | 14 total — 14 narrated, 0 `[DATA MISSING]` (no sampling gaps) |
| API calls | 32 (14 accepted + 18 rejected attempts) |
| **Total cost** | **$0.00541** |
| Cost per narrated segment | $0.000386 |
| **Cost per 15-frame batch** | **$0.0000966** |
| Tokens | 33,274 in / 4,658 out |
| Mean API latency | 3.66 s per call |
| Total API time | 117 s |
| Rate-limit delay | ~4 s between calls (≈184 s total) |
| **Wall-clock time** | **≈ 5.0 min** |

**Retries:** 18 of 32 calls (56%) were rejected and retried. Higher than the
internal_frame5 run (44%) — one segment (9) needed 12 attempts to satisfy both the
hedge-preservation and minimum-length validators simultaneously, which drove the
retry count up. Retry cost is already included in every figure above.

---

## Combined totals

| Metric | Value |
|---|---|
| **Total cost, 826 frames** | **$0.0321** |
| **Total wall-clock time** | **≈ 13.4 min** |
| **Cost per 15-frame batch (both steps)** | **$0.000572** |
| Cost per frame | $0.0000388 |

Split: Gemini captioning is **83%** of cost, Qwen synthesis **17%**.

---

## Scaling to other frame counts

Multiply by the per-batch figure. One batch = 15 frames.

```
batches   = ceil(frames / 15)
cost      = batches × $0.000572
```

| Frames | Batches | Gemini | Qwen | **Total cost** |
|---|---|---|---|---|
| 150 | 10 | $0.0048 | $0.0010 | **$0.0057** |
| 300 | 20 | $0.0095 | $0.0019 | **$0.0114** |
| 826 | 56 | $0.0267 | $0.0054 | **$0.0320** |
| 1,000 | 67 | $0.0319 | $0.0065 | **$0.0383** |
| 5,000 | 334 | $0.1590 | $0.0323 | **$0.1910** |
| 10,000 | 667 | $0.3175 | $0.0644 | **$0.3815** |

### Caveats on scaling

- **This run's per-batch cost is ~9% higher than the internal_frame5 run**
  ($0.000572 vs $0.000524), almost entirely from the Qwen step ($0.0000966 vs
  $0.000063/batch) — driven by the higher retry rate on hedge-preservation.
  Actual cost for a new video will vary with how often its source summaries
  hedge and how thin the source text is.
- **Wall-clock is still dominated by rate-limit delays, not the API.** Of ~13.4
  min, only ~4.8 min was actual API time.
- **This video had zero sampling gaps**, unlike internal_frame5 (which lost 28.6
  min to one). Frame7's cost/time figures are not discounted for any missing
  coverage.
