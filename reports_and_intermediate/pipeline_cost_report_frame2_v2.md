# Pipeline Cost & Time Report — frame2_v2

Laparoscopic cholecystectomy video → timestamped operative transcript.

**Measured run** — all figures are measured, not estimated, taken from the `usage` field returned by OpenRouter on every billed request, including retried attempts.

| | |
|---|---|
| Source frames | 1174 |
| Batch size | 15 frames, stride 15 |
| Batches | 81 |
| Provider | OpenRouter |
| Video fps | 30 |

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

| Metric | Value |
|---|---|
| Model | `google/gemini-2.5-flash-lite` |
| Unit of work | 1 batch = 15 frames |
| Batches processed | 81/81 |
| API calls | 88 |
| **Total cost** | **$0.03860** |
| **Cost per 15-frame batch** | **$0.000477** |
| Cost per frame | $0.0000329 |
| Mean API latency | 2.65 s per call |
| Rate-limit delay | 6 s between batches |
| **Wall-clock time** | **≈ 11.7 min** |

---

## Step 2 — Transcript synthesis (Qwen)

| Metric | Value |
|---|---|
| Model | `meta-llama/llama-3.3-70b-instruct` |
| Unit of work | 1 segment ≈ 4 batches |
| Segments | 26 total — 23 narrated |
| API calls | 30 |
| **Total cost** | **$0.01188** |
| **Cost per 15-frame batch** | **$0.0001466** |
| Tokens | 37,724 in / 8,756 out |
| Rate-limit delay | 4 s between calls |
| **Wall-clock time** | **≈ 9.6 min** |

---

## Combined totals

| Metric | Value |
|---|---|
| **Total cost, 1174 frames** | **$0.05048** |
| **Total wall-clock time** | **≈ 21.3 min** |
| **Cost per 15-frame batch (both steps)** | **$0.000623** |
| Cost per frame | $0.0000430 |

Split: Gemini captioning is **76%** of cost, Qwen synthesis **24%**.

---

## Scaling to other frame counts

Multiply by the per-batch figure. One batch = 15 frames.

```
batches   = ceil(frames / batch_size)
cost      = batches × $0.000623
```

| Frames | Batches | Gemini | Qwen | **Total cost** |
|---|---|---|---|---|
| 150 | 10 | $0.0048 | $0.0015 | **$0.0062** |
| 300 | 20 | $0.0095 | $0.0029 | **$0.0125** |
| 1000 | 67 | $0.0319 | $0.0098 | **$0.0418** |
| 1174 | 79 | $0.0376 | $0.0116 | **$0.0492** |
| 5000 | 334 | $0.1592 | $0.0490 | **$0.2081** |
| 10000 | 667 | $0.3179 | $0.0978 | **$0.4157** |

### Notes

- Wall-clock is dominated by rate-limit delays, not the API itself.
- Cost per batch is stable across runs; time per batch is not (provider latency varies with load).
- Retry cost from the validators (hedge-preservation, duplicate rejection, leakage checks) is already included in every figure above.
