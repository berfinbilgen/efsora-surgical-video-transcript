import json
import re
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# ============ AYARLAR ============
FPS = 30
JSON_PATH = "combined_summary.json"
INTERMEDIATE_JSON = "merged_segments.json"
OUTPUT_TRANSCRIPT = "surgical_transcript.md"
MODEL_NAME = "aaditya/Llama3-OpenBioLLM-8B"
# ==================================


def frame_num_from_filename(fname):
    match = re.search(r'(\d+)', fname)
    return int(match.group(1)) if match else None


def seconds_to_mmss(seconds):
    m = int(seconds // 60)
    s = int(seconds % 60)
    return f"{m:02d}:{s:02d}"


def is_incomplete(summary, cost):
    if summary is None:
        return True
    if cost is not None and cost == 0.0:
        return True
    if len(summary.strip()) < 40:
        return True
    if not summary.strip().endswith((".", "!", "?")):
        return True
    return False


def continues_previous(summary):
    # Batch özetlerinde "(a)" = continues, "(b)" = transitions, "(c)" = different phase
    return bool(re.search(r'\(a\)', summary))


# ---------- ADIM 1: JSON'u oku, eksik batch'leri işaretle, zaman damgalarını hesapla ----------

with open(JSON_PATH) as f:
    data = json.load(f)

batches = data["batches"]

incomplete_batches = []
for b in batches:
    b["incomplete"] = is_incomplete(b.get("summary"), b.get("cost_usd"))
    if b["incomplete"]:
        incomplete_batches.append(b["batch"])

    start_frame_num = frame_num_from_filename(b["start_frame"])
    end_frame_num = frame_num_from_filename(b["end_frame"])
    b["start_time"] = seconds_to_mmss(start_frame_num / FPS)
    b["end_time"] = seconds_to_mmss(end_frame_num / FPS)

print(f"Eksik/yarım görünen batch'ler: {incomplete_batches}")
print(f"Toplam {len(batches)} batch, {len(incomplete_batches)} tanesi eksik.\n")


# ---------- ADIM 2: Ardışık "aynı işlem devam ediyor" batch'lerini birleştir ----------

merged_segments = []
current_segment = None

for b in batches:
    if b["incomplete"]:
        # Eksik batch'i ayrı, işaretli bir segment olarak ekle
        if current_segment:
            merged_segments.append(current_segment)
            current_segment = None
        merged_segments.append({
            "start_time": b["start_time"],
            "end_time": b["end_time"],
            "summary": None,
            "incomplete": True
        })
        continue

    if current_segment is None:
        current_segment = {
            "start_time": b["start_time"],
            "end_time": b["end_time"],
            "summary": b["summary"],
            "incomplete": False
        }
    elif continues_previous(b["summary"]):
        # Önceki segmentin devamı -> sadece bitiş zamanını güncelle, özeti son haliyle değiştir
        current_segment["end_time"] = b["end_time"]
        current_segment["summary"] = b["summary"]
    else:
        # Yeni bir aşama/geçiş -> önceki segmenti kapat, yenisini başlat
        merged_segments.append(current_segment)
        current_segment = {
            "start_time": b["start_time"],
            "end_time": b["end_time"],
            "summary": b["summary"],
            "incomplete": False
        }

if current_segment:
    merged_segments.append(current_segment)

print(f"{len(batches)} batch -> {len(merged_segments)} segmente birleştirildi.\n")

with open(INTERMEDIATE_JSON, "w") as f:
    json.dump(merged_segments, f, indent=2)


# ---------- ADIM 3: OpenBioLLM'e ver, tutarlı bir transkript sentezlet ----------

print("OpenBioLLM yükleniyor...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    device_map="auto"
)
print("Model yüklendi.\n")

# Segmentleri modele verilecek düz metin haline getir
segment_lines = []
for seg in merged_segments:
    if seg["incomplete"]:
        segment_lines.append(f"[{seg['start_time']} - {seg['end_time']}] (DATA MISSING for this interval)")
    else:
        segment_lines.append(f"[{seg['start_time']} - {seg['end_time']}] {seg['summary']}")

segments_text = "\n".join(segment_lines)

synthesis_prompt = f'''You are given a chronological list of timestamped observations from a laparoscopic (manual, non-robotic) cholecystectomy (gallbladder removal surgery). Each line covers a time range and describes what was observed during that interval, based on automated video analysis. Some intervals are marked as "DATA MISSING" where no reliable observation was captured.

Your task: Write a single, coherent, chronological operative summary/transcript of this surgery, in professional clinical language, using the timestamp ranges (e.g. "00:00-02:15: ..."). Merge redundant or repetitive descriptions into natural flowing text. Preserve uncertainty where the source says "possibly" or "likely" rather than stating things as fact. For intervals marked as DATA MISSING, note in the transcript that the record is incomplete for that time range rather than guessing what happened. Do not invent surgical details that are not present in the observations below.

Observations:
{segments_text}

Write the final transcript now:'''

# transformers 4.36'da bu tokenizer için chat_template tanımlı değil (ChatML'e düşüyor),
# bu yüzden Llama-3 instruct formatını elle kuruyoruz
system_msg = "You are an expert medical scribe specializing in operative reports for laparoscopic surgery."
llama3_prompt = (
    "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
    f"{system_msg}<|eot_id|>"
    "<|start_header_id|>user<|end_header_id|>\n\n"
    f"{synthesis_prompt}<|eot_id|>"
    "<|start_header_id|>assistant<|end_header_id|>\n\n"
)

input_ids = tokenizer(
    llama3_prompt, return_tensors="pt", add_special_tokens=False
).input_ids.to(model.device)

print(f"Prompt uzunluğu: {input_ids.shape[1]} token. Transkript üretiliyor...")

terminators = {
    tokenizer.eos_token_id,
    tokenizer.convert_tokens_to_ids("<|eot_id|>"),
}

# GPU'yu başka bir işlem (train.py) paylaştığı için model.generate'in tüm prompt
# üzerinde tek seferde hesapladığı ~2GB'lık fp32 logits tensöründen kaçınıyoruz:
# prompt'u parça parça prefill edip token token greedy üretim yapıyoruz.
PREFILL_CHUNK = 512
MAX_NEW_TOKENS = 4096  # prompt ~3.8k token + 4k üretim, 8k bağlam sınırına sığıyor

with torch.no_grad():
    past = None
    for i in range(0, input_ids.shape[1], PREFILL_CHUNK):
        out = model(
            input_ids=input_ids[:, i:i + PREFILL_CHUNK],
            past_key_values=past,
            use_cache=True,
        )
        past = out.past_key_values

    generated = []
    next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    for _ in range(MAX_NEW_TOKENS):
        if next_tok.item() in terminators:
            break
        generated.append(next_tok.item())
        out = model(input_ids=next_tok, past_key_values=past, use_cache=True)
        past = out.past_key_values
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

transcript = tokenizer.decode(generated, skip_special_tokens=True).strip()

with open(OUTPUT_TRANSCRIPT, "w") as f:
    f.write("# Surgical Transcript — Laparoscopic Cholecystectomy\n\n")
    f.write(transcript + "\n")

print(f"\nTranskript {OUTPUT_TRANSCRIPT} dosyasına yazıldı ({len(transcript)} karakter).")