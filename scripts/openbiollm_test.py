from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

MODEL_NAME = "aaditya/Llama3-OpenBioLLM-8B"

print("Model indiriliyor, bu biraz sürebilir (~16GB)...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    device_map="auto"
)

print("Model yüklendi.")

prompt = "Summarize the following surgical observation in one clear sentence: A grasper is retracting the small intestine to expose the surgical field."
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    output = model.generate(**inputs, max_new_tokens=100)

print(tokenizer.decode(output[0], skip_special_tokens=True))