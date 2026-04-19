from transformers import AutoTokenizer, AutoModelForCausalLM

model_path = r"C:\Users\10107\Desktop\unionLLM\union-ai-assistant-poc\modelRaw"

print("🔍 Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_path)
print("✅ Tokenizer loaded:", len(tokenizer), "tokens")

print("🔍 Loading model (this may take a minute)...")
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    device_map="auto",        # 自动把模型放进GPU
    torch_dtype="auto",       # 自动匹配精度 (FP16/BF16)
)
print("✅ Model loaded successfully!")

# Quick generation test
prompt = "Explain what a collective agreement is in one sentence."
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=50)
print("🗣️ Model output:\n", tokenizer.decode(outputs[0], skip_special_tokens=True))
