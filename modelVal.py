from llama_cpp import Llama

llm = Llama(model_path="models/Meta-Llama-3-8B-Instruct-Q6_K.gguf", n_gpu_layers=200, n_ctx=8192)
out = llm.create_completion(prompt="Hello! What are you?", max_tokens=128)
print(out["choices"][0]["text"])
