import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    TrainerCallback
)
from peft import LoraConfig, get_peft_model

###############################################################################
# 0. 路径配置 ——— 修改成你自己的本地路径
###############################################################################
MODEL_PATH = r"C:\Users\10107\Desktop\unionLLM\union-ai-assistant-poc\modelRaw"
DATA_PATH = r"C:\Users\10107\Desktop\unionLLM\union-ai-assistant-poc\data\trainingData.jsonl"
OUTPUT_DIR = r"C:\Users\10107\Desktop\unionLLM\union-ai-assistant-poc\union-lora-output"
FINAL_ADAPTER_DIR = r"C:\Users\10107\Desktop\unionLLM\union-ai-assistant-poc\union-lora-final"

###############################################################################
# 1. 加载 tokenizer
###############################################################################
print("🔹 Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

# Llama 系列通常没有显式 pad_token，需要手动指定
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id

print(f"✅ Tokenizer loaded. Vocab size = {len(tokenizer)}")


###############################################################################
# 2. 准备 4-bit 量化配置 (QLoRA风格)
###############################################################################
print("🔹 Preparing BitsAndBytes 4-bit config...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,                       # 以4bit量化加载
    bnb_4bit_quant_type="nf4",               # QLoRA 推荐的 nf4 量化
    bnb_4bit_compute_dtype=torch.bfloat16,   # 4090 支持 bf16，数值稳定性好
    bnb_4bit_use_double_quant=True
)
print("✅ BitsAndBytes config ready.")


###############################################################################
# 3. 加载基础LLM并量化到4bit
###############################################################################
print("🔹 Loading base model in 4-bit...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    quantization_config=bnb_config,
    trust_remote_code=False
)
print("✅ Base model loaded in 4-bit.")

# 重要：有时候Llama的pad_token还没真正绑定到lm_head，强行再确认一下
model.config.pad_token_id = tokenizer.pad_token_id
model.config.eos_token_id = tokenizer.eos_token_id


###############################################################################
# 4. 注入 LoRA 适配层
###############################################################################
print("🔹 Attaching LoRA adapters...")

lora_config = LoraConfig(
    r=8,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)

print("✅ LoRA adapters attached.")
print("Trainable parameters after LoRA injection:")
model.print_trainable_parameters()


###############################################################################
# 5. 加载数据集 (你的 trainingData.jsonl)
#    假设每行是 {"input": "...", "output": "..."}
###############################################################################
print("🔹 Loading dataset...")
dataset = load_dataset(
    "json",
    data_files=DATA_PATH,
    split="train"
)
print(f"✅ Dataset loaded. {len(dataset)} samples.")


###############################################################################
# 6. Tokenize：把 input -> prompt / output -> target
#    我们做的是监督式微调(SFT)：模型学会“看到问题→给答案”
#    我们把 input 和 output 拼成一条指令式样本，让模型直接学 output
###############################################################################
def format_example(example):
    """
    把一条样本整理成单一文本。
    我们推荐给 Llama-Instruct 的风格是明确角色，
    这样微调后模型保持“工会助手”的口吻。

    你可以按需要改成更正式/更合规的模板，比如加引用说明。
    """
    user_part = example["input"].strip()
    answer_part = example["output"].strip()

    # 典型指令微调格式（简洁版）：
    prompt = (
        f"<|user|>\n{user_part}\n"
        f"<|assistant|>\n{answer_part}"
    )

    return {"text": prompt}


print("🔹 Formatting dataset into prompt style...")
dataset = dataset.map(format_example)

# 现在我们用 tokenizer 把 "text" 编码成模型监督信号
def tokenize_fn(batch):
    # 我们让模型学习整段，包括assistant部分
    # 注意：这属于“整个prompt+answer都当作label”
    # 如果你想遮住user部分不计loss，可以之后加labels mask，这里先走简单版本
    out = tokenizer(
        batch["text"],
        truncation=True,
        max_length=2048,
        padding="max_length"  # Trainer 需要 batch 同长，显存会更稳但更慢
    )
    # labels = input_ids (语言模型目标是下一个token预测)
    out["labels"] = out["input_ids"].copy()
    return out

print("🔹 Tokenizing dataset ...")
dataset = dataset.map(
    tokenize_fn,
    batched=True,
    remove_columns=dataset.column_names  # 只保留模型要吃的tensor字段
)
print("✅ Tokenization done.")

# datasets的map之后是 ArrowDataset，Trainer可直接用


###############################################################################
# 7. TrainingArguments: 训练超参
#    - per_device_train_batch_size=1 配合 gradient_accumulation_steps=8
#      等价于“有效 batch size ~= 8”
#    - bf16=True 让你的4090用bfloat16算注意力
###############################################################################
print("🔹 Setting up training arguments...")
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    num_train_epochs=3,
    bf16=True,
    logging_steps=5,
    save_steps=50,
    save_total_limit=2,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    report_to="none",
)

print("✅ Training arguments ready.")

class StepLossPrinterCallback(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        if state.log_history and "loss" in state.log_history[-1]:
            current_loss = state.log_history[-1]["loss"]
            print(f"[Step {state.global_step}] loss={current_loss:.4f}")
        return control

###############################################################################
# 8. Trainer: HuggingFace通用Trainer
###############################################################################
print("🔹 Initializing Trainer...")
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    callbacks=[StepLossPrinterCallback()],
)
print("✅ Trainer initialized.")


###############################################################################
# 9. Train
###############################################################################
print("🚀 Starting training ...")
trainer.train()
print("✅ Training finished.")


###############################################################################
# 🔟 保存 LoRA adapter
#    注意：我们不保存整个基础模型（那是Meta的权重），
#    只保存LoRA增量，这就是你分发/部署的adapter
###############################################################################
print(f"💾 Saving LoRA adapter to: {FINAL_ADAPTER_DIR}")
model.save_pretrained(FINAL_ADAPTER_DIR)
print("🎉 Done. LoRA adapter saved!")
