import pandas as pd
import json

# 两个文件路径
files = [
    "data/Part1.xlsx",
    "data/part2.xlsx"
]

data = []
for file in files:
    df = pd.read_excel(file)
    df.columns = [c.strip().lower() for c in df.columns]

    for _, row in df.iterrows():
        q = str(row.get("question", "")).strip()
        ex = str(row.get("excerpts", "")).strip()
        ins = str(row.get("instruction", "")).strip()
        ans = str(row.get("answer", "")).strip()

        # 构造 instruction-tuning 格式
        input_text = f"Question:\n{q}\n\nExcerpts:\n{ex}\n\nInstruction:\n{ins}"
        output_text = ans

        data.append({
            "input": input_text,
            "output": output_text,
            "type": str(row.get("type(a/b)", "A")).upper()
        })

# 导出为 JSONL
with open("trainingData.jsonl", "w", encoding="utf-8") as f:
    for item in data:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print(f"✅ Saved {len(data)} samples to union_finetune.jsonl")
