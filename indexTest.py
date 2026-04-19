# -*- coding: utf-8 -*-
"""
smoke_query.py  (FAISS IDMap2 兼容版)
用法：
  python rag/smoke_query.py -q "Under what article can schedules be changed?" \
      --index_dir data/index --model BAAI/bge-base-en-v1.5 --top_k 5
"""
from __future__ import annotations
import argparse, json, struct, uuid
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

def uuid_to_int64(u: str) -> int:
    b = uuid.UUID(u).bytes[:8]
    return struct.unpack(">q", b)[0]

def load_store(p):
    with open(p, "r", encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]

def main(q: str, index_dir: str, model_name: str, top_k: int):
    index_dir = Path(index_dir)
    store_path = index_dir / "store.jsonl"
    index_path = index_dir / "faiss.index"

    store = load_store(store_path)
    if not store:
        raise RuntimeError(f"empty store: {store_path}")

    # 建立 label(id int64) -> 记录 的映射
    label2rec = { uuid_to_int64(r["id"]): r for r in store }

    index = faiss.read_index(str(index_path))
    model = SentenceTransformer(model_name)

    q_emb = model.encode([q], normalize_embeddings=True).astype("float32")
    D, I = index.search(q_emb, top_k)

    print("\n[Top Passages]")
    labels = I[0].tolist()
    scores = D[0].tolist()

    for rank, (lab, score) in enumerate(zip(labels, scores), 1):
        if lab == -1:
            continue  # 不足 k 时的占位
        rec = label2rec.get(lab)
        if rec is None:
            print(f"#{rank} (score={score:.3f}) — [WARN] label {lab} not found in store")
            continue
        cite = rec.get("hier_path") or f"Art.{rec.get('article_no','?')}"
        print(f"#{rank} (score={score:.3f}) — {cite}")
        txt = (rec.get("text","") or "").replace("\n", " ")
        print(txt[:400] + ("..." if len(txt) > 400 else ""))
        print("-"*80)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-q", "--question", required=True)
    ap.add_argument("--index_dir", default="data/index")
    ap.add_argument("--model", default="BAAI/bge-base-en-v1.5")
    ap.add_argument("--top_k", type=int, default=5)
    args = ap.parse_args()
    main(args.question, args.index_dir, args.model, args.top_k)
