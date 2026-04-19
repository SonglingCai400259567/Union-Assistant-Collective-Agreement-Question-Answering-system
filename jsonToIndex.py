# -*- coding: utf-8 -*-
"""
build_index.py  (chunk-aware)
从 JSONL 构建 FAISS 向量索引（IndexIDMap2，可删/增量），并在索引前对过长文本做切块：
- 适配 2000–3000 字左右的 text（可配：--max-chars --overlap-chars）
- 优先按自然边界切分（段落/换行/句号/分号），并保留一定重叠，避免断句丢信息
- 为每个切片生成稳定子 ID：uuid5(parent_id + '#chunk{i}')

输出：
  data/index/
    ├── faiss.index
    ├── store.jsonl        # 每条（含切片）完整记录
    ├── positions.jsonl    # 邻域扩展/追溯所需的轻量位置信息
    └── meta.json

用法：
  python rag/build_index.py \
      --jsonl data/interim/union_ca.jsonl \
      --index_dir data/index \
      --model BAAI/bge-small-en-v1.5 \
      --max-chars 2800 --overlap-chars 300
"""
from __future__ import annotations
import argparse, json, struct, uuid, re
from pathlib import Path
from typing import Dict, List, Tuple

import faiss
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

# ---------- utils ----------

def uuid_to_int64(u: str) -> int:
    b = uuid.UUID(u).bytes[:8]
    return struct.unpack(">q", b)[0]

def load_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                yield json.loads(s)

def make_child_uuid(parent_id: str, chunk_idx: int) -> str:
    name = f"{parent_id}#chunk{chunk_idx}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, name))

# ---------- chunking ----------

_BREAK_CANDIDATES = [
    r"\n\n",    # 空行/段落
    r"\n",      # 换行
    r"。",      # 中文句号
    r"；",      # 中文分号
    r"\.",      # 英文句号
    r";",       # 英文分号
]

def smart_split(text: str, max_chars: int, overlap: int) -> List[Tuple[int, int]]:
    """
    把文本按“更自然”的边界切分为若干 [start, end) 片段区间，并加入重叠。
    返回：[(s, e), ...] 供后续切片使用。
    """
    n = len(text)
    if n <= max_chars:
        return [(0, n)]

    # 预先找出所有潜在断点
    breaks = set([0, n])
    for pat in _BREAK_CANDIDATES:
        for m in re.finditer(pat, text):
            breaks.add(m.end())  # 在边界后断开更顺滑
    sorted_breaks = sorted(breaks)

    # 线性走窗：尽量选 <= max_chars 的最远断点；找不到就硬切
    spans = []
    s = 0
    while s < n:
        target = min(s + max_chars, n)
        # 找到 <= target 的最近断点（优先自然断点）
        candidate = None
        # 二分 or 线性回退
        # 这里简单线性回退（断点密度足够，不会卡）
        for b in reversed(sorted_breaks):
            if s < b <= target:
                candidate = b
                break
        e = candidate if candidate is not None else target
        spans.append((s, e))
        if e >= n:
            break
        # 加重叠
        s = max(0, e - overlap)
    # 去重/规范
    norm = []
    last = (-1, -1)
    for s, e in spans:
        if not norm or s >= norm[-1][1]:
            norm.append((s, e))
        else:
            # 防止重叠过多造成倒退
            s2 = norm[-1][1]
            if s2 < e:
                norm.append((s2, e))
    return norm

def build_chunks(rec: Dict, max_chars: int, overlap: int) -> List[Dict]:
    """
    对单条记录进行切片，返回切片后的记录列表。
    每个切片拥有新的 child_id，并携带 parent_id/chunk_index/total。
    其余元数据（part/article/...）原样继承。
    """
    text = rec.get("text", "") or ""
    spans = smart_split(text, max_chars=max_chars, overlap=overlap)
    if len(spans) == 1:
        # 不切片：也规范化下 chunk 字段
        out = dict(rec)
        out["parent_id"] = rec["id"]
        out["chunk_index"] = 0
        out["chunk_total"] = 1
        return [out]

    childs = []
    total = len(spans)
    for i, (s, e) in enumerate(spans):
        child = dict(rec)
        child_text = text[s:e]
        child_id = make_child_uuid(rec["id"], i)
        child["id"] = child_id
        child["text"] = child_text
        child["parent_id"] = rec["id"]
        child["chunk_index"] = i
        child["chunk_total"] = total
        childs.append(child)
    return childs

# ---------- main ----------

def main(jsonl_path: str,
         index_dir: str,
         model_name: str,
         normalize: bool = True,
         batch: int = 128,
         max_chars: int = 2800,
         overlap_chars: int = 300):
    """
    max_chars/overlap_chars：建议中文 2000–3000 字 + 200–400 重叠。
    若你的文本偏英文，可把 max_chars 再放大一点（≈ 3500–4500 字符）。
    """
    outdir = Path(index_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    # 1) 读取与切片
    base_docs = list(load_jsonl(jsonl_path))
    if not base_docs:
        raise RuntimeError(f"No records in {jsonl_path}")

    docs: List[Dict] = []
    for rec in base_docs:
        chunks = build_chunks(rec, max_chars=max_chars, overlap=overlap_chars)
        docs.extend(chunks)

    print(f"[INFO] base_records={len(base_docs)}  after_chunking={len(docs)}  "
          f"(model={model_name}, max_chars={max_chars}, overlap={overlap_chars})")

    texts = [d["text"] for d in docs]

    # 2) 嵌入
    model = SentenceTransformer(model_name)
    embs = model.encode(
        texts,
        batch_size=batch,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=normalize
    ).astype("float32")

    dim = embs.shape[1]
    base = faiss.IndexFlatIP(dim)  # 归一化后 IP 等于 cos 相似度
    index = faiss.IndexIDMap2(base)

    ids = np.array([uuid_to_int64(d["id"]) for d in docs], dtype="int64")
    index.add_with_ids(embs, ids)

    # 3) 写索引与存储
    faiss.write_index(index, str(outdir / "faiss.index"))
    print(f"[OK] wrote {outdir/'faiss.index'}  (dim={dim}, n={index.ntotal})")

    # store.jsonl：写入切片后的每条记录（含 parent/chunk 信息）
    with (outdir / "store.jsonl").open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"[OK] wrote {outdir/'store.jsonl'}")

    # positions.jsonl：轻量位置信息（保留原有字段 + chunk 标识）
    with (outdir / "positions.jsonl").open("w", encoding="utf-8") as f:
        for d in docs:
            pos = {
                "id": d["id"],
                "parent_id": d.get("parent_id", d["id"]),
                "chunk_index": d.get("chunk_index", 0),
                "chunk_total": d.get("chunk_total", 1),
                "group_key": d.get("group_key"),
                "row_index": d.get("row_index"),
                "global_rank": d.get("global_rank"),
            }
            f.write(json.dumps(pos, ensure_ascii=False) + "\n")
    print(f"[OK] wrote {outdir/'positions.jsonl'}")

    # meta
    meta = {
        "model": model_name,
        "normalized": normalize,
        "count_after_chunk": len(docs),
        "dim": dim,
        "max_chars": max_chars,
        "overlap_chars": overlap_chars,
    }
    with (outdir / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[OK] wrote {outdir/'meta.json'}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--index_dir", default="data/index")
    ap.add_argument("--model", default="BAAI/bge-large-en-v1.5",
                    help="建议：BAAI/bge-small-en-v1.5 或 intfloat/e5-base-v2")
    ap.add_argument("--no-normalize", action="store_true")
    ap.add_argument("--batch", type=int, default=128)
    # 关键：适配 2000–3000 字左右文本
    ap.add_argument("--max-chars", type=int, default=2800,
                    help="单切片最大字符数（中文 2000–3000 推荐）")
    ap.add_argument("--overlap-chars", type=int, default=300,
                    help="相邻切片重叠字符数（200–400 推荐）")
    args = ap.parse_args()

    main(args.jsonl, args.index_dir, args.model,
         normalize=not args.no_normalize,
         batch=args.batch,
         max_chars=args.max_chars,
         overlap_chars=args.overlap_chars)
