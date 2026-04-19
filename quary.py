# -*- coding: utf-8 -*-
"""
query.py — RAG 检索 + 扩展 + 拼接 + 生成（可选）

功能：
1) 向量检索（FAISS）
2) stitch 合并：
   - 同 (doc_id/part/article_no/clause_no/idx_in_article) 的被分页片段
   - 同 parent_id 的相邻 chunk（基于 build_index.py 的切片）
3) 兄弟扩展（parent-scope = article | article_clause）
4) 相邻扩展（global_rank）
5) MMR 去冗余重排
6) Token 预算打包
7) 调 Llama（可选），或仅打印上下文与引用

依赖：
  pip install sentence-transformers faiss-cpu numpy llama-cpp-python (可选)
"""

from __future__ import annotations
import argparse, json, struct, uuid, math, os, textwrap
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

import argparse

# ============================ 基础工具 ============================

DEFAULTS = dict(
    index_dir="data/unionIndex",
    embed_model="BAAI/bge-large-en-v1.5",
    top_k=12,
    sibling_k=1,
    adjacent_k=0,
    stitch_idx=True,
    stitch_chunks_window=1,
    final_k=10,
    mmr_lambda=0.9,
    context_budget=7000,
    segment_max_tokens=1200,
    llama_model_path="models/Meta-Llama-3-8B-Instruct-Q6_K.gguf",
    answer_tokens=512,
    temperature=0.2,
)

def uuid_to_int64(u: str) -> int:
    b = uuid.UUID(u).bytes[:8]
    return struct.unpack(">q", b)[0]

def load_jsonl(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]

def approx_tokens(s: str) -> int:
    # 粗略估计：英文/混合文本 ~4 chars ≈ 1 token
    if not s:
        return 1
    return max(1, len(s) // 4)

def truncate_text_to_tokens(s: str, max_tokens: int) -> str:
    if max_tokens <= 0:
        return ""
    # 反推字符数
    max_chars = max_tokens * 4
    if len(s) <= max_chars:
        return s
    return s[:max_chars]

# ============================ 检索阶段 ============================

def encode_query(q: str, embed_model: str) -> np.ndarray:
    model = SentenceTransformer(embed_model)
    emb = model.encode([q], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
    return emb, model

def faiss_search(index_path: Path, q_emb: np.ndarray, top_k: int) -> Tuple[List[int], List[float]]:
    index = faiss.read_index(str(index_path))
    D, I = index.search(q_emb, top_k)
    labels = [int(x) for x in I[0].tolist()]
    scores = [float(x) for x in D[0].tolist()]
    return labels, scores

# ============================ 数据索引结构 ============================

class Corpus:
    def __init__(self, index_dir: Path):
        self.index_dir = index_dir
        self.store = load_jsonl(index_dir / "store.jsonl")
        self.positions = load_jsonl(index_dir / "positions.jsonl")
        # id -> rec
        self.by_id: Dict[str, Dict] = {r["id"]: r for r in self.store}
        # label(int64) -> rec
        self.label2rec: Dict[int, Dict] = {uuid_to_int64(r["id"]): r for r in self.store}
        # id -> pos (含 parent_id/chunk_index 等)
        self.pos: Dict[str, Dict] = {p["id"]: p for p in self.positions}

        # 预构建 parent/group/global 索引
        self.group_index: Dict[str, List[str]] = {}   # group_key -> [ids by row_index]
        tmp_g: Dict[str, List[Tuple[int, str]]] = {}
        for r in self.store:
            gk = r.get("group_key")
            if not gk:
                continue
            tmp_g.setdefault(gk, []).append((int(r.get("row_index", 0)), r["id"]))
        for gk, arr in tmp_g.items():
            arr.sort(key=lambda x: x[0])
            self.group_index[gk] = [rid for _, rid in arr]

        # 全局顺序（按 global_rank）
        ordered = sorted([r for r in self.store if r.get("global_rank") is not None],
                         key=lambda x: int(x["global_rank"]))
        self.global_ids: List[str] = [r["id"] for r in ordered]
        self.global_pos: Dict[str, int] = {rid: i for i, rid in enumerate(self.global_ids)}

        # parent_id -> 按 chunk_index 排序的子列表
        tmp_p: Dict[str, List[Tuple[int, str]]] = {}
        for r in self.store:
            pid = r.get("parent_id", r["id"])
            cidx = int(r.get("chunk_index", 0))
            tmp_p.setdefault(pid, []).append((cidx, r["id"]))
        self.parent_chunks: Dict[str, List[str]] = {
            pid: [rid for _, rid in sorted(arr, key=lambda x: x[0])]
            for pid, arr in tmp_p.items()
        }

    def get_by_label(self, label: int) -> Optional[Dict]:
        return self.label2rec.get(label)

# ============================ STITCH 合并 ============================

def build_idx_stitch_key(rec: Dict) -> Tuple:
    # 合并 Excel 分页/截断产生的“同一 idx 段”
    return (
        rec.get("doc_id"),
        rec.get("part"),
        rec.get("article_no"),
        rec.get("clause_no"),
        rec.get("idx_in_article"),
    )

def stitch_same_idx(seed: Dict, corpus: Corpus) -> Dict:
    """把同 (doc_id, part, article_no, clause_no, idx_in_article) 的多段拼成一个完整段"""
    key = build_idx_stitch_key(seed)
    siblings = [r for r in corpus.store if build_idx_stitch_key(r) == key]
    # 先按 group_key + row_index 排一下，保证顺序
    def ordv(r):
        return (r.get("group_key", ""), int(r.get("row_index", 0)))
    siblings.sort(key=ordv)
    merged = dict(seed)
    merged["text"] = "\n\n".join([r.get("text", "") for r in siblings])
    merged["children_idx"] = [r["id"] for r in siblings]
    merged["merged_from_idx"] = len(siblings)
    return merged

def stitch_neighbor_chunks(seed: Dict, corpus: Corpus, window: int = 1) -> Dict:
    """
    把同 parent_id 的相邻 chunk 拼接起来：seed 左右各 window 个。
    window=0 表示只返回 seed 本身。
    """
    pid = seed.get("parent_id", seed["id"])
    chain = corpus.parent_chunks.get(pid, [seed["id"]])
    # 找到 seed 在 chain 中的位置
    try:
        i = chain.index(seed["id"])
    except ValueError:
        return seed

    start = max(0, i - window)
    end = min(len(chain), i + window + 1)
    ids = chain[start:end]
    merged = dict(seed)
    merged["text"] = "\n\n".join([corpus.by_id[_id]["text"] for _id in ids])
    merged["children_chunks"] = ids
    merged["merged_from_chunks"] = len(ids)
    return merged

# ============================ 扩展：兄弟 + 相邻 ============================

def expand_neighbors(seed_recs: List[Dict], corpus: Corpus,
                     sibling_k: int = 1, adjacent_k: int = 0) -> List[Dict]:
    """
    sibling：在同 group_key 内，以 row_index 为序左右各取 k
    adjacent：按全局 global_rank 前后各取 k
    """
    out_ids = []
    out_set = set()

    # 保证 seed 在最前
    for r in seed_recs:
        if r["id"] not in out_set:
            out_ids.append(r["id"]); out_set.add(r["id"])

    # 兄弟扩展
    if sibling_k > 0:
        for r in seed_recs:
            gk = r.get("group_key")
            if not gk:
                continue
            rows = corpus.group_index.get(gk, [])
            if not rows:
                continue
            try:
                idx = rows.index(r["id"])
            except ValueError:
                continue
            for off in range(-sibling_k, sibling_k + 1):
                if off == 0: continue
                j = idx + off
                if 0 <= j < len(rows):
                    rid = rows[j]
                    if rid not in out_set:
                        out_ids.append(rid); out_set.add(rid)

    # 相邻扩展
    if adjacent_k > 0:
        for r in seed_recs:
            if r["id"] not in corpus.global_pos:
                continue
            i = corpus.global_pos[r["id"]]
            for off in range(-adjacent_k, adjacent_k + 1):
                if off == 0: continue
                j = i + off
                if 0 <= j < len(corpus.global_ids):
                    rid = corpus.global_ids[j]
                    if rid not in out_set:
                        out_ids.append(rid); out_set.add(rid)

    return [corpus.by_id[_id] for _id in out_ids]

# ============================ MMR 重排 ============================

def mmr_rerank(query_emb: np.ndarray, texts: List[str], model: SentenceTransformer,
               final_k: int = 5, lambda_: float = 0.5) -> List[int]:
    """
    返回 top 索引列表（对应 texts 的下标）
    """
    if not texts:
        return []
    cand_emb = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True).astype("float32")
    sim = (cand_emb @ query_emb.T).ravel()
    selected = []
    selected_vecs = []
    for _ in range(min(final_k, len(texts))):
        if not selected:
            i = int(np.argmax(sim)); selected.append(i); selected_vecs.append(cand_emb[i]); continue
        # 与已选的最大相似度
        div = np.array([max(float(np.dot(cand_emb[i], v)) for v in selected_vecs) for i in range(len(texts))])
        score = lambda_ * sim - (1 - lambda_) * div
        score[selected] = -1e9
        i = int(np.argmax(score)); selected.append(i); selected_vecs.append(cand_emb[i])
    return selected

# ============================ Token 预算打包 ============================

def pack_with_budget(candidates: List[Dict], budget_tokens: int,
                     per_segment_max_tokens: int = 1200) -> List[Dict]:
    packed, used = [], 0
    for c in candidates:
        t = approx_tokens(c["text"])
        if t > per_segment_max_tokens:
            # 段内截断
            c_trunc = dict(c)
            c_trunc["text"] = truncate_text_to_tokens(c["text"], per_segment_max_tokens)
            t = per_segment_max_tokens
            c = c_trunc
        if used + t <= budget_tokens:
            packed.append(c); used += t
        else:
            # 能否塞下一个截断段？
            rest = budget_tokens - used
            if rest >= 200:  # 小于 200 tokens 的尾巴意义不大
                c_tail = dict(c)
                c_tail["text"] = truncate_text_to_tokens(c["text"], rest)
                packed.append(c_tail)
                used = budget_tokens
            break
    return packed

# ============================ Prompt & 生成 ============================

def build_prompt(question: str, contexts: List[Dict]) -> str:
    refs = []
    for i, c in enumerate(contexts, 1):
        cite = c.get("hier_path") or f"Art.{c.get('article_no','?')}"
        refs.append(f"[{i}] {cite}\n{c['text']}")
    ref_text = "\n\n".join(refs)
    instruction = (
        "You are a union contract assistant. Identify which article(s) govern the described situation. "
        "Be concise and definite if the answer is evident from the excerpts. "
        "Cite the articles clearly, and use bracket numbers like [1], [2]."
    )
    prompt = f"{instruction}\n\nQuestion:\n{question}\n\nExcerpts:\n{ref_text}\n\nAnswer:"
    return prompt

def run_llama_if_available(prompt: str, model_path: Optional[str], answer_tokens: int = 512, temperature: float = 0.2) -> Optional[str]:
    if not model_path:
        return None
    try:
        from llama_cpp import Llama
    except Exception as e:
        print(f"[WARN] llama-cpp not available: {e}")
        return None
    llm = Llama(model_path=model_path, n_ctx=16384, logits_all=False, verbose=False)
    resp = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": "You are a helpful, concise assistant."},
            {"role": "user", "content": prompt}
        ],
        temperature=temperature,
        max_tokens=answer_tokens
    )
    return resp["choices"][0]["message"]["content"]

# ============================ 主流程 ============================

def main(args):
    index_dir = Path(args.index_dir)
    corpus = Corpus(index_dir)

    # 1) 向量化问题 & 初检索
    q_emb, embedder = encode_query(args.query, args.embed_model)
    labels, scores = faiss_search(index_dir / "faiss.index", q_emb, args.top_k)

    seeds: List[Dict] = []
    for lab, sc in zip(labels, scores):
        if lab == -1: continue
        rec = corpus.get_by_label(lab)
        if rec is None: continue
        r = dict(rec)
        r["_score"] = sc
        seeds.append(r)

    if not seeds:
        print("[WARN] no hits.")
        return

    # 2) STITCH（同 idx + 相邻 chunk）
    stitched = []
    seen_idx_keys = set()
    for s in seeds:
        merged = dict(s)
        if args.stitch_idx:
            key = build_idx_stitch_key(s)
            if key not in seen_idx_keys:
                merged = stitch_same_idx(s, corpus)
                seen_idx_keys.add(key)
        if args.stitch_chunks_window > 0:
            merged = stitch_neighbor_chunks(merged, corpus, window=args.stitch_chunks_window)
        stitched.append(merged)

    # 3) 兄弟 + 相邻 扩展
    expanded = expand_neighbors(stitched, corpus,
                                sibling_k=args.sibling_k,
                                adjacent_k=args.adjacent_k)

    # 合并去重（保证 seed 在前）
    def uniq_by_id(arr: List[Dict]) -> List[Dict]:
        out, seen = [], set()
        for x in arr:
            _id = x["id"]
            if _id in seen: continue
            seen.add(_id); out.append(x)
        return out

    candidates = uniq_by_id(stitched + expanded)

    # 4) MMR 重排
    cand_texts = [c["text"] for c in candidates]
    order = mmr_rerank(q_emb, cand_texts, embedder, final_k=args.final_k, lambda_=args.mmr_lambda)
    reranked = [candidates[i] for i in order]

    # 5) Token 预算打包
    packed = pack_with_budget(reranked, budget_tokens=args.context_budget,
                              per_segment_max_tokens=args.segment_max_tokens)

    # 6) 构建提示词 & 生成 / 或仅打印
    prompt = build_prompt(args.query, packed)

    print("\n" + "="*80)
    print("Selected Contexts (after stitch/expand/mmr/pack):")
    for i, c in enumerate(packed, 1):
        cite = c.get("hier_path") or f"Art.{c.get('article_no','?')}"
        txt = c["text"].replace("\n", " ")
        print(f"[{i}] {cite}  (len~tokens≈{approx_tokens(c['text'])})")
        print((txt[:300] + ("..." if len(txt) > 300 else "")))
        print("-"*80)

    if args.llama_model_path:
        print("\nPrompt preview:")
        print(textwrap.shorten(prompt, width=800, placeholder=" ..."))
        print("="*80)
        answer = run_llama_if_available(prompt, args.llama_model_path,
                                        answer_tokens=args.answer_tokens,
                                        temperature=args.temperature)
        if answer:
            print("\nAnswer:\n" + answer)
        else:
            print("\n[WARN] Llama not run. See prompt above.")
    else:
        print("\n(No LLM model path provided; only showing contexts.)")
        print("="*80)

def parse_args():
    ap = argparse.ArgumentParser(description="Union Assistant RAG Query")
    ap.add_argument("--query", "-q", required=True, help="User question")
    args = ap.parse_args()

    # 把默认值合并成 args
    for k, v in DEFAULTS.items():
        setattr(args, k, v)
    return args

if __name__ == "__main__":
    args = parse_args()
    main(args)
