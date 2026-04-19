# rag_lora_infer.py
import torch
import textwrap
from pathlib import Path
from typing import List, Dict, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, BitsAndBytesConfig

# ===================== 这些值请按你本地情况改 =====================
BASE_MODEL_PATH = r"./modelRaw"        # 你微调所基于的原始大模型
LORA_ADAPTER_PATH = r"./union-lora-final"    # 你LoRA训练输出目录 (含adapter_config.json/adapter_model.safetensors)
INDEX_DIR = Path(r"./data/index")   # 你的检索索引文件夹 (faiss.index / store.jsonl / positions.jsonl)

EMBED_MODEL = "BAAI/bge-large-en-v1.5"   # 和构建索引用的是同一个encoder
TOP_K = 20
SIBLING_K = 1
ADJACENT_K = 0
STITCH_IDX = True
STITCH_CHUNKS_WINDOW = 1
FINAL_K = 20
MMR_LAMBDA = 1
CONTEXT_BUDGET = 7000
SEGMENT_MAX_TOKENS = 1200

# ===================== 来自 query.py 的实用函数 =====================

import uuid, struct, json, math, os

def uuid_to_int64(u: str) -> int:
    b = uuid.UUID(u).bytes[:8]
    return struct.unpack(">q", b)[0]

def load_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]

def approx_tokens(s: str) -> int:
    if not s:
        return 1
    return max(1, len(s) // 4)

def truncate_text_to_tokens(s: str, max_tokens: int) -> str:
    max_chars = max_tokens * 4
    if len(s) <= max_chars:
        return s
    return s[:max_chars]

class Corpus:
    def __init__(self, index_dir: Path):
        self.index_dir = index_dir
        self.store = load_jsonl(index_dir / "store.jsonl")
        self.positions = load_jsonl(index_dir / "positions.jsonl")
        self.by_id = {r["id"]: r for r in self.store}
        self.label2rec = {uuid_to_int64(r["id"]): r for r in self.store}
        self.pos = {p["id"]: p for p in self.positions}

        tmp_g = {}
        for r in self.store:
            gk = r.get("group_key")
            if not gk: continue
            tmp_g.setdefault(gk, []).append((int(r.get("row_index", 0)), r["id"]))
        self.group_index = {}
        for gk, arr in tmp_g.items():
            arr.sort(key=lambda x: x[0])
            self.group_index[gk] = [rid for _, rid in arr]

        ordered = sorted(
            [r for r in self.store if r.get("global_rank") is not None],
            key=lambda x: int(x["global_rank"])
        )
        self.global_ids = [r["id"] for r in ordered]
        self.global_pos = {rid: i for i, rid in enumerate(self.global_ids)}

        tmp_p = {}
        for r in self.store:
            pid = r.get("parent_id", r["id"])
            cidx = int(r.get("chunk_index", 0))
            tmp_p.setdefault(pid, []).append((cidx, r["id"]))
        self.parent_chunks = {
            pid: [rid for _, rid in sorted(arr, key=lambda x: x[0])]
            for pid, arr in tmp_p.items()
        }

    def get_by_label(self, label: int):
        return self.label2rec.get(label)

def build_idx_stitch_key(rec: Dict) -> Tuple:
    return (
        rec.get("doc_id"),
        rec.get("part"),
        rec.get("article_no"),
        rec.get("clause_no"),
        rec.get("idx_in_article"),
    )

def stitch_same_idx(seed: Dict, corpus: Corpus) -> Dict:
    key = build_idx_stitch_key(seed)
    siblings = [r for r in corpus.store if build_idx_stitch_key(r) == key]
    def ordv(r):
        return (r.get("group_key",""), int(r.get("row_index",0)))
    siblings.sort(key=ordv)
    merged = dict(seed)
    merged["text"] = "\n\n".join([r.get("text","") for r in siblings])
    merged["children_idx"] = [r["id"] for r in siblings]
    merged["merged_from_idx"] = len(siblings)
    return merged

def stitch_neighbor_chunks(seed: Dict, corpus: Corpus, window: int=1) -> Dict:
    pid = seed.get("parent_id", seed["id"])
    chain = corpus.parent_chunks.get(pid, [seed["id"]])
    try:
        i = chain.index(seed["id"])
    except ValueError:
        return seed
    start = max(0, i-window)
    end = min(len(chain), i+window+1)
    ids = chain[start:end]
    merged = dict(seed)
    merged["text"] = "\n\n".join([corpus.by_id[_id]["text"] for _id in ids])
    merged["children_chunks"] = ids
    merged["merged_from_chunks"] = len(ids)
    return merged

def expand_neighbors(seed_recs: List[Dict], corpus: Corpus,
                     sibling_k:int=1, adjacent_k:int=0) -> List[Dict]:
    out_ids = []
    out_set = set()
    for r in seed_recs:
        if r["id"] not in out_set:
            out_ids.append(r["id"]); out_set.add(r["id"])

    if sibling_k > 0:
        for r in seed_recs:
            gk = r.get("group_key")
            if not gk: continue
            rows = corpus.group_index.get(gk, [])
            if not rows: continue
            try:
                idx = rows.index(r["id"])
            except ValueError:
                continue
            for off in range(-sibling_k, sibling_k+1):
                if off == 0: continue
                j = idx + off
                if 0 <= j < len(rows):
                    rid = rows[j]
                    if rid not in out_set:
                        out_ids.append(rid); out_set.add(rid)

    if adjacent_k > 0:
        for r in seed_recs:
            if r["id"] not in corpus.global_pos:
                continue
            i = corpus.global_pos[r["id"]]
            for off in range(-adjacent_k, adjacent_k+1):
                if off == 0: continue
                j = i + off
                if 0 <= j < len(corpus.global_ids):
                    rid = corpus.global_ids[j]
                    if rid not in out_set:
                        out_ids.append(rid); out_set.add(rid)

    return [corpus.by_id[_id] for _id in out_ids]

def mmr_rerank(query_emb: np.ndarray, texts: List[str],
               model: SentenceTransformer, final_k:int=5, lambda_:float=0.5) -> List[int]:
    if not texts:
        return []
    cand_emb = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True).astype("float32")
    sim = (cand_emb @ query_emb.T).ravel()
    selected = []
    selected_vecs = []
    for _ in range(min(final_k, len(texts))):
        if not selected:
            i = int(np.argmax(sim))
            selected.append(i)
            selected_vecs.append(cand_emb[i])
            continue
        div = np.array([
            max(float(np.dot(cand_emb[i], v)) for v in selected_vecs)
            for i in range(len(texts))
        ])
        score = lambda_*sim - (1-lambda_)*div
        score[selected] = -1e9
        i = int(np.argmax(score))
        selected.append(i)
        selected_vecs.append(cand_emb[i])
    return selected

def pack_with_budget(candidates: List[Dict], budget_tokens:int,
                     per_segment_max_tokens:int=1200) -> List[Dict]:
    packed, used = [], 0
    for c in candidates:
        t = approx_tokens(c["text"])
        if t > per_segment_max_tokens:
            c_trunc = dict(c)
            c_trunc["text"] = truncate_text_to_tokens(c["text"], per_segment_max_tokens)
            t = per_segment_max_tokens
            c = c_trunc
        if used + t <= budget_tokens:
            packed.append(c); used += t
        else:
            rest = budget_tokens - used
            if rest >= 200:
                c_tail = dict(c)
                c_tail["text"] = truncate_text_to_tokens(c["text"], rest)
                packed.append(c_tail)
                used = budget_tokens
            break
    return packed

def encode_query(q: str, embed_model: str):
    model = SentenceTransformer(embed_model)
    emb = model.encode([q], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
    return emb, model

def faiss_search(index_path: Path, q_emb: np.ndarray, top_k:int):
    index = faiss.read_index(str(index_path))
    D, I = index.search(q_emb, top_k)
    labels = [int(x) for x in I[0].tolist()]
    scores = [float(x) for x in D[0].tolist()]
    return labels, scores

def build_prompt(question: str, contexts: List[Dict]) -> str:
    refs = []
    for i, c in enumerate(contexts, 1):
        cite = c.get("hier_path") or f"Art.{c.get('article_no','?')}"
        refs.append(f"[{i}] {cite}\n{c['text']}")
    ref_text = "\n\n".join(refs)
    instruction = (
        #"You are a union contract assistant. Identify which article(s) govern the described situation. "
        "Be concise and definite if the answer is evident from the excerpts. Use source to cite the answer used articles clearly"
        #"Cite the articles clearly, and use bracket numbers like [1], [2]."
    )
    prompt = f"{instruction}\n\nQuestion:\n{question}\n\nExcerpts:\n{ref_text}\n\nAnswer:"
    return prompt

def build_rag_prompt(user_question: str) -> Tuple[str, List[Dict]]:
    corpus = Corpus(INDEX_DIR)

    # 1) encode + search
    q_emb, embedder = encode_query(user_question, EMBED_MODEL)
    labels, scores = faiss_search(INDEX_DIR / "faiss.index", q_emb, TOP_K)

    seeds = []
    for lab, sc in zip(labels, scores):
        if lab == -1: continue
        rec = corpus.get_by_label(lab)
        if rec is None: continue
        r = dict(rec)
        r["_score"] = sc
        seeds.append(r)

    if not seeds:
        raise RuntimeError("RAG: no hits in FAISS for this query")

    # 2) stitch
    stitched = []
    seen_idx_keys = set()
    for s in seeds:
        merged = dict(s)
        if STITCH_IDX:
            key = build_idx_stitch_key(s)
            if key not in seen_idx_keys:
                merged = stitch_same_idx(s, corpus)
                seen_idx_keys.add(key)
        if STITCH_CHUNKS_WINDOW > 0:
            merged = stitch_neighbor_chunks(merged, corpus, window=STITCH_CHUNKS_WINDOW)
        stitched.append(merged)

    # 3) expand siblings/adjacent
    expanded = expand_neighbors(
        stitched, corpus,
        sibling_k=SIBLING_K, adjacent_k=ADJACENT_K
    )

    # 合并去重
    def uniq_by_id(arr: List[Dict]) -> List[Dict]:
        out, seen = [], set()
        for x in arr:
            _id = x["id"]
            if _id in seen: continue
            seen.add(_id); out.append(x)
        return out

    candidates = uniq_by_id(stitched + expanded)

    # 4) mmr rerank
    cand_texts = [c["text"] for c in candidates]
    order = mmr_rerank(
        q_emb, cand_texts, embedder,
        final_k=FINAL_K, lambda_=MMR_LAMBDA
    )
    reranked = [candidates[i] for i in order]

    # 5) token budget
    packed = pack_with_budget(
        reranked,
        budget_tokens=CONTEXT_BUDGET,
        per_segment_max_tokens=SEGMENT_MAX_TOKENS
    )

    # 6) build prompt
    prompt = build_prompt(user_question, packed)

    return prompt, packed

# ===================== 加载 LoRA 模型并生成 =====================

def load_lora_model():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 用半精度可以大幅减显存占用；CPU上则只能float32
    dtype = torch.float16 if device == "cuda" else torch.float32

    quant_config = BitsAndBytesConfig(
        load_in_8bit=True,
        llm_int8_threshold=6.0,
        llm_int8_has_fp16_weight=False
    )

    # 1) 不要 device_map="auto"
    print("Loading base model (no device_map=auto)...")
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_PATH,
        quantization_config=quant_config,
        device_map="auto"
    )

    # 2) 注入LoRA
    print("Attaching LoRA adapter...")
    model = PeftModel.from_pretrained(
        base_model,
        LORA_ADAPTER_PATH,
        torch_dtype=dtype
    )

    # 3) 把合并后的模型整体搬到目标设备
    model.eval()

    # 4) tokenizer
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer

def generate_answer(model, tokenizer, prompt: str) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    gen_cfg = GenerationConfig(
        max_new_tokens=512,
        temperature=0.2,
        top_p=0.9,
        do_sample=True
    )

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            generation_config=gen_cfg
        )
    text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return text

# ===================== CLI入口 =====================

if __name__ == "__main__":
    import argparse
    import traceback
    import textwrap
    import sys

    print("[DBG] script start", flush=True)

    ap = argparse.ArgumentParser(description="RAG + LoRA inference test")
    ap.add_argument("--q", required=True, help="user question")
    args = ap.parse_args()

    try:
        print("[DBG] building RAG prompt ...", flush=True)
        prompt, packed_ctxs = build_rag_prompt(args.q)
        print("[DBG] RAG prompt built", flush=True)

        # 预览一下prompt
        print("="*80, flush=True)
        print("RAG prompt (preview):", flush=True)
        print(textwrap.shorten(prompt, width=500, placeholder=" ..."), flush=True)
        print("="*80, flush=True)

    except Exception as e:
        print("[ERR] build_rag_prompt failed:", e, flush=True)
        traceback.print_exc()
        sys.exit(1)

    try:
        print("[DBG] loading LoRA model ...", flush=True)
        model, tokenizer = load_lora_model()
        print("[DBG] LoRA model loaded", flush=True)
    except Exception as e:
        print("[ERR] load_lora_model failed:", e, flush=True)
        traceback.print_exc()
        sys.exit(1)

    try:
        print("[DBG] generating answer ...", flush=True)
        answer = generate_answer(model, tokenizer, prompt)
        print("[DBG] generation finished", flush=True)
    except Exception as e:
        print("[ERR] generate_answer failed:", e, flush=True)
        traceback.print_exc()
        sys.exit(1)

    print("\nFINAL ANSWER:\n", flush=True)
    print(answer, flush=True)

    print("\n---- Contexts used ----", flush=True)
    for i, c in enumerate(packed_ctxs, 1):
        cite = c.get("hier_path") or f"Art.{c.get('article_no','?')}"
        ctx_preview = c["text"].replace("\n", " ")
        if len(ctx_preview) > 300:
            ctx_preview = ctx_preview[:300] + "..."
        print(f"[{i}] {cite}", flush=True)
        print(ctx_preview, flush=True)
        print("-"*60, flush=True)

    print("[DBG] done.", flush=True)

