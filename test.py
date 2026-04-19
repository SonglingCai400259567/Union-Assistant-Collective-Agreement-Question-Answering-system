import json, faiss, uuid, struct
from sentence_transformers import SentenceTransformer

def uuid_to_int64(u: str) -> int:
    return struct.unpack(">q", uuid.UUID(u).bytes[:8])[0]

# 读取数据
with open("data/unionIndex/store.jsonl","r",encoding="utf-8") as f:
    store = [json.loads(x) for x in f if x.strip()]

# 建 label -> rec 的字典
label2rec = { uuid_to_int64(r["id"]): r for r in store }

# 找 33.12（注意是 clause_no）
def norm(s): return (s or "").replace("\u00A0"," ").replace("\u202F"," ").strip()
t3312 = [r for r in store if norm(r.get("clause_no")) == "33.12"]
print(len(t3312), "chunks for clause 33.12")

# 做一次 top-50 检索并查看 33.12 排名
model = SentenceTransformer("BAAI/bge-large-en-v1.5")
index = faiss.read_index("data/unionIndex/faiss.index")
q = "If I aware an event which I believe violates the collective agreement, is there a deadline for me to file a grievance?If so, what is the deadline"
q_emb = model.encode([q], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
D, I = index.search(q_emb, 50)

# 打印排名并正确取记录
labels = I[0].tolist()
scores = D[0].tolist()
for rank, (lab, score) in enumerate(zip(labels, scores), 1):
    if lab == -1: continue
    rec = label2rec.get(lab)  # ← 关键
    if rec is None: continue
    if norm(rec.get("clause_no")) == "33.12":
        print(f"33.12 found at rank {rank}, score={score:.3f}")
        break
