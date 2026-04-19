# -*- coding: utf-8 -*-
"""
excel_to_jsonl.py
把 10 列 Excel（Part, article_no, article_title, clause_no, clause_title,
idx_in_article, text, source_url, code, id）清洗为 JSONL，并生成：
- 稳定可复现 id（uuid5）
- 兄弟/相邻扩展所需的 group_key / row_index / global_rank
- 人类可读的层级路径 hier_path

用法示例：
  python rag/excel_to_jsonl.py --xlsx data/raw/union_ca_master.xlsx \
      --out data/interim/union_ca.jsonl --code union_CA_v1 --parent-scope article
依赖：
  pip install pandas openpyxl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import pandas as pd

# a-z → 序号
ALPHA = {chr(ord('a') + i): i + 1 for i in range(26)}

REQUIRED_COLS = [
    "Part",
    "article_no",
    "article_title",
    "clause_no",
    "clause_title",
    "idx_in_article",
    "text",
    "source_url",
    "code",
    "id",
]

# ---------- 基础工具 ----------

def norm_str(x: Any) -> Optional[str]:
    """
    将 'null'/空串/NaN 归一为 None，并清理不换行空格（NBSP U+00A0 与 U+202F）。
    """
    if x is None:
        return None
    s = str(x).replace("\u00A0", " ").replace("\u202F", " ").strip()
    if s == "" or s.lower() in ("null", "nan"):
        return None
    return s

def idx_to_order(v: Any) -> int:
    """idx_in_article 支持 a-z 或 1-5；空返回 0。"""
    if v is None:
        return 0
    s = str(v).strip().lower()
    if s.isdigit():
        return int(s)
    return ALPHA.get(s, 0)

def safe_num_like(s: Optional[str]) -> Any:
    """
    '12' -> 12；'12.01' 或其它复杂编号保持字符串，避免误转 float。
    None -> None。
    """
    if s is None:
        return None
    t = s.strip()
    if t.isdigit():
        return int(t)
    return t

def make_stable_uuid(code: Optional[str],
                     part: Optional[str],
                     article_no: Optional[str],
                     clause_no: Optional[str],
                     idx_in_article: Optional[str],
                     text: str) -> str:
    """
    稳定 UUID（uuid5）：层级字段 + 正文 sha1。字段或文本不变，id 不变。
    """
    def nz(v: Optional[str]) -> str:
        return "" if v is None else str(v)
    sha = hashlib.sha1(text.encode("utf-8")).hexdigest()
    name = f"{nz(code)}|{nz(part)}|{nz(article_no)}|{nz(clause_no)}|{nz(idx_in_article)}|{sha}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, name))

def ensure_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    确保必需列存在；大小写/空列名都统一为目标列名（将列名强制转为字符串）。
    """
    # 关键修复：列名可能为 int，先全部转字符串
    df.columns = [str(c).strip() for c in df.columns]

    # 尝试大小写无关映射
    lower_map = {c.lower(): c for c in df.columns}
    rename_map = {}
    for want in REQUIRED_COLS:
        if want in df.columns:
            continue
        if want.lower() in lower_map:
            rename_map[lower_map[want.lower()]] = want
    if rename_map:
        df = df.rename(columns=rename_map)

    for col in REQUIRED_COLS:
        if col not in df.columns:
            df[col] = None
    return df[REQUIRED_COLS].copy()

def deduplicate_exact(rows: Iterable[Dict[str, Any]]) -> list[Dict[str, Any]]:
    """精确去重：基于 (Part, article_no, clause_no, idx_in_article, text) 五元组。"""
    seen = set()
    out = []
    for r in rows:
        key = (r.get("Part"), r.get("article_no"), r.get("clause_no"),
               r.get("idx_in_article"), r.get("text"))
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out

# ---------- 兼容 tuple/Series 的安全取值 & 层级路径 ----------

def _getv(row, key):
    """
    兼容 itertuples() 的 namedtuple、iterrows() 的 Series、以及 dict。
    """
    if hasattr(row, key):
        return getattr(row, key)
    try:
        return row[key]
    except Exception:
        return None

def _de_nbsp(s):
    if s is None:
        return None
    return str(s).replace("\u00A0", " ").replace("\u202F", " ").strip()

def hier_path(r) -> str:
    part   = _de_nbsp(_getv(r, "Part"))
    art    = _de_nbsp(_getv(r, "article_no"))
    clause = _de_nbsp(_getv(r, "clause_no"))
    idx    = _de_nbsp(_getv(r, "idx_in_article"))

    segs = []
    if part:
        segs.append(part if part.lower().startswith("part") else f"Part {part}")
    if art:
        segs.append(art if str(art).lower().startswith("art") else f"Art.{art}")
    if clause:
        segs.append(str(clause))
    if idx:
        segs.append(str(idx))
    return " > ".join(segs)

# ---------- 主流程 ----------

def main(
    xlsx_path: str,
    out_jsonl: str,
    code_default: str = "union_CA_v1",
    sheet_name: Optional[str] = None,
    drop_empty_text: bool = True,
    do_dedup: bool = True,
    parent_scope: str = "article"  # "article" 或 "article_clause"
) -> None:
    # 读取 Excel
    try:
        df = pd.read_excel(xlsx_path, sheet_name=sheet_name, dtype=str, engine="openpyxl")
    except Exception as e:
        print(f"[ERROR] 读取 Excel 失败: {e}", file=sys.stderr)
        sys.exit(1)

    if isinstance(df, dict):  # 指定 sheet 时可能返回 {name: df}
        df = list(df.values())[0]

    # 统一列结构 & 统一空值
    df = ensure_columns(df)
    for col in REQUIRED_COLS:
        df[col] = df[col].apply(norm_str)

    # 丢弃空正文
    if drop_empty_text:
        before = len(df)
        df = df[~df["text"].isna()].copy()
        print(f"[INFO] 丢弃 text 为空的行: {before - len(df)}")

    # 排序键
    df["idx_order"]   = df["idx_in_article"].apply(idx_to_order)
    df["article_key"] = df["article_no"].apply(safe_num_like)
    df["clause_key"]  = df["clause_no"].apply(safe_num_like)

    df.sort_values(by=["Part", "article_key", "clause_key", "idx_order"],
                   inplace=True, kind="mergesort")
    df = df.reset_index(drop=True)

    # 填 code
    df["code"] = df["code"].apply(lambda x: x or code_default)

    # 生成稳定 id（仅当为空）
    def gen_id_row(row: pd.Series) -> str:
        if row["id"]:
            return row["id"]
        return make_stable_uuid(row["code"], row["Part"], row["article_no"],
                                row["clause_no"], row["idx_in_article"], row["text"].strip())
    df["id"] = df.apply(gen_id_row, axis=1)

    # 分组键：兄弟扩展父级
    if parent_scope not in ("article", "article_clause"):
        raise ValueError("--parent-scope 仅支持 'article' 或 'article_clause'")
    if parent_scope == "article":
        df["group_key"] = df.apply(lambda r: f"{r['code']}|{r['Part']}|{r['article_no']}", axis=1)
    else:
        df["group_key"] = df.apply(lambda r: f"{r['code']}|{r['Part']}|{r['article_no']}|{r['clause_no']}", axis=1)

    # 组内顺序 & 全局顺序
    df["row_index"]   = df.groupby("group_key", sort=False).cumcount()
    df["global_rank"] = df.index

    # 导出记录（使用 itertuples 提升性能；hier_path 已兼容）
    records = []
    for r in df.itertuples(index=False):
        rec = {
            "id": r.id,
            "doc_id": r.code,
            "part": r.Part,
            "article_no": r.article_no,
            "article_title": r.article_title,
            "clause_no": r.clause_no,
            "clause_title": r.clause_title,
            "idx_in_article": r.idx_in_article,
            "position": {"idx_order": int(r.idx_order)},
            "source_url": r.source_url,
            "text": r.text.strip(),
            "hier_path": hier_path(r),
            "group_key": r.group_key,
            "row_index": int(r.row_index),
            "global_rank": int(r.global_rank),
        }
        records.append(rec)

    # 精确去重（可选）
    if do_dedup:
        before = len(records)
        records = deduplicate_exact(records)
        print(f"[INFO] 精确去重：{before} -> {len(records)}")

    # 写 JSONL
    out = Path(out_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[OK] 导出 {len(records)} 行 -> {out.resolve()}")
    print("[HINT] 下一步：build_index.py 建索引；query.py 检索/扩展/重排。")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Excel -> JSONL（含稳定 id 与位置信息，支持兄弟/相邻扩展）")
    ap.add_argument("--xlsx", required=True, help="Excel 文件路径（.xlsx）")
    ap.add_argument("--out", default="data/interim/union_ca.jsonl", help="输出 JSONL 路径")
    ap.add_argument("--code", default="union_CA_v1", help="默认 doc_id/code（当表中该列为空时使用）")
    ap.add_argument("--sheet", default=None, help="可选：工作表名，不指定则读取第一个")
    ap.add_argument("--keep-empty-text", action="store_true", help="保留 text 为空的行（默认丢弃）")
    ap.add_argument("--no-dedup", action="store_true", help="关闭精确去重")
    ap.add_argument("--parent-scope", choices=["article", "article_clause"], default="article",
                    help="兄弟扩展父级粒度：以条或以条+款为父级（默认：article）")
    args = ap.parse_args()

    main(
        xlsx_path=args.xlsx,
        out_jsonl=args.out,
        code_default=args.code,
        sheet_name=args.sheet,
        drop_empty_text=not args.keep_empty_text,
        do_dedup=not args.no_dedup,
        parent_scope=args.parent_scope,
    )
