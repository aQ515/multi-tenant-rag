"""检索效果评测：单路 vs 混合、Rerank 前后、融合权重网格搜索、检索延迟。

直接 import backend.pipeline 的 fuse_hits / rerank，保证评测的就是线上实现。
运行：python eval_metrics.py
"""
import os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import doc_loader, chunk, embedding, retriever, vector_store
from backend.config import settings
from backend.pipeline import fuse_hits, rerank

# ---- 数据规模 ----
docs = doc_loader.load("data")
total_chars = sum(len(d["content"]) for d in docs)
chunks = []
for d in docs:
    for p in chunk.split_text(d["content"], settings.CHUNK_SIZE, settings.CHUNK_OVERLAP):
        chunks.append({"text": p, "source": d["source"]})
print("=== 数据规模 ===")
print("文档数:", len(docs), "总字数:", total_chars, "chunk数:", len(chunks))
print("CHUNK_SIZE/OVERLAP:", settings.CHUNK_SIZE, settings.CHUNK_OVERLAP, "TOP_K:", settings.TOP_K)
print("融合权重 向量/字面:", settings.HYBRID_VEC_WEIGHT, "/", settings.HYBRID_TFIDF_WEIGHT)
print("阈值 VEC_MIN_SCORE/TFIDF_MIN_SCORE:", settings.VEC_MIN_SCORE, "/", settings.TFIDF_MIN_SCORE)

# ---- 向量与索引 ----
vecs = np.array(embedding.encode([c["text"] for c in chunks]))
vstore = vector_store.build_store(chunks, vecs)
tfidf_idx = retriever.build_index(chunks)

# ---- 测试用例 ----
def load_cases(path="test_questions.txt"):
    cases = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            q, src = line.split()
            cases.append({"q": q, "src": src})
    return cases
cases = load_cases()

colloquial = {
    "年假怎么算", "结婚能休几天假", "生孩子能休多久", "出差住酒店最多报多少钱",
    "出差吃饭给补助吗", "打车钱能报销吗", "电脑坏了找谁修", "换个新显示器怎么领",
    "离职后公司邮箱还能用吗", "收到可疑邮件怎么办", "在家办公行不行", "工资条在哪里看",
    "迟到会扣钱吗", "忘了打卡怎么办", "辞职要提前多久说", "公司给交五险一金吗",
    "表现不好会被辞退吗", "想考个证公司给报销吗", "外人来参观怎么进门",
    "公司电脑能连手机热点吗", "U盘能拷资料带回家吗", "开会要提前订会议室吗",
    "买办公设备走什么流程", "旧电脑报废怎么处理", "被同事欺负找谁反映",
    "自己开车办公事给油钱吗", "公司组织体检吗",
}
col_cases = [c for c in cases if c["q"] in colloquial]
std_cases = [c for c in cases if c["q"] not in colloquial]
print("标准问法:", len(std_cases), "题 | 口语化改写:", len(col_cases), "题 | 合计:", len(cases))

def raw_hits(query, topk=10):
    """两路召回，返回 (向量路, 字面路, 融合未rerank列表)。"""
    qvec = embedding.encode_one(query)
    vh = vector_store.search(vstore, qvec, topk * 2, threshold=settings.VEC_MIN_SCORE)
    th = retriever.search(tfidf_idx, query, topk * 2)
    return vh, th, fuse_hits(vh, th)

def recall_at_k(hits, src, k=5):
    return 1.0 if any(h["source"] == src for h in hits[:k]) else 0.0

def mrr_at_k(hits, src, k=10):
    for i, h in enumerate(hits[:k], 1):
        if h["source"] == src:
            return 1.0 / i
    return 0.0

def ndcg_at_k(hits, src, k=10):
    """文档级 nDCG：相关文档首次出现才计 rel=1。"""
    for i, h in enumerate(hits[:k], 1):
        if h["source"] == src:
            return 1.0 / np.log2(i + 1)
    return 0.0

# ---- 1) 单路 vs 混合 Recall@5 ----
print("\n=== 1) 混合检索修复效果 Recall@5 ===")
tf_recall, emb_recall, hyb_recall = [], [], []
for c in cases:
    vh, th, raw = raw_hits(c["q"])
    hy = rerank(c["q"], list(raw), 8)
    tf_recall.append(recall_at_k(th, c["src"], 5))
    emb_recall.append(recall_at_k(vh, c["src"], 5))
    hyb_recall.append(recall_at_k(hy, c["src"], 5))
    if not recall_at_k(th, c["src"], 5) or not recall_at_k(hy, c["src"], 5):
        print(f"  [漏检] {c['q']} -> 期望 {c['src']} | TF-IDF top5={[h['source'] for h in th[:5]]} | 混合top5={[h['source'] for h in hy[:5]]}")
print(f"全体 {len(cases)} 题: TF-IDF {sum(tf_recall):.0f}/{len(cases)} ({sum(tf_recall)/len(cases)*100:.1f}%) | "
      f"Embedding {sum(emb_recall):.0f}/{len(cases)} ({sum(emb_recall)/len(cases)*100:.1f}%) | "
      f"混合+Rerank {sum(hyb_recall):.0f}/{len(cases)} ({sum(hyb_recall)/len(cases)*100:.1f}%)")

ctf, cemb, chyb, stf, semb, shy = [], [], [], [], [], []
for c in col_cases:
    vh, th, raw = raw_hits(c["q"])
    hy = rerank(c["q"], list(raw), 8)
    ctf.append(recall_at_k(th, c["src"], 5)); cemb.append(recall_at_k(vh, c["src"], 5))
    chyb.append(recall_at_k(hy, c["src"], 5))
for c in std_cases:
    vh, th, raw = raw_hits(c["q"])
    hy = rerank(c["q"], list(raw), 8)
    stf.append(recall_at_k(th, c["src"], 5)); semb.append(recall_at_k(vh, c["src"], 5))
    shy.append(recall_at_k(hy, c["src"], 5))
print(f"标准问法 {len(std_cases)} 题:  TF-IDF {sum(stf):.0f}/{len(std_cases)} ({sum(stf)/len(std_cases)*100:.1f}%) | "
      f"Embedding {sum(semb):.0f}/{len(std_cases)} ({sum(semb)/len(std_cases)*100:.1f}%) | 混合 {sum(shy):.0f}/{len(std_cases)} ({sum(shy)/len(std_cases)*100:.1f}%)")
print(f"口语化改写 {len(col_cases)} 题: TF-IDF {sum(ctf):.0f}/{len(col_cases)} ({sum(ctf)/len(col_cases)*100:.1f}%) | "
      f"Embedding {sum(cemb):.0f}/{len(col_cases)} ({sum(cemb)/len(col_cases)*100:.1f}%) | 混合 {sum(chyb):.0f}/{len(col_cases)} ({sum(chyb)/len(col_cases)*100:.1f}%)")

# ---- 2) Rerank 前后 MRR@10 / nDCG@10 ----
print("\n=== 2) Rerank 前后对比 ===")
mrr_before, mrr_after, ndcg_before, ndcg_after = [], [], [], []
for c in cases:
    vh, th, raw = raw_hits(c["q"])
    after = rerank(c["q"], list(raw), 8)
    mrr_before.append(mrr_at_k(raw, c["src"], 10))
    mrr_after.append(mrr_at_k(after, c["src"], 10))
    ndcg_before.append(ndcg_at_k(raw, c["src"], 10))
    ndcg_after.append(ndcg_at_k(after, c["src"], 10))
print(f"MRR@10:  前 {np.mean(mrr_before):.3f} -> 后 {np.mean(mrr_after):.3f}")
print(f"nDCG@10: 前 {np.mean(ndcg_before):.3f} -> 后 {np.mean(ndcg_after):.3f}")

# ---- 3) 融合权重对比 ----
print("\n=== 3) 融合权重网格搜索 (Recall@5 / MRR@10 / nDCG@10) ===")
for wv, wt in [(0.0, 1.0), (0.3, 0.7), (0.5, 0.5), (0.6, 0.4), (0.7, 0.3), (1.0, 0.0)]:
    r5, mrr, ndcg = [], [], []
    for c in cases:
        vh, th, _ = raw_hits(c["q"])
        raw = fuse_hits(vh, th, wv, wt)
        after = rerank(c["q"], list(raw), 8)
        r5.append(recall_at_k(after, c["src"], 5))
        mrr.append(mrr_at_k(after, c["src"], 10))
        ndcg.append(ndcg_at_k(after, c["src"], 10))
    print(f"  向量{wv:.1f}/TF-IDF{wt:.1f}: Recall@5 {sum(r5)/len(cases)*100:.1f}%  MRR@10 {np.mean(mrr):.3f}  nDCG@10 {np.mean(ndcg):.3f}")

# ---- 5) 性能 P50/P95 ----
print("\n=== 5) 检索延迟 (单次两路召回+融合+rerank) ===")
raw_hits(cases[0]["q"])
lat = []
for _ in range(30):
    c = cases[len(lat) % len(cases)]
    t0 = time.perf_counter()
    vh, th, raw = raw_hits(c["q"])
    rerank(c["q"], list(raw), 8)
    lat.append((time.perf_counter() - t0) * 1000)
print(f"P50 {np.percentile(lat,50):.1f} ms | P95 {np.percentile(lat,95):.1f} ms | 均值 {np.mean(lat):.1f} ms | 最大 {max(lat):.1f} ms")
