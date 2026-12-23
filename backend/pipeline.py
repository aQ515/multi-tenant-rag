"""文档解析入索引与混合检索：复用原项目的切分/向量/TF-IDF 模块。"""
import os
import uuid

import chunk
import embedding
import retriever
import vector_store

from backend.config import settings
from backend import store


def ingest(user_id, path, name, doc_id=None):
    """解析一个文件并写入该用户的索引。"""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    pieces = chunk.split_text(text, settings.CHUNK_SIZE, settings.CHUNK_OVERLAP)
    if not pieces:
        pieces = [text[: settings.CHUNK_SIZE]] if text else []

    chunks = [{"text": p, "source": name} for p in pieces]
    vectors = embedding.encode([c["text"] for c in chunks])

    doc_id = doc_id or uuid.uuid4().hex[:12]
    store.update_doc(user_id, doc_id, {
        "name": name,
        "size": os.path.getsize(path),
        "chunks": chunks,
        "vectors": [v.tolist() for v in vectors],
        "status": "ready",
    })
    return doc_id


def _dedup(hits):
    seen = set()
    out = []
    for h in hits:
        key = h["text"][:40]
        if key in seen:
            continue
        seen.add(key)
        out.append(h)
    return out


def _minmax_norm(items):
    """按当前召回集合做 min-max 归一化。

    原来用 score/max 只是等比缩放，TF-IDF 里相似度仅 0.02 的噪声片段
    仍会被放大并挤进融合池；改成 min-max 后低分片段归一到 0 附近。
    """
    if not items:
        return {}
    scores = [h["score"] for h in items]
    lo, hi = min(scores), max(scores)
    span = hi - lo
    if span < 1e-8:
        return {h["text"][:40]: 1.0 for h in items}
    return {h["text"][:40]: (h["score"] - lo) / span for h in items}


def fuse_hits(vec_hits, tfidf_hits, w_vec=None, w_tfidf=None):
    """两路加权融合，抽成纯函数便于评测脚本网格搜索权重。

    融合前先按各自阈值过滤低分噪声，再按 min-max 归一化加权求和。
    """
    w_vec = settings.HYBRID_VEC_WEIGHT if w_vec is None else w_vec
    w_tfidf = settings.HYBRID_TFIDF_WEIGHT if w_tfidf is None else w_tfidf
    vec_hits = [h for h in vec_hits if h["score"] >= settings.VEC_MIN_SCORE]
    tfidf_hits = [h for h in tfidf_hits if h["score"] >= settings.TFIDF_MIN_SCORE]

    nv, nt = _minmax_norm(vec_hits), _minmax_norm(tfidf_hits)
    pool = {h["text"][:40]: h for h in vec_hits + tfidf_hits}
    merged = {key: w_vec * nv.get(key, 0.0) + w_tfidf * nt.get(key, 0.0)
              for key in pool}

    results = []
    for key, score in merged.items():
        h = dict(pool[key])
        h["score"] = round(score, 4)
        results.append(h)
    results.sort(key=lambda x: x["score"], reverse=True)
    return _dedup(results)


def hybrid_search(user_id, query, topk=None):
    """向量 + TF-IDF 两路检索融合，再重排。"""
    topk = topk or settings.TOP_K
    chunks = store.all_chunks(user_id)
    if not chunks:
        return []

    qvec = embedding.encode_one(query)

    # 向量路：复用原 vector_store 的余弦与阈值过滤
    import numpy as np
    if all(c.get("vector") for c in chunks):
        vectors = np.array([c["vector"] for c in chunks])
    else:
        vectors = np.array([embedding.encode_one(c["text"]) for c in chunks])
    vstore = vector_store.build_store(chunks, vectors)
    vec_hits = vector_store.search(vstore, qvec, topk * 2, threshold=settings.VEC_MIN_SCORE)

    # 字面路：复用原 TF-IDF 检索器
    tfidf_hits = []
    try:
        idx = retriever.build_index(chunks)
        tfidf_hits = retriever.search(idx, query, topk * 2)
    except Exception:
        pass

    results = fuse_hits(vec_hits, tfidf_hits)[:topk * 2]
    return rerank(query, results, topk)


def rerank(query, hits, topk):
    """CrossEncoder 重排；没装就用 query 词覆盖度打分。"""
    if not hits:
        return []
    if settings.RERANK_ENABLED:
        try:
            from sentence_transformers import CrossEncoder
            model = CrossEncoder(settings.RERANK_MODEL)
            scores = model.predict([(query, h["text"]) for h in hits])
            for h, s in zip(hits, scores):
                h["rerank_score"] = float(s)
            hits.sort(key=lambda x: x["rerank_score"], reverse=True)
            return hits[:topk]
        except Exception:
            pass

    # 降级：按查询词在片段里的命中情况打分
    words = {w for w in retriever.cut(query).split() if len(w) > 1}
    for h in hits:
        text_words = set(retriever.cut(h["text"]).split())
        overlap = len(words & text_words) / (len(words) or 1)
        h["rerank_score"] = round(0.7 * h["score"] + 0.3 * overlap, 4)
    hits.sort(key=lambda x: x["rerank_score"], reverse=True)
    return hits[:topk]
