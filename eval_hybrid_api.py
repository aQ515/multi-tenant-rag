# -*- coding: utf-8 -*-
"""检索 A/B 评测（不装 torch / sentence-transformers）。

向量用 DashScope text-embedding-v3（OpenAI 兼容 /embeddings 接口）现算，
TF-IDF 用 sklearn；按仓库 backend/pipeline.py 的权重（向量 0.6 / 字面 0.4）
做归一化融合，比较三路 top-3 命中率。

用法：
    DASHSCOPE_API_KEY=sk-xxx python eval_hybrid_api.py
"""
import io
import json
import os
import sys
import urllib.request

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import numpy as np
import jieba
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import chunk as chunk_mod

API_KEY = os.getenv('DASHSCOPE_API_KEY')
if not API_KEY:
    raise SystemExit('请先设置 DASHSCOPE_API_KEY（无需本地向量模型）')

URL = 'https://dashscope.aliyuncs.com/compatible-mode/v1/embeddings'
MODEL = 'text-embedding-v3'
W_VEC, W_TFIDF = 0.6, 0.4  # 与 backend/config.py 的权重一致


def embed(texts):
    out = []
    for i in range(0, len(texts), 8):
        batch = texts[i:i + 8]
        body = json.dumps({'model': MODEL, 'input': batch}).encode('utf-8')
        req = urllib.request.Request(
            URL, data=body,
            headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + API_KEY},
            method='POST')
        with urllib.request.urlopen(req, timeout=90) as resp:
            data = json.loads(resp.read().decode('utf-8'))
        out.extend([d['embedding'] for d in data['data']])
    return np.asarray(out, dtype=np.float32)


def norm(x):
    """按查询内分数归一化，避免两路量纲不同。"""
    x = np.asarray(x, dtype=np.float32)
    s = x.sum()
    return x / s if s > 0 else x


def cut(t):
    return ' '.join(jieba.cut(t))


# 语料
docs = []
for name in sorted(os.listdir(os.path.join(ROOT, 'data'))):
    if name.endswith('.txt'):
        with open(os.path.join(ROOT, 'data', name), encoding='utf-8') as f:
            docs.append({'content': f.read(), 'source': name})
chunks = chunk_mod.build_chunks(docs)
print('文档 %d 篇 / 片段 %d 个' % (len(docs), len(chunks)))

tfidf = TfidfVectorizer()
matrix = tfidf.fit_transform([cut(c['text']) for c in chunks])
chunk_vecs = embed([c['text'] for c in chunks])
sources = [c['source'] for c in chunks]

cases = []
with open(os.path.join(ROOT, 'test_questions.txt'), encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if line:
            q, src = line.split()
            cases.append((q, src, '标注问题'))
for q, src in [
    ('头疼的时候吃布洛芬可以吗', 'ibuprofen.txt'),
    ('肚子疼能吃阿莫西林吗', 'amoxicillin.txt'),
    ('血糖高吃什么药', 'metformin.txt'),
    ('血压高平时要注意什么', 'hypertension.txt'),
]:
    cases.append((q, src, '口语改写'))

q_vecs = embed([q for q, _, _ in cases])

stats = {g: {k: 0 for k in ('tfidf', 'vector', 'hybrid')} for g in ('标注问题', '口语改写')}
for idx, (q, gold, group) in enumerate(cases):
    ts = cosine_similarity(tfidf.transform([cut(q)]), matrix)[0]
    vs = cosine_similarity(q_vecs[idx:idx + 1], chunk_vecs)[0]
    nt, nv = norm(ts), norm(vs)
    hybrid = W_VEC * nv + W_TFIDF * nt
    rank = {
        'tfidf': np.argsort(ts)[::-1][:3],
        'vector': np.argsort(vs)[::-1][:3],
        'hybrid': np.argsort(hybrid)[::-1][:3],
    }
    for mode, top in rank.items():
        if gold in [sources[i] for i in top]:
            stats[group][mode] += 1
    mark = lambda mode: '✓' if gold in [sources[i] for i in rank[mode]] else '✗'
    print('%s %s | TF-IDF %s 向量 %s 混合 %s | gold=%s'
          % (group, q[:18], mark('tfidf'), mark('vector'), mark('hybrid'), gold))

total = {g: sum(1 for _, _, x in cases if x == g) for g in stats}
print('\n| 测试组 | 样本 | TF-IDF | text-embedding-v3 | 混合(0.6/0.4) |')
print('|---|---|---|---|---|')
for g in ('标注问题', '口语改写'):
    s = stats[g]
    print('| %s | %d | %d/%d | %d/%d | %d/%d |'
          % (g, total[g], s['tfidf'], total[g], s['vector'], total[g], s['hybrid'], total[g]))
