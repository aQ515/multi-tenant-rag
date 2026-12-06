# -*- coding: utf-8 -*-
"""离线评测：TF-IDF 单路 top-3 命中率 + 口语问法探测（不依赖向量模型）。

用法：python eval_colloquial.py

- 语料：data/*.txt，按 chunk.split_text(200/50) 切分
- 问题：test_questions.txt（9 条，带 gold 文档名）
- 指标：top-3 是否命中 gold 文档
- 额外：构造同义词失配探测（把问题里的规范词换成口语说法）
"""
import io
import os
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import jieba
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import chunk as chunk_mod


def cut(t):
    return ' '.join(jieba.cut(t))


docs = []
for name in sorted(os.listdir(os.path.join(ROOT, 'data'))):
    if name.endswith('.txt'):
        with open(os.path.join(ROOT, 'data', name), encoding='utf-8') as f:
            docs.append({'content': f.read(), 'source': name})
chunks = chunk_mod.build_chunks(docs)
print('文档 %d 篇 -> 片段 %d 个' % (len(docs), len(chunks)))

vec = TfidfVectorizer()
matrix = vec.fit_transform([cut(c['text']) for c in chunks])


def search(q, topk=3):
    sims = cosine_similarity(vec.transform([cut(q)]), matrix)[0]
    order = sims.argsort()[::-1][:topk]
    return [chunks[i] for i in order], [float(sims[i]) for i in order]


cases = []
with open(os.path.join(ROOT, 'test_questions.txt'), encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        q, src = line.split()
        cases.append((q, src))

hit = 0
for q, src in cases:
    got, _ = search(q)
    srcs = [c['source'] for c in got]
    ok = src in srcs
    hit += ok
    print('%s %-28s gold=%s got=%s' % ('✓' if ok else '✗', q[:26], src, ','.join(srcs)))
print('TF-IDF top-3 命中 %d/%d' % (hit, len(cases)))

# 同义词失配探测：把「头痛/头疼」这类换成口语说法
probes = [
    ('头疼的时候吃布洛芬可以吗', 'ibuprofen.txt'),
    ('肚子疼能吃阿莫西林吗', 'amoxicillin.txt'),
    ('血糖高吃什么药', 'metformin.txt'),
    ('血压高平时要注意什么', 'hypertension.txt'),
]
print('\n--- 同义词/口语探测 ---')
ph = 0
for q, src in probes:
    got, _ = search(q)
    srcs = [c['source'] for c in got]
    ok = src in srcs
    ph += ok
    print('%s %-24s gold=%s got=%s' % ('✓' if ok else '✗', q, src, ','.join(srcs)))
print('口语问法 top-3 命中 %d/%d' % (ph, len(probes)))
