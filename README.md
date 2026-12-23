# 企业私有知识库 Agent

面向多租户的文档问答服务：各用户上传自己的 txt / md / pdf，系统后台解析入库，
检索与问答按用户隔离，仅基于该用户的文档生成回答。

## 一、功能

- 文件拖拽上传、列表管理（按 `user_id` 隔离）
- 后台异步解析：切分 → 向量化 → 入库
- 混合检索：TF-IDF（字面）+ Embedding（语义）两路融合
- Rerank 重排：CrossEncoder 可选；未启用时按查询词覆盖度打分
- SSE 流式回答，带来源引用

## 二、架构

```
浏览器（单文件页面）
   │  POST /api/upload      上传文件
   │  POST /chat  (SSE)     问答
   ▼
FastAPI  ── BackgroundTasks（异步切分入库）
   │
   ▼
混合检索  ├─ TF-IDF（jieba 分词）
          └─ Embedding（text2vec-base-chinese）
              ↓ 融合 + Rerank
   ▼
大模型生成（百炼 / DeepSeek，仅基于检索片段）
   ▼
本地索引：uploads/（原文件） + indexes/state.json（片段、向量、归属）
```

## 三、快速开始

### 1. 依赖

| 依赖 | 用途 |
|---|---|
| Python 3.13 | 运行环境 |
| sentence-transformers | Embedding 模型（首次运行下载，约 300 MB） |
| 百炼 API Key | 生成回答 |

### 2. 安装

```powershell
cd multi-tenant-rag
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt -i https://pypi.org/simple
pip install -r requirements-api.txt -i https://pypi.org/simple
```

首次运行需要下载 embedding 模型 `shibing624/text2vec-base-chinese`。国内设置镜像：

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
```

### 3. 配置

项目根目录建 `.env`（已加入 `.gitignore`）：

```ini
OPENAI_API_KEY=sk-你的key
OPENAI_BASE_URL=https://你的接口地址/v1
LLM_MODEL=qwen-plus
RERANK_ENABLED=0
```

- `RERANK_ENABLED=1` 时启用 CrossEncoder 重排（首次需下载模型）；默认 0 用规则打分。
- 可选检索参数：`HYBRID_VEC_WEIGHT`（默认 0.7）、`HYBRID_TFIDF_WEIGHT`（0.3）、
  `TFIDF_MIN_SCORE`（0.05）、`VEC_MIN_SCORE`（0.25）、`TOP_K`（8）。
- `HF_ENDPOINT` 可写进 `.env` 或系统环境变量，避免每次设置。

### 4. 启动

```powershell
python main.py
```

或：

```powershell
python -m uvicorn backend.main:app --port 8003
```

浏览器打开 `http://localhost:8003`。

### 5. Docker 方式（可选）

```powershell
docker compose up -d --build
```

访问 `http://localhost:8003`。`.env` 会被自动读取，不会进镜像。

## 四、接口

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/upload` | 上传文件，后台解析（支持 txt / md / pdf） |
| GET | `/api/docs` | 文档列表（按 `user_id` 过滤） |
| DELETE | `/api/docs/{id}` | 删除文档 |
| POST | `/chat` | SSE 流式问答 |
| GET | `/api/health` | 探活 |

`POST /chat` 请求体：

```json
{"question": "年假怎么算", "user_id": "default"}
```

SSE 事件：`stage`（阶段进度）→ `token`（逐字回答）→ `done`（来源与命中数）。

## 五、目录

```
chunk.py              # 文本切分（保留）
embedding.py          # 向量化（保留）
retriever.py          # TF-IDF 检索（保留，用于混合检索）
vector_store.py       # 向量检索（保留）
generator.py          # 拼 prompt + 调模型（保留）
doc_loader.py         # 文件读取（保留）
eval.py               # 早期 TF-IDF vs Embedding 单路对比（保留）
eval_metrics.py       # 评测：Recall@5/MRR@10/nDCG@10、权重网格、延迟
test_questions.txt    # 46 条评测集（标准问法 + 口语化改写）
data/                 # 27 篇企业制度示例文档（HR/行政/财务/IT/安全/法务）
backend/
├── main.py           # FastAPI 应用与接口
├── config.py         # 配置
├── store.py          # 多租户文档与索引存储
├── pipeline.py       # 混合检索 + Rerank
└── static/index.html # 前端页面
uploads/              # 上传的原文件（运行时生成）
indexes/              # 索引与向量（运行时生成）
```

## 六、检索实现

混合检索把两路结果归一化后加权融合（向量 0.7 / 字面 0.3），再按 Rerank 分数取 top-k。
融合前按各自阈值过滤低分噪声片段（向量 0.25 / TF-IDF 0.05），并对每路做 min-max
归一化——早期版本用 `score/max` 等比缩放，会把 TF-IDF 里相似度仅 0.02 的噪声片段
放大并挤进候选池，实测曾导致混合检索反而低于单路。

Rerank 有两种模式：
- `RERANK_ENABLED=1`：用 CrossEncoder 对查询与片段的相关性打分；
- `RERANK_ENABLED=0`：按查询词在片段中的覆盖度结合检索分数打分。

片段按 `user_id` 存在 `indexes/state.json` 的对应分组下，检索只取当前用户的数据。

### 评测集与运行方式

```powershell
python eval_metrics.py
```

`eval_metrics.py` 直接调用 `backend.pipeline` 的 `fuse_hits` / `rerank`，
保证评测的就是线上实现。指标为文档级 Recall@5、MRR@10、nDCG@10，
并输出单路/混合对比、Rerank 前后、权重网格搜索与检索延迟。

| 项目 | 数值 |
|---|---|
| 示例语料 | 27 篇企业制度文档，约 1.7 万字，切出 85 个 chunk（300 字/60 字重叠） |
| 测试集 | 46 条（19 条标准问法 + 27 条口语化/同义改写） |
| Embedding | `shibing624/text2vec-base-chinese` |

### 评测驱动：为什么要混合检索

| 检索方案 | 全体 46 题 Recall@5 | 口语化 27 题 Recall@5 |
|---|---|---|
| TF-IDF 单路 | 84.8%（39/46） | **74.1%（20/27）** |
| Embedding 单路 | 97.8%（45/46） | 96.3%（26/27） |
| 混合 0.7/0.3 + Rerank | **97.8%（45/46）** | **96.3%（26/27）** |

标准问法 19 题三种方案全部召回。失败集中在口语化改写：制度原文写
「带薪年休假」，用户问「年假怎么算」；原文写「IT 服务台报修」，用户问
「电脑坏了找谁修」——jieba 切词后无字面交集，TF-IDF 召回失败，
Embedding 通过语义相似把片段补回。混合检索在保留字面精确匹配能力的同时
修复了这类失配，口语化子集 Recall@5 从 74.1% 提升到 96.3%。

### 融合权重网格搜索

在 46 条评测集上跑了 6 组权重（含两个单路端点），指标随权重变化明显：

| 向量 / TF-IDF | Recall@5 | MRR@10 | nDCG@10 |
|---|---|---|---|
| 0.0 / 1.0（纯字面） | 93.5% | 0.852 | 0.878 |
| 0.3 / 0.7 | 95.7% | 0.867 | 0.900 |
| 0.5 / 0.5 | 97.8% | 0.901 | 0.926 |
| 0.6 / 0.4 | 97.8% | 0.938 | 0.953 |
| **0.7 / 0.3（选定）** | **97.8%** | **0.949** | **0.961** |
| 1.0 / 0.0（纯向量） | 97.8% | 0.927 | 0.945 |

Recall@5 在 0.5 之后饱和，靠 MRR@10 区分排序质量，选定 0.7/0.3。
权重与阈值均可通过 `.env` 覆盖（`HYBRID_VEC_WEIGHT` 等）。

### Rerank 前后与延迟

- 降级规则 Rerank 在选定权重下 MRR@10 0.949 → 0.949、nDCG@10 0.961 → 0.961，
  即未带来额外提升；它主要作为 CrossEncoder 未启用时的兜底，实测结论已如实记录，
  不为凑数字包装效果。
- 单次检索（两路召回 + 融合 + Rerank，含 query 向量化）本机实测
  P50 约 58 ms、P95 约 65 ms；不含大模型生成的端到端首字延迟。

## 七、已知限制

- 上传内容存本地文件和 JSON，不适合多实例部署；
- PDF 只做纯文本抽取，扫描件（图片型）需要额外的 OCR；
- 评测集 46 条为自建小规模闭集，指标只用于方案对比，不代表线上真实分布；
- Rerank 默认关闭 CrossEncoder，规则版实测对排序无提升；
- 未配置 Key 时问答会返回生成失败，但检索与来源仍可用。
