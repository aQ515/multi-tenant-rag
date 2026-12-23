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
eval.py               # 检索评测脚本（保留）
data/                 # 企业制度示例文档（考勤休假/差旅报销/信息安全/入职离职）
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

混合检索把两路结果归一化后加权融合（向量 0.6 / 字面 0.4），再按 Rerank 分数取 top-k。

Rerank 有两种模式：
- `RERANK_ENABLED=1`：用 CrossEncoder 对查询与片段的相关性打分；
- `RERANK_ENABLED=0`：按查询词在片段中的覆盖度结合检索分数打分。

片段按 `user_id` 存在 `indexes/state.json` 的对应分组下，检索只取当前用户的数据。

### 评测驱动：为什么要混合检索

`eval.py` 在 `test_questions.txt`（9 条，含标准问法与口语化改写）上对比单路召回：

- TF-IDF（字面）命中 **8/9**；Embedding（语义）命中 **9/9**。
- 唯一漏检的是口语化问法「年假怎么算」：制度原文写的是「带薪年休假」，
  jieba 切词后「年假」与「带薪年休假」无字面交集，TF-IDF 召回失败；
  Embedding 通过语义相似把对应片段补回。
- 据此引入 TF-IDF + Embedding 双路混合检索，修复这类同义/口语化字面失配。

## 七、已知限制

- 上传内容存本地文件和 JSON，不适合多实例部署；
- PDF 只做纯文本抽取，扫描件（图片型）需要额外的 OCR；
- 混合检索的权重是固定值，没有针对具体文档集调优；
- 未配置 Key 时问答会返回生成失败，但检索与来源仍可用。
