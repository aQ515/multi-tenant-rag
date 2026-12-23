"""API 层配置：复用项目根 .env。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(_ROOT, ".env"))


class Settings:
    DATA_DIR = os.path.join(_ROOT, "data")
    UPLOAD_DIR = os.path.join(_ROOT, "uploads")
    INDEX_DIR = os.path.join(_ROOT, "indexes")

    CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "300"))
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "60"))
    TOP_K = int(os.getenv("TOP_K", "8"))

    # 混合检索融合参数（由评测集网格搜索选定）
    # 46 条评测集上网格搜索 6 组权重后选定 0.7/0.3（MRR@10 最优）
    HYBRID_VEC_WEIGHT = float(os.getenv("HYBRID_VEC_WEIGHT", "0.7"))
    HYBRID_TFIDF_WEIGHT = float(os.getenv("HYBRID_TFIDF_WEIGHT", "0.3"))
    # TF-IDF 最低相似度，低于此值的噪声片段不进入融合池
    TFIDF_MIN_SCORE = float(os.getenv("TFIDF_MIN_SCORE", "0.05"))
    # 向量路最低余弦相似度
    VEC_MIN_SCORE = float(os.getenv("VEC_MIN_SCORE", "0.25"))

    # Rerank：装了 cross-encoder 就用，没装降级为规则打分
    RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    RERANK_ENABLED = os.getenv("RERANK_ENABLED", "0") == "1"

    STREAM_CHUNK_DELAY = float(os.getenv("STREAM_CHUNK_DELAY", "0.01"))


settings = Settings()

for d in (settings.DATA_DIR, settings.UPLOAD_DIR, settings.INDEX_DIR):
    os.makedirs(d, exist_ok=True)
