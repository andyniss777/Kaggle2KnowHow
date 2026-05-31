"""RAG 模块 — 基于 rag 目录的本地检索增强生成

使用 sklearn TfidfVectorizer（零额外依赖，conda 内置），
如 torch 可用则自动升级为 sentence-transformers 语义检索。

两种知识类型：
    - kaggle/    : 从 Kaggle 金银牌方案提炼的方法论
    - scenario/  : 业务场景 know-how（落在 rag/scenarios/**）

流程：
    1. build_index() → 扫描 rag/*/ 所有 .md，分块，TF-IDF 向量化，存入 .rag_index/
  2. query() → 根据 query 检索最相关的 N 个片段，支持按 category 过滤
  3. add_document() → 运行时新增知识条目，自动重建索引

用法:
  from core.rag import KnowledgeBase
  kb = KnowledgeBase()
  kb.build_index()                                # 首次或重建索引
  results = kb.query("num_leaves 弱特征")          # 检索全部
    results = kb.query("调参顺序", category="kaggle")   # 仅检索 kaggle 类别
"""
from __future__ import annotations

import os
import re
import glob
import json
import hashlib
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from core.logger import logger


# 默认路径
DEFAULT_KB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                              "rag")
DEFAULT_INDEX_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "..", ".rag_index")
DEFAULT_REVIEW_QUEUE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                        "..", "rag_review_queue")

# 支持的子类别目录
VALID_CATEGORIES = ("kaggle", "scenario")


def parse_frontmatter(text: str) -> tuple[dict, str]:
    """解析 markdown frontmatter。

    Returns:
        (frontmatter_dict, markdown_body)
    """
    if not text.startswith("---\n"):
        return {}, text

    match = re.match(r'^---\n(.*?)\n---\n?', text, flags=re.DOTALL)
    if not match:
        return {}, text

    raw_frontmatter = match.group(1)
    body = text[match.end():]

    try:
        parsed = yaml.safe_load(raw_frontmatter) or {}
        if not isinstance(parsed, dict):
            parsed = {}
    except Exception:
        parsed = {}

    return parsed, body


def _resolve_kb_dir(kb_dir: str) -> str:
    """若 kb_dir 是子类别，将其解析为 rag 下的实际目录。"""
    if kb_dir == "kaggle":
        return os.path.join(DEFAULT_KB_DIR, "kaggle")
    if kb_dir == "scenario":
        return os.path.join(DEFAULT_KB_DIR, "scenarios")
    return kb_dir


def _category_storage_dir(base_dir: str, category: str, scenario_id: str | None = None) -> str:
    """将逻辑类别映射到物理存储目录。"""
    if category == "kaggle":
        return os.path.join(base_dir, "kaggle")
    if category == "scenario":
        if not scenario_id:
            raise ValueError("category='scenario' 时必须提供 scenario_id")
        return os.path.join(base_dir, "scenarios", scenario_id)
    raise ValueError(f"未知 category: {category}")


def chunk_markdown(text: str, source: str, chunk_size: int = 500,
                   overlap: int = 100) -> list:
    """将 markdown 文本按标题分块，每块不超过 chunk_size 字符

    Args:
        text: markdown 原文
        source: 来源文件路径
        chunk_size: 每块最大字符数
        overlap: 相邻块重叠字符数

    Returns:
        [{"id": str, "text": str, "metadata": {"source": str, "heading": str}}, ...]
    """
    lines = text.split("\n")
    chunks = []
    current_heading = "概述"
    current_section = []
    current_len = 0

    def flush():
        nonlocal current_section, current_len
        if not current_section:
            return
        block = "\n".join(current_section).strip()
        if len(block) < 20:
            current_section = []
            current_len = 0
            return
        sub_blocks = []
        if len(block) > chunk_size:
            parts = re.split(r'(?<=\n)(?=\d\.\s|\*\*|\d{2,})', block)
            buf = ""
            for p in parts:
                if len(buf) + len(p) > chunk_size and buf:
                    sub_blocks.append(buf.strip())
                    overlap_start = max(0, len(buf) - overlap)
                    buf = buf[overlap_start:] + p
                else:
                    buf += "\n" + p
            if buf.strip():
                sub_blocks.append(buf.strip())
        else:
            sub_blocks = [block]

        for i, sb in enumerate(sub_blocks):
            uid = hashlib.md5(f"{source}-{current_heading}-{i}".encode()).hexdigest()[:12]
            chunks.append({
                "id": uid,
                "text": sb,
                "metadata": {
                    "source": source,
                    "heading": current_heading,
                }
            })
        current_section = []
        current_len = 0

    for line in lines:
        heading_match = re.match(r'^(#{1,4})\s+(.+)$', line)
        if heading_match:
            flush()
            current_heading = heading_match.group(2).strip()
            current_section.append(line)
            current_len += len(line)
        else:
            current_section.append(line)
            current_len += len(line)
    flush()

    return chunks


def _get_category_from_source(source: str) -> str:
    """从 source 路径推断所属类别（kaggle / scenario）。

    kaggle/ → kaggle，其余全部归为 scenario（common/、scenarios/ 都属于业务场景 know-how）。
    """
    parts = source.replace("\\", "/").split("/")
    if "kaggle" in parts:
        return "kaggle"
    return "scenario"


class KnowledgeBase:
    """本地知识库 RAG

    支持两种检索后端:
      1. TF-IDF（默认，零额外依赖）
      2. sentence-transformers 语义检索（torch 可用时自动启用）

    支持按 category 过滤（kaggle / scenario），实现多类型知识隔离。

    用法:
        kb = KnowledgeBase()
        kb.build_index()                                # 首次构建
        results = kb.query("调参顺序")                   # 检索全部
        results = kb.query("调参顺序", category="kaggle") # 仅 kaggle
        context = kb.format_results(results)             # 格式化为 prompt 上下文

        # 运行时新增知识
        kb.add_document("产品额度策略", "场景经验：...", category="scenario")
    """

    def __init__(self, kb_dir: str = None, index_dir: str = None):
        # 始终指向 rag 根目录（包含 kaggle/、common/、scenarios/ 等子目录）
        self.kb_dir = os.path.abspath(kb_dir or DEFAULT_KB_DIR)
        self.index_dir = os.path.abspath(index_dir or DEFAULT_INDEX_DIR)
        self.review_queue_dir = os.path.abspath(DEFAULT_REVIEW_QUEUE_DIR)

        # 运行时状态
        self._chunks = []
        self._vectorizer = None
        self._tfidf_matrix = None
        self._semantic_model = None
        self._semantic_embeddings = None
        self._use_semantic = False
        self._scenario_specs = {}

    # ── 向量化后端 ──

    def _detect_semantic_available(self) -> bool:
        """检测 sentence-transformers 是否可用"""
        try:
            import sentence_transformers  # noqa
            try:
                import torch  # noqa
            except (ImportError, OSError):
                return False
            return True
        except ImportError:
            return False

    def _get_semantic_model(self):
        if self._semantic_model is None:
            from sentence_transformers import SentenceTransformer
            self._semantic_model = SentenceTransformer("all-MiniLM-L6-v2")
        return self._semantic_model

    # ── 索引持久化路径 ──

    def _chunks_path(self):
        return os.path.join(self.index_dir, "chunks.json")

    def _tfidf_path(self):
        return os.path.join(self.index_dir, "tfidf_matrix.npz")

    def _vectorizer_path(self):
        return os.path.join(self.index_dir, "vectorizer.json")

    def _vectorizer_pkl_path(self):
        return os.path.join(self.index_dir, "vectorizer.pkl")

    def _semantic_path(self):
        return os.path.join(self.index_dir, "embeddings.npy")

    def _scenario_specs_path(self):
        return os.path.join(self.index_dir, "scenario_specs.json")

    def _index_flag_path(self):
        return os.path.join(self.index_dir, ".indexed")

    # ── 构建索引 ──

    def build_index(self, force: bool = False):
        """扫描 rag 下所有子目录的 markdown 文件，构建向量索引

        Args:
            force: 是否强制重建（即使索引已存在）
        """
        logger.info("=" * 60)
        logger.info("构建知识库索引...")
        logger.info(f"  知识库目录: {self.kb_dir}")
        logger.info(f"  索引目录: {self.index_dir}")
        logger.info("=" * 60)

        index_flag = self._index_flag_path()
        if os.path.exists(index_flag) and not force:
            logger.info("索引已存在，加载缓存...")
            self._load_index()
            return

        # 扫描所有 markdown 文件（递归所有子目录）
        md_files = glob.glob(os.path.join(self.kb_dir, "**/*.md"), recursive=True)
        md_files = [f for f in md_files if os.path.isfile(f)]
        logger.info(f"找到 {len(md_files)} 个 markdown 文件")

        if not md_files:
            logger.warning("未找到知识库文件，跳过索引")
            return

        # 分块
        all_chunks = []
        scenario_specs = {}
        for fpath in sorted(md_files):
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    text = f.read()
                # relative path from kb_dir — 保留子目录信息
                rel_path = os.path.relpath(fpath, self.kb_dir)
                frontmatter, body = parse_frontmatter(text)
                if frontmatter.get("metadata", {}).get("type") == "scenario":
                    scenario_id = frontmatter.get("scenario_id") or Path(rel_path).stem
                    scenario_specs[scenario_id] = {
                        **frontmatter,
                        "source": rel_path,
                    }
                chunks = chunk_markdown(body, rel_path)
                all_chunks.extend(chunks)
                logger.info(f"  {rel_path}: {len(chunks)} 块")
            except Exception as e:
                logger.warning(f"  跳过 {fpath}: {e}")

        if not all_chunks:
            logger.warning("无有效分块")
            return

        logger.info(f"共 {len(all_chunks)} 个文本块，正在向量化...")

        # ── TF-IDF 向量化（始终执行） ──
        logger.info("  [TF-IDF] 构建中...")
        from sklearn.feature_extraction.text import TfidfVectorizer
        self._vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 3),
            analyzer="char_wb",
            strip_accents="unicode",
            sublinear_tf=True,
        )
        texts = [c["text"] for c in all_chunks]
        self._tfidf_matrix = self._vectorizer.fit_transform(texts)

        # ── 语义 embedding（如果 torch 可用） ──
        self._use_semantic = self._detect_semantic_available()
        if self._use_semantic:
            logger.info("  [语义] sentence-transformers 可用，构建语义索引...")
            try:
                model = self._get_semantic_model()
                batch_size = 64
                all_embs = []
                for i in range(0, len(texts), batch_size):
                    batch = texts[i:i + batch_size]
                    emb = model.encode(batch, show_progress_bar=False)
                    all_embs.append(emb)
                self._semantic_embeddings = np.vstack(all_embs)
                logger.info(f"  [语义] 完成: {self._semantic_embeddings.shape}")
            except Exception as e:
                logger.warning(f"  [语义] 构建失败: {e}，回退 TF-IDF")
                self._use_semantic = False
        else:
            logger.info("  [语义] torch 不可用，使用 TF-IDF 检索")

        # 持久化到磁盘
        os.makedirs(self.index_dir, exist_ok=True)

        with open(self._chunks_path(), "w", encoding="utf-8") as f:
            json.dump(all_chunks, f, ensure_ascii=False, indent=2)

        with open(self._scenario_specs_path(), "w", encoding="utf-8") as f:
            json.dump(scenario_specs, f, ensure_ascii=False, indent=2)

        from scipy.sparse import save_npz
        save_npz(self._tfidf_path(), self._tfidf_matrix)

        import joblib
        joblib.dump(self._vectorizer, self._vectorizer_pkl_path())

        if self._use_semantic and self._semantic_embeddings is not None:
            np.save(self._semantic_path(), self._semantic_embeddings)

        with open(index_flag, "w") as f:
            f.write(f"indexed: {len(all_chunks)} chunks\n")

        self._chunks = all_chunks
        self._scenario_specs = scenario_specs
        logger.info(f"索引完成: {len(all_chunks)} 个文本块")
        if scenario_specs:
            logger.info(f"  [scenario specs]: {len(scenario_specs)} 个")

        # 按类别统计
        cat_counts = {}
        for c in all_chunks:
            cat = _get_category_from_source(c["metadata"]["source"])
            cat_counts[cat] = cat_counts.get(cat, 0) + 1
        for cat, cnt in sorted(cat_counts.items()):
            logger.info(f"  [{cat}]: {cnt} 块")

    def _load_index(self):
        """从磁盘加载已构建的索引"""
        import joblib
        from scipy.sparse import load_npz

        if os.path.exists(self._chunks_path()):
            with open(self._chunks_path(), "r", encoding="utf-8") as f:
                self._chunks = json.load(f)

        if os.path.exists(self._scenario_specs_path()):
            with open(self._scenario_specs_path(), "r", encoding="utf-8") as f:
                self._scenario_specs = json.load(f)

        if os.path.exists(self._tfidf_path()):
            self._tfidf_matrix = load_npz(self._tfidf_path())

        pkl_path = self._vectorizer_pkl_path()
        if os.path.exists(pkl_path):
            self._vectorizer = joblib.load(pkl_path)

        if os.path.exists(self._semantic_path()):
            self._semantic_embeddings = np.load(self._semantic_path())
            self._use_semantic = True

        logger.info(f"加载索引: {len(self._chunks)} 个块")

    # ── 检索 ──

    def query(self, query_text: str, n_results: int = 5,
              category: str = None) -> list:
        """检索与 query 最相关的 N 个知识片段

        Args:
            query_text: 查询文本（如"num_leaves 弱特征调参"）
            n_results: 返回结果数
            category: 可选，按类别过滤（"kaggle" / "scenario" / None=全部）

        Returns:
            [{"text": str, "source": str, "heading": str, "distance": float,
              "category": str}, ...]
        """
        # 自动构建 / 加载索引
        if not self._chunks:
            if os.path.exists(self._index_flag_path()):
                self._load_index()
            else:
                self.build_index()

        if not self._chunks or self._tfidf_matrix is None:
            return []

        # 按 category 过滤 chunk 索引
        valid_indices = list(range(len(self._chunks)))
        if category and category in VALID_CATEGORIES:
            valid_indices = [
                i for i in valid_indices
                if _get_category_from_source(self._chunks[i]["metadata"]["source"]) == category
            ]
            if not valid_indices:
                logger.info(f"[RAG] 类别「{category}」无匹配结果")
                return []

        if self._use_semantic and self._semantic_embeddings is not None:
            return self._query_semantic(query_text, n_results, valid_indices)

        return self._query_tfidf(query_text, n_results, valid_indices)

    def _get_chunk_subset(self, valid_indices: list) -> list:
        """根据 valid_indices 过滤 chunks 和矩阵"""
        return valid_indices

    def _query_tfidf(self, query_text: str, n_results: int,
                     valid_indices: list) -> list:
        """TF-IDF 检索"""
        query_vec = self._vectorizer.transform([query_text])
        from sklearn.metrics.pairwise import cosine_similarity as cs
        full_scores = cs(query_vec, self._tfidf_matrix).flatten()

        # 只在 valid_indices 中排序
        subset = [(i, full_scores[i]) for i in valid_indices]
        subset.sort(key=lambda x: x[1], reverse=True)

        output = []
        for idx, score in subset[:n_results]:
            chunk = self._chunks[idx]
            output.append({
                "text": chunk["text"],
                "source": chunk["metadata"]["source"],
                "heading": chunk["metadata"]["heading"],
                "distance": round(float(1 - score), 4),
                "category": _get_category_from_source(chunk["metadata"]["source"]),
            })
        return output

    def _query_semantic(self, query_text: str, n_results: int,
                        valid_indices: list) -> list:
        """语义检索（带 valid_indices 过滤）"""
        model = self._get_semantic_model()
        query_emb = model.encode([query_text])[0]

        # 只计算 valid_indices 中的相似度
        valid_set = set(valid_indices)
        emb_list = [self._semantic_embeddings[i] for i in valid_indices]
        if not emb_list:
            return []
        emb_matrix = np.stack(emb_list, axis=0)
        scores = self._cosine_similarity(query_emb, emb_matrix)
        top_local = np.argsort(scores)[::-1][:n_results]

        output = []
        for local_idx in top_local:
            global_idx = valid_indices[local_idx]
            chunk = self._chunks[global_idx]
            output.append({
                "text": chunk["text"],
                "source": chunk["metadata"]["source"],
                "heading": chunk["metadata"]["heading"],
                "distance": round(float(1 - scores[local_idx]), 4),
                "category": _get_category_from_source(chunk["metadata"]["source"]),
            })
        return output

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a_norm = a / (np.linalg.norm(a) + 1e-12)
        b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
        return np.dot(b_norm, a_norm)

    # ── 格式化 ──

    def format_results(self, results: list, max_chars: int = 2000) -> str:
        """将检索结果格式化为 prompt 上下文

        Args:
            results: query() 的返回值
            max_chars: 最大字符数

        Returns:
            格式化后的文本，可直接拼入 prompt
        """
        parts = []
        total = 0
        for r in results:
            cat_tag = f"[{r.get('category', '?')}]" if r.get('category') else ""
            snippet = f"{cat_tag}[来源: {r['source']} - {r['heading']}]\n{r['text']}\n"
            if total + len(snippet) > max_chars:
                break
            parts.append(snippet)
            total += len(snippet)
        if not parts:
            return ""
        return "\n--- 以下为知识库检索结果 ---\n" + "\n".join(parts) + "\n--- 检索结束 ---\n"

    def retrieve_context(self, query_text: str, n_results: int = 3,
                         max_chars: int = 1500, category: str = None) -> str:
        """快捷方法：查询 + 格式化一步到位

        Args:
            query_text: 查询文本
            n_results: 返回结果数
            max_chars: 最大字符数
            category: 知识类别（"kaggle" / "scenario" / None=全部）

        Returns:
            可直接注入 prompt 的上下文文本
        """
        results = self.query(query_text, n_results=n_results, category=category)
        return self.format_results(results, max_chars=max_chars)

    def get_scenario_specs(self) -> dict:
        """返回所有已注册的 scenario specs。"""
        if not self._chunks and os.path.exists(self._index_flag_path()):
            self._load_index()
        elif not self._chunks:
            self.build_index()
        return self._scenario_specs.copy()

    def get_scenario_spec(self, scenario_id: str) -> dict:
        """返回指定 scenario 的结构化 spec。"""
        return self.get_scenario_specs().get(scenario_id, {}).copy()

    # ── 运行时新增知识（自动学习） ──

    def _write_markdown_document(self, base_dir: str, title: str, content: str,
                                 category: str, source_tag: str,
                                 scenario_id: str | None = None) -> str:
        """写入 markdown 文档到指定目录。"""
        slug = re.sub(r'[^\w一-鿿]+', '_', title)[:60]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{timestamp}_{slug}.md"

        category_dir = _category_storage_dir(base_dir, category, scenario_id=scenario_id)
        save_dir = os.path.join(category_dir, source_tag)
        os.makedirs(save_dir, exist_ok=True)
        fpath = os.path.join(save_dir, filename)

        full_content = f"# {title}\n\n> 来源: {source_tag} | 时间: {timestamp}\n\n{content}"
        with open(fpath, "w", encoding="utf-8") as f:
            f.write(full_content)

        return fpath

    def stage_document(self, title: str, content: str, category: str = "scenario",
                       source_tag: str = "pending_review",
                       scenario_id: str | None = None) -> str:
        """写入 review queue，等待用户确认后再进入 RAG。"""
        if category not in VALID_CATEGORIES:
            raise ValueError(f"category 必须是 {VALID_CATEGORIES}，收到: {category}")
        if category == "scenario" and not scenario_id:
            raise ValueError("stage_document 在 scenario 类别下必须提供 scenario_id")

        fpath = self._write_markdown_document(
            self.review_queue_dir, title, content, category, source_tag,
            scenario_id=scenario_id)
        logger.info(f"📝 [RAG Review Queue] 候选知识已暂存: {fpath} ({len(content)} 字符)")
        return fpath

    def add_document(self, title: str, content: str, category: str = "scenario",
                     source_tag: str = "auto_collected", confirmed: bool = False,
                     scenario_id: str | None = None) -> str:
        """新增知识条目。

        未确认时进入 review queue；只有 confirmed=True 才真正写入 RAG 并重建索引。

        Args:
            title: 文档标题（用作文件名）
            content: markdown 格式的正文
            category: 目标类别（"kaggle" / "scenario"）
            source_tag: 来源标记（如 "auto_collected", "conversation"）

        Returns:
            保存的文件路径（可能位于 review queue 或 rag）
        """
        if category not in VALID_CATEGORIES:
            raise ValueError(f"category 必须是 {VALID_CATEGORIES}，收到: {category}")
        if category == "scenario" and not scenario_id:
            raise ValueError("add_document 在 scenario 类别下必须提供 scenario_id")

        if not confirmed:
            return self.stage_document(title, content, category=category,
                                       source_tag=source_tag,
                                       scenario_id=scenario_id)

        fpath = self._write_markdown_document(
            self.kb_dir, title, content, category, source_tag,
            scenario_id=scenario_id)
        logger.info(f"📝 [RAG] 已确认知识已保存: {fpath} ({len(content)} 字符)")

        # 重建索引
        self.build_index(force=True)

        return fpath

    def add_from_conversation(self, title: str, content: str,
                              category: str = "scenario",
                              confirmed: bool = False,
                              scenario_id: str | None = None) -> str:
        """从对话中保存好的想法到知识库

        与 add_document 相同，但 source_tag 固定为 "conversation"，
        方便追踪哪些知识点来自用户沟通。
        """
        return self.add_document(title, content, category=category,
                     source_tag="conversation", confirmed=confirmed,
                     scenario_id=scenario_id)

    def list_categories(self) -> dict:
        """列出知识库中各类别统计"""
        if not self._chunks:
            if os.path.exists(self._index_flag_path()):
                self._load_index()
            else:
                self.build_index()

        result = {}
        for cat in VALID_CATEGORIES:
            if cat == "kaggle":
                files = glob.glob(os.path.join(self.kb_dir, "kaggle", "**/*.md"),
                                  recursive=True)
            else:
                files = glob.glob(os.path.join(self.kb_dir, "common", "**/*.md"),
                                  recursive=True)
                files += glob.glob(os.path.join(self.kb_dir, "scenarios", "**/*.md"),
                                   recursive=True)
            result[cat] = len(files)

        return result
