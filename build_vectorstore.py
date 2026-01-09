"""向量库构建脚本（Chroma + DashScope/Ollama Embeddings）

该模块将原有的脚本式流程重构为函数式结构，并提供 `main()` 作为执行入口：

- 加载配置与打印关键信息
- 批量解析 PDF 为元素级文档
- 合并同页元素并清理空白
- 递归切片并过滤复杂元数据
- 检查切片数量上限，添加 `chunk_id` 与 `source_file`
- 向量化并持久化到 Chroma
- 简单检索测试以验证构建质量
"""

import os
import sys
import re
import glob
from itertools import groupby
from typing import List, Tuple

# Set UTF-8 encoding for Windows console
if sys.platform == "win32":
    import io

    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, UnstructuredPDFLoader
from langchain_community.vectorstores.utils import filter_complex_metadata
from model_providers import get_embedding

load_dotenv()

MAX_CHUNK_LIMIT = int(os.getenv("MAX_CHUNK_LIMIT", 100))
MIN_ELEMENT_SIZE = int(os.getenv("MIN_ELEMENT_SIZE", 30))  # 最小元素字符数，过滤页眉/页脚/标题


def clean_text(text: str) -> str:
    """清理文本中的多余空格和空行。

    - 移除行首行尾空格
    - 将多个连续空行替换为单个空行
    - 将多个连续空格替换为单个空格
    """
    # 移除行首行尾空格
    text = text.strip()

    # 替换多个连续空行为单个空行
    text = re.sub(r"\n\s*\n", "\n\n", text)

    # 将多个连续空格替换为单个空格（保留中英文之间的必要空格）
    text = re.sub(r"[ \t]+", " ", text)

    return text


def load_config() -> Tuple[str | None, str, str, int, int, str]:
    """加载并验证基础配置，返回核心参数。

    返回值：
    - `DASHSCOPE_API_KEY`: API Key（DashScope 必须，Ollama 可选）
    - `PDF_FOLDER`: PDF 文件夹路径
    - `CHROMA_DB_PATH`: Chroma 持久化目录
    - `CHUNK_SIZE`: 文本切片大小
    - `CHUNK_OVERLAP`: 文本切片重叠
    - `MODEL_PROVIDER`: 模型供应商

    若缺少 DashScope 的 API_KEY 且使用 dashscope 模式，抛出 ValueError。
    """
    model_provider = os.getenv("MODEL_PROVIDER", "dashscope").lower()
    dashtoken = os.getenv("DASHSCOPE_API_KEY")

    if model_provider == "dashscope" and not dashtoken:
        raise ValueError("请在 .env 文件中设置 DASHSCOPE_API_KEY")

    pdf_folder = os.getenv("PDF_FOLDER", "docs")
    chroma_dir = os.getenv("CHROMA_DB_PATH", "chroma_db")
    chunk_size = int(os.getenv("CHUNK_SIZE", "2200"))
    chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "500"))
    return dashtoken, pdf_folder, chroma_dir, chunk_size, chunk_overlap, model_provider


def print_config(
    pdf_folder: str, chroma_dir: str, chunk_size: int, chunk_overlap: int, model_provider: str, max_limit: int
) -> None:
    """打印关键配置以便运行时核对。"""

    print("=" * 60)
    print("向量库构建配置")
    print("=" * 60)
    print(f"  模型供应商: {model_provider}")
    print(f"  PDF 文件夹: {pdf_folder}")
    print(f"  Chunk 大小: {chunk_size} 字符")
    print(f"  Chunk 重叠: {chunk_overlap} 字符")
    print(f"  向量库路径: {chroma_dir}")
    print(f"  最大 chunk 限制: {max_limit}")
    print("=" * 60)
    print()


def init_embeddings():
    """Initialize embeddings via provider factory (DashScope by default)."""
    return get_embedding()


def load_pdfs(pdf_folder: str) -> List[Document]:
    """批量加载 PDF 文件为元素级 `Document` 列表。

    使用 `UnstructuredPDFLoader(mode="elements", languages=["chi_sim", "eng"])`，
    支持中英文提取并保留标题/段落/表格等元素的类型信息。
    """
    # 先扫描文件，打印找到的 PDF 数量与文件名
    print("[1/6] 扫描 PDF 文件...")
    pattern = os.path.join(pdf_folder, "**/*.pdf")
    pdf_files = glob.glob(pattern, recursive=True)
    if not pdf_files:
        print("  未找到任何 PDF 文件，请检查文件夹路径与扩展名。")
        return []

    print(f"  找到 {len(pdf_files)} 个 PDF 文件：")
    for f in pdf_files:
        # 以相对路径展示，便于阅读
        print(f"    - {os.path.relpath(f, pdf_folder)}")

    print("\n[2/6] 加载 PDF 元素（使用 OCR 支持中英文）...")
    all_docs: List[Document] = []
    total_elements = 0
    total_chars = 0

    for f in pdf_files:
        rel_path = os.path.relpath(f, pdf_folder)
        loader = UnstructuredPDFLoader(f, mode="elements", languages=["chi_sim", "eng"])
        docs = loader.load()
        file_chars = sum(len(d.page_content) for d in docs)
        total_elements += len(docs)
        total_chars += file_chars
        all_docs.extend(docs)
        print(f"  {rel_path}: {len(docs)} 元素, {file_chars} 字符")

    print(f"\n  加载完成，共 {total_elements} 个原始元素, {total_chars} 总字符数")
    return all_docs


def merge_same_page(docs: List[Document]) -> List[Document]:
    """按 `(source, page_number)` 合并同页元素为一个大文档。

    先排序再 `groupby`，并通过 `list(group_list)` 防止迭代器被提前消耗。
    合并后的文档沿用首元素的 `metadata`，`page_content` 为清理后的拼接文本。
    """
    if not docs:
        return []

    print("\n[3/6] 合并同页元素并清理空白...")
    docs.sort(key=lambda x: (x.metadata.get("source", ""), x.metadata.get("page_number", 0)))
    merged_docs: List[Document] = []
    total_before_chars = 0
    total_after_chars = 0
    unique_pages = set()

    for key, group_list in groupby(
        docs, key=lambda x: (x.metadata.get("source", ""), x.metadata.get("page_number", 0))
    ):
        group = list(group_list)
        if not group:
            continue

        source = key[0]
        page_num = key[1]
        unique_pages.add((source, page_num))

        # 过滤掉太短的元素（页眉、页脚、标题等干扰内容）
        meaningful_elements = [d for d in group if d.page_content and len(d.page_content) >= MIN_ELEMENT_SIZE]

        if not meaningful_elements:
            print(f"  警告: 页面 {page_num} 无有效内容，已跳过")
            continue

        # 收集所有有效元素内容
        raw_content = "\n\n".join([d.page_content for d in meaningful_elements])
        total_before_chars += len(raw_content)

        # 清理空白字符
        cleaned_content = clean_text(raw_content)
        total_after_chars += len(cleaned_content)

        if not cleaned_content:
            continue

        sample_meta = group[0].metadata.copy()
        merged_docs.append(Document(page_content=cleaned_content, metadata=sample_meta))

    print(f"  合并后: {len(merged_docs)} 页文档")
    print(
        f"  原始字符数: {total_before_chars}, 清理后: {total_after_chars} (减少 {total_before_chars - total_after_chars} 字符)"
    )
    print(f"  唯一页面数: {len(unique_pages)}")

    return merged_docs


def split_documents(merged_docs: List[Document], chunk_size: int, chunk_overlap: int) -> List[Document]:
    """递归切片合并后的文档，返回切片列表。"""
    print("\n[4/6] 递归切片文档...")
    print(f"  Chunk 大小: {chunk_size}, 重叠: {chunk_overlap}")
    print(f"  分隔符: 段落(\\n\\n) > 句子(\\n) > 中文标点(。！？) > 空格")

    # 统计切分前后的字符数
    total_chars_before = sum(len(doc.page_content) for doc in merged_docs)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", " ", ""],
    )
    chunks = splitter.split_documents(merged_docs)

    # 对每个 chunk 进行清理
    cleaned_chunks = []
    total_chars_after = 0
    for chunk in chunks:
        cleaned_content = clean_text(chunk.page_content)
        if cleaned_content:
            chunk.page_content = cleaned_content
            cleaned_chunks.append(chunk)
            total_chars_after += len(cleaned_content)

    print(f"  切分前总字符: {total_chars_before}")
    print(f"  切分后: {len(cleaned_chunks)} 个 chunks 总字符: {total_chars_after}")

    # 统计 chunk 大小分布
    if cleaned_chunks:
        chunk_sizes = [len(c.page_content) for c in cleaned_chunks]
        avg_size = sum(chunk_sizes) / len(chunk_sizes)
        min_size = min(chunk_sizes)
        max_size = max(chunk_sizes)
        print(f"  Chunk 大小分布: 最小={min_size}, 平均={avg_size:.0f}, 最大={max_size}")

    # 过滤掉太小的 chunks（可能是残留的短文本）
    min_chunk_size = int(os.getenv("MIN_CHUNK_SIZE", 50))
    final_chunks = [c for c in cleaned_chunks if len(c.page_content) >= min_chunk_size]
    removed_small = len(cleaned_chunks) - len(final_chunks)
    if removed_small > 0:
        print(f"  过滤掉 {removed_small} 个过小 chunks（< {min_chunk_size} 字符）")

    return final_chunks


def filter_metadata(chunks: List[Document]) -> List[Document]:
    """过滤复杂/不可序列化的 `metadata` 字段，避免持久化错误。"""
    print("\n[5/6] 过滤复杂 metadata...")
    filtered = filter_complex_metadata(chunks)
    removed = len(chunks) - len(filtered)
    if removed > 0:
        print(f"  移除了 {removed} 个复杂 metadata 字段")
    print(f"  保留 {len(filtered)} 个 chunks")
    return filtered


def enforce_chunk_limit(filtered_chunks: List[Document]) -> None:
    """检查切片数量上限，超限则抛出错误以防止构建过大向量库。"""
    count = len(filtered_chunks)
    print(f"\n  检查 chunk 数量限制: {count}/{MAX_CHUNK_LIMIT}")
    if count > MAX_CHUNK_LIMIT:
        raise ValueError(
            f"chunk 总数 {count} 超过限制 {MAX_CHUNK_LIMIT}！\n建议增大 CHUNK_SIZE 或手动检查 PDF 内容。"
        )
    print(f"  ✓ 通过检查")


def add_chunk_metadata(filtered_chunks: List[Document]) -> None:
    """为每个切片添加 `chunk_id` 与 `source_file`。原地更新，无返回。"""
    print("  添加 chunk_id 和 source_file 元数据...")
    for i, chunk in enumerate(filtered_chunks):
        chunk.metadata["chunk_id"] = i
        if "source" in chunk.metadata:
            chunk.metadata["source_file"] = os.path.basename(chunk.metadata["source"])
    print(f"  ✓ 完成 {len(filtered_chunks)} 个 chunks 的元数据添加")


def build_chroma(filtered_chunks: List[Document], embeddings, chroma_dir: str) -> Chroma:
    """将切片嵌入并持久化到 Chroma，返回 `Chroma` 实例。"""

    print("\n[6/6] 向量化并存入 Chroma...")
    print(f"  向量库路径: {os.path.abspath(chroma_dir)}")

    vectorstore = Chroma.from_documents(
        documents=filtered_chunks, embedding=embeddings, persist_directory=chroma_dir
    )

    count = vectorstore._collection.count()
    print(f"\n{'=' * 60}")
    print("向量库构建完成！")
    print(f"  保存位置: {os.path.abspath(chroma_dir)}")
    print(f"  总 chunk 数量: {count}")
    print(f"{'=' * 60}")

    return vectorstore


def test_retrieval(vectorstore: Chroma, k: int = 5) -> None:
    """执行一次简单检索以验证构建质量，打印前 `k` 条结果预览。"""

    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    test_query = "仿制药一致性评价的进展"
    print(f"\n测试查询：{test_query}")
    results = retriever.invoke(test_query)
    for i, doc in enumerate(results):
        page = doc.metadata.get("page_number", "未知")
        source = doc.metadata.get("source_file", "未知")
        preview = doc.page_content[:300] + "..." if len(doc.page_content) > 300 else doc.page_content
        print(f"\n第 {i+1} 条 → 页码: {page} | 文件: {source}")
        print(preview)


def main() -> None:
    """完整构建流程入口：加载配置、解析文档、切片过滤、构建向量库并测试检索。"""

    load_dotenv()
    dashtoken, pdf_folder, chroma_dir, chunk_size, chunk_overlap, model_provider = load_config()
    print_config(pdf_folder, chroma_dir, chunk_size, chunk_overlap, model_provider, MAX_CHUNK_LIMIT)

    embeddings = init_embeddings()
    docs = load_pdfs(pdf_folder)

    if not docs:
        print("\n未找到 PDF 文件，退出。")
        return

    merged_docs = merge_same_page(docs)
    if not merged_docs:
        print("\n合并后无有效文档，退出。")
        return

    chunks = split_documents(merged_docs, chunk_size, chunk_overlap)
    if not chunks:
        print("\n切分后无有效 chunks，退出。")
        return

    filtered_chunks = filter_metadata(chunks)
    enforce_chunk_limit(filtered_chunks)
    add_chunk_metadata(filtered_chunks)
    vectorstore = build_chroma(filtered_chunks, embeddings, chroma_dir)
    test_retrieval(vectorstore)

    print("\n全部完成！")


if __name__ == "__main__":
    main()
