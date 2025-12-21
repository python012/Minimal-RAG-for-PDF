"""向量库构建脚本（Chroma + DashScope Embeddings）

该模块将原有的脚本式流程重构为函数式结构，并提供 `main()` 作为执行入口：

- 加载配置与打印关键信息
- 批量解析 PDF 为元素级文档
- 合并同页元素以保持语义连续
- 递归切片并过滤复杂元数据
- 检查切片数量上限，添加 `chunk_id` 与 `source_file`
- 向量化并持久化到 Chroma
- 简单检索测试以验证构建质量
"""

import os
import glob
from itertools import groupby
from typing import List, Tuple

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, UnstructuredPDFLoader
from langchain_community.embeddings.dashscope import DashScopeEmbeddings
from langchain_community.vectorstores.utils import filter_complex_metadata

load_dotenv()

MAX_CHUNK_LIMIT = int(os.getenv("MAX_CHUNK_LIMIT", 100))


def load_config() -> Tuple[str, str, str, int, int]:
    """加载并验证基础配置，返回核心参数。

    返回值：
    - `DASHSCOPE_API_KEY`: 阿里云 DashScope API Key（必须）
    - `PDF_FOLDER`: PDF 文件夹路径
    - `CHROMA_DB_PATH`: Chroma 持久化目录
    - `CHUNK_SIZE`: 文本切片大小
    - `CHUNK_OVERLAP`: 文本切片重叠

    若缺少 `DASHSCOPE_API_KEY`，抛出 `ValueError`。
    """

    dashtoken = os.getenv("DASHSCOPE_API_KEY")
    if not dashtoken:
        raise ValueError("请在 .env 文件中设置 DASHSCOPE_API_KEY")

    pdf_folder = os.getenv("PDF_FOLDER", "docs")
    chroma_dir = os.getenv("CHROMA_DB_PATH", "chroma_db")
    chunk_size = int(os.getenv("CHUNK_SIZE", "2200"))
    chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "500"))
    return dashtoken, pdf_folder, chroma_dir, chunk_size, chunk_overlap


def print_config(pdf_folder: str, chroma_dir: str, chunk_size: int, chunk_overlap: int) -> None:
    """打印关键配置以便运行时核对。"""

    print("配置加载成功：")
    print(f"  PDF 文件夹: {pdf_folder}")
    print(f"  Chunk 大小: {chunk_size} 字符")
    print(f"  Chunk 重叠: {chunk_overlap} 字符")
    print(f"  向量库路径: {chroma_dir}")
    print(f"  最大 chunk 限制: {MAX_CHUNK_LIMIT}\n")


def init_embeddings() -> DashScopeEmbeddings:
    """初始化 DashScope 的文本嵌入模型。"""
    return DashScopeEmbeddings(model="text-embedding-v4")


def load_pdfs(pdf_folder: str) -> List[Document]:
    """批量加载 PDF 文件为元素级 `Document` 列表。

    使用 `UnstructuredPDFLoader(mode="elements", languages=["chi_sim", "eng"])`，
    支持中英文提取并保留标题/段落/表格等元素的类型信息。
    """

    # 先扫描文件，打印找到的 PDF 数量与文件名
    print("正在扫描 PDF 文件...")
    pattern = os.path.join(pdf_folder, "**/*.pdf")
    pdf_files = glob.glob(pattern, recursive=True)
    if not pdf_files:
        print("未找到任何 PDF 文件，请检查文件夹路径与扩展名。\n")
    else:
        print(f"找到 {len(pdf_files)} 个 PDF 文件：")
        for f in pdf_files:
            # 以相对路径展示，便于阅读
            print(f"  - {os.path.relpath(f, pdf_folder)}")
        print("")

    print("正在加载 PDF 元素...")
    loader = DirectoryLoader(
        pdf_folder,
        glob="**/*.pdf",
        loader_cls=UnstructuredPDFLoader,
        loader_kwargs={"mode": "elements", "languages": ["chi_sim", "eng"]},
    )
    docs = loader.load()
    print(f"加载完成，共 {len(docs)} 个原始元素")
    return docs


def merge_same_page(docs: List[Document]) -> List[Document]:
    """按 `(source, page_number)` 合并同页元素为一个大文档。

    先排序再 `groupby`，并通过 `list(group_list)` 防止迭代器被提前消耗。
    合并后的文档沿用首元素的 `metadata`，`page_content` 为去空白拼接。"""

    print("正在合并同页元素并切片...")
    docs.sort(key=lambda x: (x.metadata.get("source", ""), x.metadata.get("page_number", 0)))
    merged_docs: List[Document] = []
    for key, group_list in groupby(
        docs, key=lambda x: (x.metadata.get("source", ""), x.metadata.get("page_number", 0))
    ):
        group = list(group_list)
        if not group:
            continue
        page_content = "\n\n".join([d.page_content.strip() for d in group if d.page_content.strip()])
        if not page_content:
            continue
        sample_meta = group[0].metadata.copy()
        merged_docs.append(Document(page_content=page_content, metadata=sample_meta))
    print(f"合并后每页一个大文档，共 {len(merged_docs)} 个")
    return merged_docs


def split_documents(merged_docs: List[Document], chunk_size: int, chunk_overlap: int) -> List[Document]:
    """递归切片合并后的文档，返回切片列表。"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", " ", ""],
    )
    return splitter.split_documents(merged_docs)


def filter_metadata(chunks: List[Document]) -> List[Document]:
    """过滤复杂/不可序列化的 `metadata` 字段，避免持久化错误。"""
    print("正在过滤复杂 metadata...")
    return filter_complex_metadata(chunks)


def enforce_chunk_limit(filtered_chunks: List[Document]) -> None:
    """检查切片数量上限，超限则抛出错误以防止构建过大向量库。"""
    count = len(filtered_chunks)
    print(f"切片与过滤完成，共 {count} 个 chunk")
    if count > MAX_CHUNK_LIMIT:
        raise ValueError(
            f"chunk 总数 {count} 超过限制 {MAX_CHUNK_LIMIT}！\n建议增大 CHUNK_SIZE 或手动检查 PDF 内容。"
        )


def add_chunk_metadata(filtered_chunks: List[Document]) -> None:
    """为每个切片添加 `chunk_id` 与 `source_file`。原地更新，无返回。"""
    print("正在添加 chunk_id 和 source_file...")
    for i, chunk in enumerate(filtered_chunks):
        chunk.metadata["chunk_id"] = i
        if "source" in chunk.metadata:
            chunk.metadata["source_file"] = os.path.basename(chunk.metadata["source"])


def build_chroma(filtered_chunks: List[Document], embeddings: DashScopeEmbeddings, chroma_dir: str) -> Chroma:
    """将切片嵌入并持久化到 Chroma，返回 `Chroma` 实例。"""

    print("正在向量化并存入 Chroma...")
    vectorstore = Chroma.from_documents(
        documents=filtered_chunks, embedding=embeddings, persist_directory=chroma_dir
    )
    print(f"\n向量库构建完成！")
    print(f"保存位置：{os.path.abspath(chroma_dir)}")
    print(f"总 chunk 数量：{vectorstore._collection.count()}")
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
    dashtoken, pdf_folder, chroma_dir, chunk_size, chunk_overlap = load_config()
    print_config(pdf_folder, chroma_dir, chunk_size, chunk_overlap)

    embeddings = init_embeddings()
    docs = load_pdfs(pdf_folder)
    merged_docs = merge_same_page(docs)
    chunks = split_documents(merged_docs, chunk_size, chunk_overlap)
    filtered_chunks = filter_metadata(chunks)
    enforce_chunk_limit(filtered_chunks)
    add_chunk_metadata(filtered_chunks)
    vectorstore = build_chroma(filtered_chunks, embeddings, chroma_dir)
    test_retrieval(vectorstore)
    print("\n全部完成！")


if __name__ == "__main__":
    main()
