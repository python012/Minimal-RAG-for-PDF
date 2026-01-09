import os
from dotenv import load_dotenv
from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_community.document_loaders import DirectoryLoader


def load_pdf_documents(pdf_folder: str) -> list:
    """
    从指定文件夹批量加载所有 PDF 文档。

    使用 UnstructuredPDFLoader 的 "elements" 模式提取结构化内容（标题、段落、表格等）。
    支持中文和英文识别。

    参数：
        pdf_folder (str): 包含 PDF 文件的文件夹路径。

    返回：
        list: 包含所有提取的文档元素的列表，每个元素都有 page_content 和 metadata。

    示例：
        >>> docs = load_pdf_documents("docs")
        >>> print(f"加载了 {len(docs)} 个元素")
    """

    loader = DirectoryLoader(
        pdf_folder,
        glob="**/*.pdf",
        loader_cls=UnstructuredPDFLoader,
        loader_kwargs={"mode": "elements", "languages": ["chi_sim", "eng"]},
    )
    print("正在加载 PDF 文件...")
    docs = loader.load()
    return docs


def estimate_embedding_tokens(docs: list) -> dict:
    """
    估算对所有文档进行嵌入处理需要消耗的 token 数量。

    根据阿里 DashScope text-embedding-v4 模型的计价规则：
    - 中文：按字符数计算，约 1 字符 ≈ 0.5~1 个 token
    - 英文：按单词数计算，约 1 单词 ≈ 1 个 token
    - 简化估算：总字符数 * 0.75（中英混合平均）

    参数：
        docs (list): 包含文档元素的列表。

    返回：
        dict: 包含总字符数、估算 token 数、预期消耗的字段。

    示例：
        >>> docs = load_pdf_documents("docs")
        >>> stats = estimate_embedding_tokens(docs)
        >>> print(f"总字符数: {stats['total_chars']}, 估算 token: {stats['estimated_tokens']}")
    """

    total_chars = sum(len(doc.page_content) for doc in docs)

    # 根据 DashScope text-embedding-v4 定价规则估算
    # 中英混合文本平均每字符约 0.75 token
    estimated_tokens = int(total_chars * 0.75)

    # DashScope text-embedding-v4 的计价（参考阿里官方文档）
    # 假设：100万 tokens ≈ ¥0.05（具体价格可能变化，需查询官方）
    cost_per_million_tokens = 0.05
    estimated_cost = (estimated_tokens / 1_000_000) * cost_per_million_tokens

    return {
        "total_docs": len(docs),
        "total_chars": total_chars,
        "estimated_tokens": estimated_tokens,
        "estimated_cost_yuan": round(estimated_cost, 6),
    }


def display_documents_preview(docs: list, num_preview: int = 10) -> None:
    """
    打印已加载文档的基本信息和预览。

    显示总元素数、前 N 个元素的类型、页码、文件名和内容预览。

    参数：
        docs (list): 包含文档元素的列表（由 load_pdf_documents 返回）。
        num_preview (int, 可选): 要显示的预览元素数量，默认为 10。

    返回：
        None

    示例：
        >>> docs = load_pdf_documents("docs")
        >>> display_documents_preview(docs, num_preview=5)
    """

    print(f"\n总共加载了 {len(docs)} 个元素（包括标题、段落、表格等）")
    print("\n前 {0} 个元素的预览：\n{1}".format(num_preview, "-" * 50))

    for i, doc in enumerate(docs[:num_preview]):
        # doc.page_content 是提取的文本内容
        # doc.metadata 包含来源、页码、元素类型等
        element_type = doc.metadata.get(
            "category", "Unknown"
        )  # Unstructured 会标注 Title, NarrativeText, Table 等
        page = doc.metadata.get("page_number", "N/A")
        source = os.path.basename(doc.metadata.get("source", ""))

        print(f"[{i+1}] 类型: {element_type} | 页码: {page} | 文件: {source}")
        print(f"内容预览: {doc.page_content[:200]}...")  # 只打印前200字符，避免太长
        print("-" * 30)

    print("\n解析完成！如果中文显示正常、标题/表格被正确分开，说明这一步成功了。")


def main() -> None:
    """
    主函数：协调 PDF 加载和预览的整个流程。

    流程：
        1. 加载 .env 文件中的配置
        2. 从 docs 文件夹加载所有 PDF 文档
        3. 显示加载结果和文档预览
        4. 估算全部文档嵌入需要的 token 消耗

    返回：
        None
    """

    # 加载 .env 文件
    load_dotenv()

    # 设置 PDF 文件夹路径
    pdf_folder = "docs"  # 确保 PDF 文件放在这里，比如 docs/your_big_pdf.pdf

    # 加载文档
    docs = load_pdf_documents(pdf_folder)

    # 显示预览信息
    display_documents_preview(docs)

    # 估算嵌入 token 消耗
    print("\n" + "=" * 50)
    print("📊 嵌入消耗估算 (DashScope text-embedding-v4)")
    print("=" * 50)

    stats = estimate_embedding_tokens(docs)
    print(f"📄 总文档数量：{stats['total_docs']} 个")
    print(f"📝 总字符数：{stats['total_chars']:,} 字符")
    print(f"🔢 估算 Token 数：{stats['estimated_tokens']:,} tokens")
    print(f"💰 预期消耗（参考价格）：¥{stats['estimated_cost_yuan']}")
    print("=" * 50)
    print("💡 提示：以上估算基于 DashScope text-embedding-v4 的参考计价")
    print("   实际价格可能因 API 调用方式、包年包月等因素而异")
    print("   详见：https://bailian.console.aliyun.com/?tab=model#/model-market/detail/text-embedding-v4")
    print("=" * 50)


if __name__ == "__main__":
    main()
