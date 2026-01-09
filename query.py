"""Chroma 向量库调试脚本

本脚本提供两个主要能力：
- `similarity_search`：基于关键词/问题进行相似度检索并打印预览
- `print_chunk_detail`：按 `chunk_id` 查看完整内容与嵌入向量前 10 维

与生产应用解耦：初始化、交互循环均在 `main()` 中执行；
作为模块导入时不会访问向量库或环境变量，便于复用函数。
"""

import os
from typing import Any
from dotenv import load_dotenv
from langchain_chroma import Chroma
from model_providers import get_embedding

# ==================== 配置 ====================
CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "chroma_db")


def _init_chroma() -> tuple[Any, Chroma, Any, int]:
    """初始化 Chroma 向量库资源。

    返回值包含：
    - embeddings: DashScopeEmbeddings 实例（`text-embedding-v4`）
    - vectorstore: Chroma 实例（绑定持久化目录）
    - collection: Chroma 内部集合句柄（用于底层 get/count 操作）
    - total_chunks: 当前集合内文档切片数量

    说明：此函数仅在运行脚本时调用，避免导入时触发外部依赖。
    """
    # Provider-specific envs are validated inside get_embedding()
    if not os.path.exists(CHROMA_DB_PATH):
        raise FileNotFoundError(f"未找到向量库文件夹：{CHROMA_DB_PATH}")

    print("正在加载 Chroma 向量数据库...")
    embeddings = get_embedding()
    vectorstore = Chroma(persist_directory=CHROMA_DB_PATH, embedding_function=embeddings)
    collection = vectorstore._collection
    total_chunks = int(collection.count())  # 确保是 Python int 类型
    print(f"加载成功！数据库中共有 {total_chunks} 个 chunk\n")
    print("=" * 80)
    return embeddings, vectorstore, collection, total_chunks


# ==================== 辅助函数 ====================
def print_chunk_detail(collection: Any, chunk_id: int) -> None:
    """按 `chunk_id` 打印一个切片的详细信息。

    参数：
    - collection: Chroma 集合句柄（`vectorstore._collection`），用于底层 `get()` 调用。
    - chunk_id: 目标切片的整数 ID（来源于构建阶段的顺序标注）。

    行为：
    - 查询并打印来源文件、页码、元素类型、向量维度及前 10 个值。
    - 打印完整文本内容，便于核查切片质量与边界。

    安全性：
    - 在访问任何返回列表之前，检测 `ids/documents/metadatas/embeddings` 是否存在，
      以避免 `None` 或空列表导致的下标访问错误（Pylance 类型安全）。
    """
    data = collection.get(
        where={"chunk_id": chunk_id},
        include=["documents", "metadatas", "embeddings"],
    )

    if (
        len(data["ids"]) == 0
        or len(data["documents"]) == 0
        or len(data["metadatas"]) == 0
        or len(data["embeddings"]) == 0
    ):
        print(f"未找到 chunk_id = {chunk_id}")
        return

    doc = data["documents"][0]
    meta = data["metadatas"][0]
    embedding = data["embeddings"][0]

    print(f"\n🔍 找到 chunk_id = {chunk_id}")
    print(f"来源文件：{meta.get('source_file', '未知')}")
    print(f"页码：{meta.get('page_number', '未知')}")
    print(f"元素类型：{meta.get('category', '未知')}")
    print(f"向量维度：{len(embedding)}")
    print(f"向量前10个值：{embedding[:10]}")

    print("\n" + "-" * 80)
    print("完整内容：")
    print("-" * 80)
    print(doc.strip())
    print("-" * 80)


def similarity_search(vectorstore: Chroma, query: str, k: int = 5) -> None:
    """执行相似度检索并打印前 `k` 条结果。

    参数：
    - vectorstore: Chroma 向量库检索器（支持 `similarity_search_with_score`）。
    - query: 用户输入的关键词或问题。
    - k: 返回结果数量（默认 5）。

    输出包括：chunk_id、相似度分数、来源文件/页码，以及最多 400 字符的内容预览。
    """
    print(f"\n正在搜索：'{query}'")
    docs = vectorstore.similarity_search_with_score(query, k=k)
    print(f"\n找到 {len(docs)} 个相关 chunk：\n")
    for i, (doc, score) in enumerate(docs, 1):
        page = doc.metadata.get("page_number", "未知")
        source = doc.metadata.get("source_file", "未知")
        chunk_id = doc.metadata.get("chunk_id", "未知")
        preview = (
            doc.page_content.strip()[:400] + "..."
            if len(doc.page_content) > 400
            else doc.page_content.strip()
        )
        print(f"第 {i} 条 [chunk_id: {chunk_id}] | 相似度分数: {score:.4f}")
        print(f"来源：{source} 第 {page} 页")
        print(f"预览：{preview}")
        print("-" * 60)


def main() -> None:
    """命令行交互入口。

    提供 4 个选项：
    1) 关键词/问题相似度搜索
    2) 通过 `chunk_id` 查看完整内容与嵌入向量前 10 维
    3) 显示数据库统计信息与示例 metadata 字段
    4) 退出

    运行前提：环境变量 `DASHSCOPE_API_KEY` 已设置，且本地存在 `chroma_db/`。
    """
    import sys

    embeddings, vectorstore, collection, total_chunks = _init_chroma()

    # 支持命令行参数：直接查看指定 chunks
    if len(sys.argv) > 1:
        for arg in sys.argv[1:]:
            if arg == "--stats":
                print(f"\n数据库统计：")
                print(f"总 chunk 数量：{total_chunks}")
                try:
                    dim = len(embeddings.embed_query("test"))
                except Exception:
                    dim = len(embeddings.embed_documents(["test"])[0])
                print(f"向量维度：{dim}")
                sample = collection.get(limit=1, include=["metadatas"])
                if sample["metadatas"]:
                    print("\n示例 metadata 字段：")
                    for k, v in sample["metadatas"][0].items():
                        print(f"  - {k}: {v}")
            elif arg.startswith("--chunk="):
                try:
                    cid = int(arg.split("=")[1])
                    if 0 <= cid < total_chunks:
                        print_chunk_detail(collection, cid)
                    else:
                        print(f"chunk_id 超出范围（0 ~ {total_chunks-1}）")
                except ValueError:
                    print(f"无效的 chunk_id: {arg}")
            elif arg.startswith("--range="):
                try:
                    parts = arg.split("=")[1].split(",")
                    start, end = int(parts[0]), int(parts[1])
                    for cid in range(start, min(end + 1, total_chunks)):
                        print_chunk_detail(collection, cid)
                except Exception as e:
                    print(f"无效的范围格式: {arg}, 错误: {e}")
        return

    while True:
        print("\n" + "=" * 60)
        print("请选择操作：")
        print("1. 按关键词相似度搜索 chunk")
        print("2. 按 chunk_id 查看完整内容 + 向量前10维")
        print("3. 显示数据库统计信息")
        print("4. 退出")

        choice = input("\n请输入选项 (1-4): ").strip()

        if choice == "1":
            query = input("\n输入搜索关键词或问题：").strip()
            if query:
                try:
                    k = int(input("返回结果数量（默认5）：") or "5")
                except ValueError:
                    k = 5
                similarity_search(vectorstore, query, k=k)
            else:
                print("请输入有效关键词！")

        elif choice == "2":
            try:
                raw_input = input(f"\n输入要查看的 chunk_id（范围：0 ~ {total_chunks-1}）：").strip()
                cid = int(raw_input)
                if 0 <= cid < total_chunks:
                    print_chunk_detail(collection, cid)
                else:
                    print(f"chunk_id 超出范围（0 ~ {total_chunks-1}）")
            except ValueError as e:
                print(f"请输入有效的数字！错误: {e}")

        elif choice == "3":
            print(f"\n数据库统计：")
            print(f"总 chunk 数量：{total_chunks}")
            # DashScopeEmbeddings.embed_query 返回单个向量，安全获取维度
            try:
                dim = len(embeddings.embed_query("test"))
            except Exception:
                # 兼容潜在返回形态差异，退回 embed_documents
                dim = len(embeddings.embed_documents(["test"])[0])
            print(f"向量维度：{dim}")

            sample = collection.get(limit=1, include=["metadatas"])
            if sample["metadatas"]:
                print("\n示例 metadata 字段：")
                for k, v in sample["metadatas"][0].items():
                    print(f"  - {k}: {v}")

        elif choice == "4":
            print("\n感谢使用，再见！👋")
            break

        else:
            print("无效选项，请输入 1-4")


if __name__ == "__main__":
    load_dotenv()
    main()
