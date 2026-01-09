import os
from dotenv import load_dotenv
import streamlit as st
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from model_providers import get_embedding, get_llm

# ==================== 配置 ====================
CHROMA_DB_PATH = "chroma_db"

load_dotenv()

# ==================== 延迟初始化 ====================
@st.cache_resource
def load_vectorstore():
    """加载 Chroma 向量数据库并返回检索器"""
    try:
        embeddings = get_embedding()
        vectorstore = Chroma(persist_directory=CHROMA_DB_PATH, embedding_function=embeddings)
        return vectorstore.as_retriever(search_kwargs={"k": 6}), vectorstore
    except Exception as e:
        st.error(f"加载向量库失败：{e}")
        st.stop()


@st.cache_resource
def load_llm():
    """延迟加载 LLM（避免启动时 API 调用）"""
    try:
        return get_llm()
    except Exception as e:
        st.error(f"加载问答模型失败：{e}")
        st.stop()


def get_chunk_count():
    """获取向量数据库中的 chunk 数量"""
    try:
        # 只在需要时加载 vectorstore
        _, vectorstore = load_vectorstore()
        collection = vectorstore._collection
        return collection.count()
    except Exception as e:
        st.warning(f"无法获取 chunk 数量: {str(e)}")
        return 0


# 不再在模块级别初始化 LLM，延迟到使用时
llm = None  # 懒加载

# ==================== Prompt 模板 ====================
prompt = ChatPromptTemplate.from_template(
    """
你是一个专业的文档问答助手。请严格基于以下检索到的上下文内容回答用户问题。
如果上下文不足以回答，请诚实地说“根据当前文档，我无法找到足够信息来回答这个问题”。

检索到的相关内容：
{context}

用户问题：{question}

请用中文自然流畅地回答。
"""
)


# ==================== RAG Chain ====================
def format_docs(docs):
    return "\n\n".join(
        [
            f"【来源】{d.metadata.get('source_file','未知文件')} 第 {d.metadata.get('page_number','未知')} 页\n【内容】{d.page_content.strip()}"
            for d in docs
        ]
    )


def log_retrieval_results(question: str, top_n: int = 3):
    """执行检索并日志输出前 top_n 个最相似的 chunk 及其距离"""
    # similarity_search_with_score 返回 (document, score) 元组
    # 距离越小越相似（余弦相似度）
    _, vectorstore = load_vectorstore()
    docs_with_scores = vectorstore.similarity_search_with_score(question, k=top_n)

    st.info("📊 **检索日志 - Top {} 最相似 chunks**".format(top_n))
    st.markdown("---")

    for i, (doc, score) in enumerate(docs_with_scores, 1):
        source = doc.metadata.get('source_file', '未知文件')
        page = doc.metadata.get('page_number', '未知')
        content_preview = doc.page_content[:150] + "..." if len(doc.page_content) > 150 else doc.page_content

        # 距离转换为百分比形式显示（1 - 余弦相似度，越小越好）
        distance = 1 - score if score > 0 else abs(score)
        similarity_pct = max(0, score) * 100

        st.markdown(f"""
**Chunk {i}**
- 📄 来源: {source} 第 {page} 页
- 📏 相似度分数: `{score:.4f}` (距离: `{distance:.4f}`, 相似度: `{similarity_pct:.1f}%`)
- 📝 内容预览: {content_preview}
        """)
        st.markdown("---")


# ==================== Streamlit 界面 ====================
st.set_page_config(page_title="PDF 知识问答助手", page_icon="📚", layout="wide")

# ==================== 左侧 Sidebar 配置 ====================
with st.sidebar:
    st.header("⚙️ Settings")

    # 引擎重载：清除缓存并重新运行，适用于新增数据后刷新
    if st.button("🔄 Reload Engine"):
        st.cache_resource.clear()
        st.success("✅ 引擎已重新加载！")
        st.rerun()

    # 引擎健康状态与向量库统计
    st.success("✅ Engine loaded")
    chunk_count = get_chunk_count()
    st.metric("Documents in DB", chunk_count)

    # 检索参数：控制返回条数与最小相关度阈值
    st.subheader("🔍 Search Settings")
    n_results = st.slider("Number of results", 1, 10, 6)
    min_relevance = st.slider("Min relevance score", 0.0, 1.0, 0.35, 0.05)

    st.divider()

    # 清空聊天：重置历史，不重建引擎
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

    st.divider()

    # 使用说明与操作提示
    st.markdown(
        """
    ### 📚 使用方法:
    1. 通过 `build_vectorstore.py` 上传 PDF 文档
    2. 提出明确的问题
    3. 基于文档获得智能答案
    
    ### 💡 使用技巧:
    - 问题越具体，检索效果越好
    - 系统使用通义千问 Plus 模型
    - 添加新文档后需重新加载引擎
    
    ### 📋 当前配置:
    - **问答模型**: Qwen Plus
    - **嵌入模型**: Text Embedding V4
    - **向量库路径**: `{}`
    """.format(CHROMA_DB_PATH)
    )


# ==================== 主页面标题 ====================
st.title("📚 PDF 知识问答助手")
st.markdown("基于您的 PDF 文档，智能回答您的问题")

# 初始化简单历史（纯字符串列表）
if "messages" not in st.session_state:
    st.session_state.messages = []

# 显示历史
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 用户输入
if question := st.chat_input("问我关于文档的任何问题..."):
    # 添加用户消息
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # 生成回答
    with st.chat_message("assistant"):
        with st.spinner("正在检索文档并生成回答..."):
            try:
                # 先显示检索日志（Top 3 最相似 chunks）
                log_retrieval_results(question, top_n=3)

                # 延迟加载 LLM 并构建 chain
                current_llm = load_llm()
                retriever, _ = load_vectorstore()
                rag_chain = (
                    {"context": retriever | format_docs, "question": lambda x: x}
                    | prompt
                    | current_llm
                    | StrOutputParser()
                )

                # 然后生成回答
                raw_response = rag_chain.invoke(question)
                if raw_response and raw_response.strip():
                    response = raw_response.strip()
                else:
                    response = "抱歉，未能生成有效回答。可能原因：\n1. 文档中未找到相关内容\n2. API 调用暂时失败\n\n请尝试：\n- 换一种问法\n- 检查文档内容是否相关\n- 稍后重试"
            except Exception as chain_error:
                response = f"生成回答时出错：{str(chain_error)}"
        st.markdown(response)

    # 添加助手消息
    st.session_state.messages.append({"role": "assistant", "content": response})

# Footer
st.divider()
st.caption("🤖 Powered by Qwen Plus (qwen-plus) and ChromaDB with DashScope Embeddings")
