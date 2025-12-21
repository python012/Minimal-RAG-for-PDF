import os
import streamlit as st
from langchain_chroma import Chroma
from langchain_community.embeddings.dashscope import DashScopeEmbeddings
from langchain_community.llms.tongyi import Tongyi
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

# ==================== 配置 ====================
CHROMA_DB_PATH = "chroma_db"
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY")

if not DASHSCOPE_API_KEY:
    st.error("请先设置环境变量：export DASHSCOPE_API_KEY='你的API key'")
    st.stop()


# ==================== 自定义安全 Embeddings（解决 list 问题） ====================
class SafeDashScopeEmbeddings(DashScopeEmbeddings):
    def embed_query(self, text: str):
        # 强制包装成 list
        return super().embed_documents([text])[0]


# ==================== 加载向量库 ====================
@st.cache_resource
def load_vectorstore():
    """加载 Chroma 向量数据库并返回检索器"""
    embeddings = SafeDashScopeEmbeddings(model="text-embedding-v4")
    vectorstore = Chroma(persist_directory=CHROMA_DB_PATH, embedding_function=embeddings)
    return vectorstore.as_retriever(search_kwargs={"k": 6}), vectorstore


retriever, vectorstore = load_vectorstore()


# ==================== 获取数据库统计信息 ====================
def get_chunk_count():
    """获取向量数据库中的 chunk 数量"""
    try:
        # 通过查询 Chroma 的集合获取 chunk 数量
        collection = vectorstore._collection
        count = collection.count()
        return count
    except Exception as e:
        st.warning(f"无法获取 chunk 数量: {str(e)}")
        return 0


# ==================== LLM ====================
llm = Tongyi(
    model="qwen-plus",
    top_p=0.8,  # 可选：用 top_p 控制随机性（推荐 0.7~0.9）
)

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


chain = {"context": retriever | format_docs, "question": lambda x: x} | prompt | llm | StrOutputParser()

# ==================== Streamlit 界面 ====================
st.set_page_config(page_title="PDF 知识问答助手", page_icon="📚")

# ==================== 左侧 Sidebar 配置 ====================
with st.sidebar:
    st.header("⚙️ 引擎配置")
    st.divider()

    # 显示当前使用的模型信息
    st.subheader("📋 当前配置")
    with st.container(border=True):
        st.caption("**问答模型**")
        st.write("🤖 Qwen Plus (qwen-plus)")

        st.caption("**嵌入模型**")
        st.write("🔍 Text Embedding V4")

        st.caption("**向量库路径**")
        st.write(f"📁 {CHROMA_DB_PATH}")

    st.divider()

    # 显示数据库统计信息
    st.subheader("📊 数据库统计")
    with st.container(border=True):
        chunk_count = get_chunk_count()
        st.metric(label="已加载的 Chunk 数量", value=chunk_count)

    st.divider()

    # Reload 按钮
    st.subheader("🔄 管理工具")
    col1, col2 = st.columns(2)

    with col1:
        if st.button("🔄 重新加载引擎", use_container_width=True):
            # 清空缓存，重新加载向量库
            st.cache_resource.clear()
            st.success("✅ 引擎已重新加载！")
            st.rerun()

    with col2:
        if st.button("🗑️ 清空历史", use_container_width=True):
            # 清空对话历史
            st.session_state.messages = []
            st.success("✅ 历史已清空！")
            st.rerun()


# ==================== 主页面标题 ====================
st.title("📚 我的 PDF 知识问答助手")
st.caption("基于你的文档，使用阿里通义 Qwen Plus 驱动的 RAG 系统")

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
            response = chain.invoke(question)  # 直接传字符串
        st.markdown(response)

    # 添加助手消息
    st.session_state.messages.append({"role": "assistant", "content": response})

st.success("系统运行正常！可以开始提问了～")
