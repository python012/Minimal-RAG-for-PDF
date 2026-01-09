# Minimal RAG for PDF - 快速上手

## 环境准备

1. 安装依赖：
   ```bash
   pip install -r requirements.txt
   ```

2. 配置 API Key：
   ```bash
   cp .env.example .env
   # 编辑 .env，填入 DASHSCOPE_API_KEY
   ```

3. 安装系统依赖（PDF处理需要）：
   - [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) + 中文语言包
   - [Poppler](https://github.com/oschwartz10612/poppler-windows/releases/)

## 三步使用

1. **放入 PDF**：将 PDF 文件放入 `docs/` 目录

2. **构建向量库**：
   ```bash
   python build_vectorstore.py
   ```

3. **启动问答**：
   ```bash
   streamlit run app.py
   ```

打开浏览器访问 `http://localhost:8501` 即可开始提问。

## 常用操作

| 操作 | 命令 |
|------|------|
| 新增PDF后重建索引 | `python build_vectorstore.py` |
| 调试向量库 | `python query.py` |
| 刷新页面重新加载 | 点击 UI 中的 "🔄 Reload Engine" |

## 切换模型供应商

项目支持两种模型供应商，通过修改 `.env` 中的 `MODEL_PROVIDER` 环境变量：

| 供应商 | MODEL_PROVIDER | 所需环境变量 |
|--------|----------------|--------------|
| DashScope（默认） | `dashscope` | `DASHSCOPE_API_KEY` |
| Ollama（本地） | `ollama` | `OLLAMA_EMBEDDING_MODEL`, `OLLAMA_CHAT_MODEL` |

**示例配置（Ollama）：**

```env
MODEL_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_EMBEDDING_MODEL=qwen3-embedding:8b
OLLAMA_CHAT_MODEL=qwen3:14b
```

使用 Ollama 前请确保已运行 `ollama serve`。

修改后需重新运行 `python build_vectorstore.py` 和 `streamlit run app.py`。
