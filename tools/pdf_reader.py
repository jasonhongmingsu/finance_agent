# tools/pdf_reader.py
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.tools import tool
from pydantic import BaseModel, Field

# 复用我们之前写的 llm.py 里的 embedding 模型
from core.llm import embeddings

# 定义 PDF 存放的本地路径
PDF_STORAGE_PATH = "./data/reports"

class ReportQueryInput(BaseModel):
    ticker: str = Field(description="股票代码")
    query: str = Field(description="你想问财报的具体问题，例如：'公司的研发投入是多少？'")

def _get_pdf_path(ticker: str) -> str:
    """辅助函数：查找本地是否存在该公司的财报 PDF"""
    # 假设文件命名规则为: AAPL_2024_10K.pdf
    # 这里做简化处理，只要文件名包含 ticker 就算找到
    if not os.path.exists(PDF_STORAGE_PATH):
        os.makedirs(PDF_STORAGE_PATH)
        
    for file in os.listdir(PDF_STORAGE_PATH):
        if file.startswith(ticker) and file.endswith(".pdf"):
            return os.path.join(PDF_STORAGE_PATH, file)
    return None

@tool("query_annual_report", args_schema=ReportQueryInput)
def query_annual_report(ticker: str, query: str) -> str:
    """
    从本地 PDF 财报中检索相关信息。
    只有当你有具体问题需要查证财报细节时使用此工具。
    """
    pdf_path = _get_pdf_path(ticker)
    if not pdf_path:
        return f"未找到 {ticker} 的本地财报文件。请确认文件已放入 data/reports 目录。"

    try:
        # 1. 加载 PDF
        loader = PyPDFLoader(pdf_path)
        docs = loader.load()
        
        # 2. 文本切分 (财报通常很长，需要切块)
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        splits = text_splitter.split_documents(docs)
        
        # 3. 向量化与检索 (构建临时向量库)
        # 注意：生产环境中，向量库应该预先建好，而不是每次查询都重建
        # 这里为了演示方便，做实时构建
        vectorstore = FAISS.from_documents(documents=splits, embedding=embeddings)
        retriever = vectorstore.as_retriever(search_kwargs={"k": 3}) # 找最相关的3段
        
        # 4. 执行检索
        matched_docs = retriever.invoke(query)
        
        # 5. 整合结果
        context = "\n\n".join([doc.page_content for doc in matched_docs])
        
        return f"【财报检索结果 ({os.path.basename(pdf_path)})】:\n{context}"
        
    except Exception as e:
        return f"读取财报失败: {str(e)}"