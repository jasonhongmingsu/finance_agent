# tools/search.py
import os
from typing import List, Dict
from langchain_core.tools import tool
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.tools import DuckDuckGoSearchResults
from pydantic import BaseModel, Field

class SearchInput(BaseModel):
    query: str = Field(description="搜索关键词，例如：'NVIDIA 2024 Q3 revenue analysis'")

@tool("web_search", args_schema=SearchInput)
def web_search(query: str) -> str:
    """
    使用搜索引擎查找最新的市场新闻、分析师观点或宏观经济数据。
    优先使用 Tavily，失败则回退到 DuckDuckGo。
    """
    try:
        # 1. 优先尝试 Tavily (需要 API Key，效果最好)
        if os.getenv("TAVILY_API_KEY"):
            # max_results=5 保证信息量足够
            search_tool = TavilySearchResults(max_results=5)
            results = search_tool.invoke({"query": query})
            
            # 格式化输出，方便 LLM 阅读
            output = "【网络搜索结果】:\n"
            for res in results:
                # Tavily 返回的是 list of dict
                output += f"- 来源: {res.get('url')}\n  内容: {res.get('content')}\n\n"
            return output

        # 2. 回退方案 DuckDuckGo (免费，无需 Key)
        else:
            search_tool = DuckDuckGoSearchResults()
            results = search_tool.invoke(query)
            return f"【DuckDuckGo 搜索结果】:\n{results}"

    except Exception as e:
        return f"搜索工具调用失败: {str(e)}"