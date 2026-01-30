import os
import logging
from typing import Optional, Literal
from dotenv import load_dotenv

# 引入 LangChain 的标准接口
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
# 如果你需要 Claude，取消下面的注释
# from langchain_anthropic import ChatAnthropic 

# 加载 .env 环境变量
load_dotenv()

logger = logging.getLogger("alpha_swarm")

class LLMFactory:
    """
    LLM 工厂类：负责统一管理和分发不同能力的模型。
    支持：
    1. 智能模型 (Smart): 用于决策、风控、复杂推理。
    2. 快速模型 (Fast): 用于摘要、提取、翻译。
    """
    
    @staticmethod
    def get_model(
        type: Literal["smart", "fast"] = "smart", 
        provider: Literal["openai", "deepseek", "anthropic"] = "openai",
        temperature: float = 0
    ) -> ChatOpenAI:
        """
        获取配置好的 LLM 实例。
        
        Args:
            type: 模型类型 ("smart" 或 "fast")
            provider: 供应商 ("openai", "deepseek", "anthropic")
            temperature: 温度 (金融场景建议 0-0.2)
        """
        
        # --- 1. 配置 DeepSeek (高性价比金融逻辑强模型) ---
        if provider == "deepseek":
            api_key = os.getenv("DEEPSEEK_API_KEY")
            base_url = "https://api.deepseek.com" # DeepSeek 官方 API
            
            # DeepSeek V3 在金融推理上表现极佳
            model_name = "deepseek-chat" if type == "smart" else "deepseek-chat" 
            
            logger.info(f"🔌 初始化 DeepSeek 模型: {model_name} (Type: {type})")
            
            return ChatOpenAI(
                model=model_name,
                api_key=api_key,
                base_url=base_url,
                temperature=temperature,
                max_retries=2,
            )

        # --- 2. 配置 OpenAI (行业标准) ---
        elif provider == "openai":
            api_key = os.getenv("OPENAI_API_KEY")
            
            # 智能模型用 GPT-4o，快速模型用 GPT-4o-mini
            model_name = "gpt-4o" if type == "smart" else "gpt-4o-mini"
            
            logger.info(f"🔌 初始化 OpenAI 模型: {model_name} (Type: {type})")
            
            return ChatOpenAI(
                model=model_name,
                api_key=api_key,
                temperature=temperature,
                max_retries=2,
                # 显式指定 json mode 有助于 data agent 的结构化输出
                # model_kwargs={"response_format": {"type": "json_object"}} 
            )

        # --- 3. 配置 Anthropic (适合超长财报阅读) ---
        elif provider == "anthropic":
            # 需要 pip install langchain-anthropic
            # return ChatAnthropic(model="claude-3-5-sonnet-20240620", temperature=temperature)
            pass
            
        else:
            raise ValueError(f"不支持的模型供应商: {provider}")

    @staticmethod
    def get_embedding_model():
        """
        获取向量模型，用于 RAG (财报检索)。
        """
        return OpenAIEmbeddings(
            model="text-embedding-3-small",
            api_key=os.getenv("OPENAI_API_KEY")
        )

# --- 单例模式导出 (方便其他文件直接 import) ---

# 1. 策略与风控专用 (智力担当)
# 建议：如果追求性价比，可以用 provider="deepseek"
smart_llm = LLMFactory.get_model(type="smart", provider="openai", temperature=0.1)

# 2. 数据搜集与清洗专用 (速度担当)
fast_llm = LLMFactory.get_model(type="fast", provider="openai", temperature=0)

# 3. 向量模型 (用于构建知识库)
embeddings = LLMFactory.get_embedding_model()