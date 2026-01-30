# Alpha-Swarm 🧠

**Alpha-Swarm** 是一个基于 **LangGraph** 的开源多智能体（Multi-Agent）金融投研系统。它致力于通过群体智能（Swarm Intelligence）实现自动化的投资研究、数据搜集与风控决策。

## 🚀 当前功能 (Work in Progress)

- **核心架构**: 基于 LangGraph 的 Supervisor 模式 (开发中)。
- **模型工厂**: 支持 OpenAI (GPT-4o) 与 DeepSeek (V3) 的无缝切换。
- **工具链**:
  - `search.py`: 集成 Tavily 与 DuckDuckGo 的联网搜索。
  - `finance_api.py`: 基于 yfinance 的实时股价与核心财务指标提取。
  - `pdf_reader.py`: 基于 RAG 技术的本地财报阅读与检索。

## 🛠️ 安装

1. 克隆仓库
   ```bash
   git clone [https://github.com/你的用户名/alpha-swarm.git](https://github.com/你的用户名/alpha-swarm.git)
   cd alpha-swarm