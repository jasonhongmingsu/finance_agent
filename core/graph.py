import operator
import logging
from typing import Annotated, List, TypedDict, Optional, Literal, Union

from langgraph.graph import StateGraph, START, END
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage

# --- 1. 配置日志 ---
# 在企业级项目中，永远不要用 print，要用 logger
logging.basicConfig(level=logging.INFO, format='%(asctime)s - [%(levelname)s] - %(message)s')
logger = logging.getLogger("alpha_swarm")

# --- 2. 定义全局状态 (State) ---
class ResearchState(TypedDict):
    """
    全流程共享的上下文状态。
    使用 TypedDict 保证类型安全。
    """
    # --- 输入参数 ---
    ticker: str                 # 股票代码 (如: "AAPL")
    
    # --- 中间产物 (并行节点独立字段，防止冲突) ---
    market_data: Optional[str]        # 数据搜集 Agent 的产出
    financial_report: Optional[str]   # 财报分析 Agent 的产出
    industry_insight: Optional[str]   # 行业分析 Agent 的产出
    
    # --- 核心产出 ---
    strategy_plan: Optional[str]      # 策略 Agent 生成的初稿/修改稿
    risk_assessment: Optional[str]    # 风控 Agent 的评估报告
    
    # --- 协作控制 ---
    # 记录风控的驳回意见，用于指导策略 Agent 修改
    # 使用 operator.add 确保多轮驳回的意见会被累积记录
    review_comments: Annotated[List[str], operator.add]
    
    # 流程状态: "researching", "drafting", "reviewing", "approved", "rejected"
    status: str
    
    # --- 对话历史 (可选，用于调试或 LLM 上下文) ---
    messages: Annotated[List[BaseMessage], operator.add]


# --- 3. 定义节点逻辑 (Mock / Wrapper) ---
# 在实际项目中，这些函数内部会调用 /agents/ 目录下的具体 Agent 类

def data_scout_node(state: ResearchState):
    logger.info(f"🕵️ [Data Scout] 正在搜集 {state['ticker']} 的市场数据...")
    # 模拟：调用 Tavily / yfinance
    # result = data_agent.invoke(state)
    return {
        "market_data": f"{state['ticker']} 过去30天波动率低，近期有新品发布会新闻。",
        "messages": [AIMessage(content="市场数据搜集完成。", name="data_scout")]
    }

def fundamental_node(state: ResearchState):
    logger.info(f"📊 [Fundamental] 正在分析 {state['ticker']} 的财报...")
    # 模拟：RAG 读取 PDF
    return {
        "financial_report": "营收同比增长 15%，但在研发上的投入导致净利润略有下滑。ROE 维持在 20% 高位。",
        "messages": [AIMessage(content="财报关键指标提取完成。", name="fundamental_analyst")]
    }

def industry_node(state: ResearchState):
    logger.info(f"🏭 [Industry] 正在调研 {state['ticker']} 所在行业...")
    # 模拟：行业分析
    return {
        "industry_insight": "消费电子行业处于去库存尾声，AI 手机概念带来新的增长曲线。",
        "messages": [AIMessage(content="行业趋势分析完成。", name="industry_researcher")]
    }

def strategist_node(state: ResearchState):
    logger.info(f"🧠 [Strategist] 正在生成/修改投资策略...")
    
    # 检查是否有风控意见
    if state.get("review_comments"):
        logger.info(f"   -> 检测到风控驳回意见: {state['review_comments'][-1]}")
        prompt_prefix = f"参考风控部门的意见：{state['review_comments'][-1]}，请修改以下策略..."
    else:
        prompt_prefix = "基于现有数据，生成初始策略..."

    # 模拟：综合数据生成策略
    strategy = (
        f"{prompt_prefix}\n"
        f"建议：买入。\n"
        f"逻辑：基本面稳健({state.get('financial_report')})，"
        f"叠加行业复苏({state.get('industry_insight')})。"
    )
    
    return {
        "strategy_plan": strategy,
        "status": "reviewing", # 提交审核
        "messages": [AIMessage(content="策略已生成，提交风控。", name="strategist")]
    }

def risk_officer_node(state: ResearchState):
    logger.info(f"🛡️ [Risk Officer] 正在审核策略风险...")
    
    current_strategy = state["strategy_plan"]
    
    # --- 模拟风控逻辑 ---
    # 实际开发中这里会调用 LLM 进行评估
    # 这里演示：如果策略里没提到 "止损"，就驳回一次；否则通过
    import random
    
    # 模拟一个 30% 概率的驳回，或者基于内容的判断
    if "止损" not in current_strategy and len(state["review_comments"]) == 0:
        logger.warning("❌ 风控驳回：策略未包含止损线设置。")
        return {
            "status": "rejected",
            "review_comments": ["策略必须明确包含止损价格，请补充风险控制措施。"],
            "risk_assessment": "高风险：缺乏下行保护。"
        }
    else:
        logger.info("✅ 风控通过。")
        return {
            "status": "approved",
            "risk_assessment": "低风险：策略逻辑闭环，且包含止损设置。",
            # 如果是修改后的策略，这里可以更新最终版本
            "strategy_plan": current_strategy + "\n(已通过风控审核)"
        }

# --- 4. 定义条件路由逻辑 ---
def risk_routing(state: ResearchState) -> Literal["strategist", END]:
    """
    决定流程走向：
    - Rejected -> 回到 Strategist 重写
    - Approved -> 结束
    """
    if state["status"] == "approved":
        return END
    else:
        return "strategist"

# --- 5. 构建图 (The Graph) ---

def create_alpha_swarm_graph():
    workflow = StateGraph(ResearchState)

    # A. 注册节点
    workflow.add_node("data_scout", data_scout_node)
    workflow.add_node("fundamental_analyst", fundamental_node)
    workflow.add_node("industry_researcher", industry_node)
    workflow.add_node("strategist", strategist_node)
    workflow.add_node("risk_officer", risk_officer_node)

    # B. 定义边 (Edges)
    
    # 1. 并行启动 (Fan-out)
    # 无论用户输入什么，首先同时启动三个研究员
    workflow.add_edge(START, "data_scout")
    workflow.add_edge(START, "fundamental_analyst")
    workflow.add_edge(START, "industry_researcher")

    # 2. 汇聚 (Fan-in)
    # 三个研究员必须都执行完，才会流转到策略家
    # LangGraph 会自动等待所有父节点完成（除非配置了 race）
    workflow.add_edge("data_scout", "strategist")
    workflow.add_edge("fundamental_analyst", "strategist")
    workflow.add_edge("industry_researcher", "strategist")

    # 3. 审核流程
    workflow.add_edge("strategist", "risk_officer")

    # 4. 条件闭环 (Loop)
    # 风控节点的下一步是不确定的，由 routing 函数决定
    workflow.add_conditional_edges(
        "risk_officer",
        risk_routing,
        {
            "strategist": "strategist", # 驳回 -> 重写
            END: END                    # 通过 -> 结束
        }
    )

    # C. 编译
    # checkpointer=MemorySaver() # 生产环境建议加上持久化
    app = workflow.compile()
    return app

# --- 6. 本地测试入口 ---
if __name__ == "__main__":
    app = create_alpha_swarm_graph()
    
    # 生成流程图 (可选)
    # print(app.get_graph().draw_mermaid())

    logger.info("🚀 Alpha-Swarm 投研系统启动...")
    
    initial_state = {
        "ticker": "NVDA",
        "date": "2026-01-30",
        "review_comments": [], # 初始化空列表
        "messages": []
    }
    
    # 运行图
    for event in app.stream(initial_state):
        for node_name, value in event.items():
            # 打印当前节点产生的状态增量
            pass 
            
    logger.info("🏁 流程结束")