# tools/finance_api.py
import yfinance as yf
from langchain_core.tools import tool
from pydantic import BaseModel, Field

class TickerInput(BaseModel):
    ticker: str = Field(description="股票代码，例如: AAPL (美股), 600519.SS (A股)")

@tool("get_stock_price", args_schema=TickerInput)
def get_stock_price(ticker: str) -> str:
    """
    获取指定股票的实时价格、昨收和市值。
    """
    try:
        stock = yf.Ticker(ticker)
        # fast_info往往比info更快且更稳定
        price = stock.fast_info.last_price
        prev_close = stock.fast_info.previous_close
        market_cap = stock.fast_info.market_cap
        
        change_pct = ((price - prev_close) / prev_close) * 100
        
        return (
            f"【{ticker} 行情数据】\n"
            f"当前价: {price:.2f}\n"
            f"涨跌幅: {change_pct:.2f}%\n"
            f"市值: {market_cap / 1e9:.2f} B (十亿)"
        )
    except Exception as e:
        return f"获取股价失败，请检查代码是否正确。错误: {str(e)}"

@tool("get_financial_metrics", args_schema=TickerInput)
def get_financial_metrics(ticker: str) -> str:
    """
    获取市盈率(PE)、市净率(PB)、ROE、毛利率等核心财务指标。
    """
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        
        # 只提取核心指标，减少 Token 消耗
        data = {
            "Trailing PE (静)": info.get("trailingPE"),
            "Forward PE (动)": info.get("forwardPE"),
            "Price/Book (PB)": info.get("priceToBook"),
            "ROE": info.get("returnOnEquity"),
            "Profit Margin": info.get("profitMargins"),
            "Total Debt/Equity": info.get("debtToEquity"),
            "Revenue Growth": info.get("revenueGrowth")
        }
        
        return "\n".join([f"- {k}: {v}" for k, v in data.items() if v is not None])
        
    except Exception as e:
        return f"获取财务指标失败: {str(e)}"