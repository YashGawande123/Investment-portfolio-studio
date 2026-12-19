import json
import os
import re
import time
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from google import genai
from google.genai import types
from rapidfuzz import fuzz

# =============================================================================
# 1. CONFIGURATION & CONSTANTS
# =============================================================================

st.set_page_config(
    page_title="AlphaPulse — AI Equity & Risk Intelligence",
    page_icon="📈",
    layout="wide",
)

DARK_THEME_CSS = """
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap" rel="stylesheet">
    <style>
        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        .brand-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 16px;
            background: linear-gradient(125deg, #141a24 0%, #19131b 55%, #111722 100%);
            border: 1px solid #2b3548;
            border-left: 4px solid #800020;
            border-radius: 14px;
            padding: 16px 20px;
            margin-bottom: 14px;
            box-shadow: 0 10px 28px rgba(0, 0, 0, 0.28);
        }
        .brand-left {
            display: flex;
            align-items: center;
            gap: 14px;
        }
        .brand-logo {
            width: 48px;
            height: 48px;
            border-radius: 12px;
            flex-shrink: 0;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.4);
        }
        .brand-kicker {
            font-size: 0.70rem;
            font-weight: 700;
            letter-spacing: 0.11em;
            text-transform: uppercase;
            color: #38bdf8;
            margin-bottom: 2px;
        }
        .brand-title {
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
            font-size: 1.48rem;
            font-weight: 800;
            color: #f8fafc;
            line-height: 1.15;
            letter-spacing: -0.02em;
        }
        .brand-sub {
            font-size: 0.80rem;
            color: #94a3b8;
            margin-top: 3px;
        }
        .brand-badges {
            display: flex;
            align-items: center;
            gap: 8px;
            flex-wrap: wrap;
        }
        .brand-pill {
            font-size: 0.72rem;
            font-weight: 600;
            color: #e2e8f0;
            background: rgba(15, 23, 42, 0.85);
            border: 1px solid #334155;
            border-radius: 999px;
            padding: 5px 11px;
            white-space: nowrap;
        }
        .brand-pill-accent {
            border-color: rgba(128, 0, 32, 0.85);
            background: rgba(128, 0, 32, 0.22);
            color: #fecdd3;
        }
        .stApp {
            background-color: #0e1117;
        }
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 1.6rem;
            max-width: 100%;
        }
        [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) {
            align-items: stretch !important;
            gap: 0.75rem !important;
        }
        [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > div[data-testid="stColumn"] {
            display: flex !important;
        }
        [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > div[data-testid="stColumn"] > div {
            width: 100% !important;
            display: flex !important;
        }
        [data-testid="stMetric"] {
            width: 100%;
            min-height: 112px;
            background: linear-gradient(180deg, #171d26 0%, #131820 100%);
            border: 1px solid #283141;
            border-radius: 12px;
            padding: 14px 16px;
            display: flex;
            flex-direction: column;
            justify-content: flex-start;
            gap: 4px;
        }
        [data-testid="stMetricLabel"] {
            margin-bottom: 0 !important;
        }
        [data-testid="stMetricLabel"] > div {
            font-size: 0.80rem !important;
            font-weight: 600 !important;
            letter-spacing: 0.02em;
            color: #94a3b8 !important;
        }
        [data-testid="stMetricValue"] > div {
            font-size: 1.48rem !important;
            font-weight: 700 !important;
            color: #f8fafc !important;
            line-height: 1.2 !important;
            white-space: nowrap;
        }
        [data-testid="stMetricDelta"] {
            margin-top: auto !important;
        }
        [data-testid="stMetricDelta"] > div {
            font-size: 0.80rem !important;
            font-weight: 600 !important;
            line-height: 1.2 !important;
        }
        .panel-card {
            background: linear-gradient(180deg, #151b24 0%, #11161d 100%);
            border: 1px solid #253041;
            border-radius: 12px;
            padding: 14px 16px;
            margin-bottom: 12px;
        }
        .panel-title {
            font-size: 0.86rem;
            font-weight: 700;
            color: #e2e8f0;
            margin-bottom: 6px;
            letter-spacing: 0.01em;
        }
        .panel-sub {
            font-size: 0.78rem;
            color: #94a3b8;
            line-height: 1.45;
        }
        .fund-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 10px;
            margin-top: 6px;
        }
        .fund-tile {
            background: #0f141c;
            border: 1px solid #243042;
            border-radius: 10px;
            padding: 11px 12px;
        }
        .fund-k {
            font-size: 0.73rem;
            color: #94a3b8;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .fund-v {
            font-size: 1.08rem;
            font-weight: 700;
            color: #f8fafc;
            margin-top: 3px;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 6px;
            border-bottom: 1px solid #232d3d;
            padding-bottom: 4px;
            flex-wrap: wrap;
        }
        .stTabs [data-baseweb="tab"] {
            height: 36px;
            padding: 0 12px;
            border-radius: 8px 8px 0 0;
            font-size: 0.84rem;
            font-weight: 600;
            color: #94a3b8;
        }
        .stTabs [aria-selected="true"] {
            background-color: #171f2c !important;
            color: #f8fafc !important;
        }
        div.js-plotly-plot .plotly .hoverlayer .hovertext {
            font-size: 12.5px !important;
        }

        [data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
            min-width: 0 !important;
        }
        .js-plotly-plot, .plot-container, .svg-container {
            width: 100% !important;
        }
    </style>
"""


LOGO_DATA_URI = "data:image/png;base64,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"

DEFAULT_PORTFOLIO = pd.DataFrame(
    {
        "Stock": ["RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS"],
        "Sector": [
            "Energy",
            "Information Technology",
            "Information Technology",
            "Banking",
            "Banking",
        ],
        "Quantity": [10, 5, 8, 12, 10],
        "Purchase_Price": [1400.0, 3200.0, 1500.0, 1600.0, 1100.0],
    }
)

PORTFOLIO_SAVE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saved_portfolio.json")


def load_persisted_portfolio() -> pd.DataFrame:
    """Load saved portfolio holdings from disk if available; otherwise return DEFAULT_PORTFOLIO."""
    try:
        if os.path.exists(PORTFOLIO_SAVE_PATH):
            with open(PORTFOLIO_SAVE_PATH, "r", encoding="utf-8") as f:
                payload = json.load(f)
            rows = payload.get("holdings", payload) if isinstance(payload, dict) else payload
            if isinstance(rows, list) and len(rows) > 0:
                df = pd.DataFrame(rows)
                required_cols = ["Stock", "Sector", "Quantity", "Purchase_Price"]
                if all(col in df.columns for col in required_cols):
                    df = df[required_cols].copy()
                    df["Stock"] = df["Stock"].astype(str).str.strip().str.upper()
                    df["Sector"] = df["Sector"].fillna("Other").astype(str).str.strip()
                    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce").fillna(0.0)
                    df["Purchase_Price"] = pd.to_numeric(df["Purchase_Price"], errors="coerce").fillna(0.0)
                    df = df[
                        (df["Stock"] != "")
                        & (df["Quantity"] > 0)
                        & (df["Purchase_Price"] > 0)
                    ].reset_index(drop=True)
                    return df
    except Exception:
        pass
    return DEFAULT_PORTFOLIO.copy()


def save_persisted_portfolio(df: pd.DataFrame) -> bool:
    """Persist portfolio holdings to disk so future sessions/restarts keep the updated list."""
    try:
        clean = sanitize_holdings(df)
        records = clean[["Stock", "Sector", "Quantity", "Purchase_Price"]].to_dict(orient="records")
        tmp_path = PORTFOLIO_SAVE_PATH + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump({"holdings": records}, f, indent=2)
        os.replace(tmp_path, PORTFOLIO_SAVE_PATH)
        return True
    except Exception:
        return False

SECTOR_OPTIONS = [
    "Banking",
    "Information Technology",
    "Energy",
    "FMCG",
    "Auto",
    "Pharma",
    "Metals",
    "Infrastructure",
    "Telecom",
    "Consumer",
    "Other",
]

STOCK_SECTORS = {
    "RELIANCE.NS": "Energy",
    "TCS.NS": "Information Technology",
    "INFY.NS": "Information Technology",
    "HDFCBANK.NS": "Banking",
    "ICICIBANK.NS": "Banking",
    "OIL.NS": "Energy",
    "ONGC.NS": "Energy",
    "IOC.NS": "Energy",
    "BPCL.NS": "Energy",
    "ITC.NS": "FMCG",
    "SBIN.NS": "Banking",
    "AXISBANK.NS": "Banking",
    "KOTAKBANK.NS": "Banking",
    "BHARTIARTL.NS": "Telecom",
    "WIPRO.NS": "Information Technology",
    "HCLTECH.NS": "Information Technology",
    "TECHM.NS": "Information Technology",
    "LT.NS": "Infrastructure",
    "TATAMOTORS.NS": "Auto",
    "M&M.NS": "Auto",
    "MARUTI.NS": "Auto",
    "SUNPHARMA.NS": "Pharma",
    "CIPLA.NS": "Pharma",
    "DRREDDY.NS": "Pharma",
    "TATASTEEL.NS": "Metals",
    "JSWSTEEL.NS": "Metals",
    "HINDALCO.NS": "Metals",
    "ASIANPAINT.NS": "Consumer",
    "TITAN.NS": "Consumer",
    "HINDUNILVR.NS": "FMCG",
    "BAJFINANCE.NS": "Banking",
    "ADANIPORTS.NS": "Infrastructure",
    "NTPC.NS": "Energy",
    "POWERGRID.NS": "Energy",
}

STOCK_CATALOG = {
    "RELIANCE.NS": "Reliance Industries Ltd",
    "TCS.NS": "Tata Consultancy Services Ltd",
    "INFY.NS": "Infosys Ltd",
    "HDFCBANK.NS": "HDFC Bank Ltd",
    "ICICIBANK.NS": "ICICI Bank Ltd",
    "OIL.NS": "Oil India Ltd",
    "ONGC.NS": "Oil and Natural Gas Corporation Ltd",
    "IOC.NS": "Indian Oil Corporation Ltd",
    "BPCL.NS": "Bharat Petroleum Corporation Ltd",
    "ITC.NS": "ITC Ltd",
    "SBIN.NS": "State Bank of India",
    "AXISBANK.NS": "Axis Bank Ltd",
    "KOTAKBANK.NS": "Kotak Mahindra Bank Ltd",
    "BHARTIARTL.NS": "Bharti Airtel Ltd",
    "WIPRO.NS": "Wipro Ltd",
    "HCLTECH.NS": "HCL Technologies Ltd",
    "TECHM.NS": "Tech Mahindra Ltd",
    "LT.NS": "Larsen & Toubro Ltd",
    "TATAMOTORS.NS": "Tata Motors Ltd",
    "M&M.NS": "Mahindra & Mahindra Ltd",
    "MARUTI.NS": "Maruti Suzuki India Ltd",
    "SUNPHARMA.NS": "Sun Pharmaceutical Industries Ltd",
    "CIPLA.NS": "Cipla Ltd",
    "DRREDDY.NS": "Dr. Reddy's Laboratories Ltd",
    "TATASTEEL.NS": "Tata Steel Ltd",
    "JSWSTEEL.NS": "JSW Steel Ltd",
    "HINDALCO.NS": "Hindalco Industries Ltd",
    "ASIANPAINT.NS": "Asian Paints Ltd",
    "TITAN.NS": "Titan Company Ltd",
    "HINDUNILVR.NS": "Hindustan Unilever Ltd",
    "BAJFINANCE.NS": "Bajaj Finance Ltd",
    "ADANIPORTS.NS": "Adani Ports and SEZ Ltd",
    "NTPC.NS": "NTPC Ltd",
    "POWERGRID.NS": "Power Grid Corporation of India Ltd",
}

STOCK_ALIASES = {
    "hdfc bank": "HDFCBANK.NS",
    "icici bank": "ICICIBANK.NS",
    "reliance": "RELIANCE.NS",
    "infosys": "INFY.NS",
    "infy": "INFY.NS",
    "tcs": "TCS.NS",
    "hdfc": "HDFCBANK.NS",
    "icici": "ICICIBANK.NS",
}

INTENT_EXAMPLES = {
    "summary": ["portfolio summary", "portfolio overview", "how is my portfolio doing"],
    "total_investment": ["total investment", "money invested", "capital invested"],
    "current_value": ["current portfolio value", "portfolio worth", "present value"],
    "profit_loss": ["total profit and loss", "overall return", "net gain or loss"],
    "best_return": ["best performing stock", "high performer", "highest stock return", "top gainer"],
    "worst_return": ["worst performing stock", "low performer", "lowest stock return", "biggest loser"],
    "highest_profit": ["highest stock profit", "most money earned"],
    "lowest_profit": ["lowest stock profit", "biggest stock loss"],
    "top_stocks": ["top three stocks", "best performing stocks", "top performers"],
    "highest_allocation": ["highest stock allocation", "largest holding"],
    "lowest_allocation": ["lowest stock allocation", "smallest holding"],
    "risk": ["portfolio risk", "risk score", "how risky"],
    "biggest_risk": ["biggest risk", "main risk factor"],
    "volatility": ["most volatile stock", "highest volatility"],
    "diversification": ["portfolio diversification", "how diversified"],
    "sector": ["sector allocation", "sector exposure", "sectors"],
    "benchmark": ["compare with nifty", "beating nifty 50", "vs nifty"],
    "correlation": ["stock correlation", "stocks move together"],
}

SAMPLE_QUESTIONS = [
    "Give me a portfolio summary",
    "What is my best performing stock?",
    "Why is my risk score moderate?",
    "How am I doing vs Nifty 50?",
]

# =============================================================================
# 2. UI RENDERING HELPERS
# =============================================================================

def render_chart(
    fig,
    key: str,
    height: int = 340,
    horizontal_legend: bool = False,
    bottom_margin: int | None = None,
    left_margin: int = 52,
):
    resolved_bottom = bottom_margin if bottom_margin is not None else (76 if horizontal_legend else 46)
    fig.update_layout(
        autosize=True,
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(20,26,35,0.72)",
        font=dict(color="#e2e8f0", size=12),
        title=dict(font=dict(size=14, color="#f8fafc"), x=0.0, xanchor="left", y=0.97, yanchor="top"),
        margin=dict(t=46, b=resolved_bottom, l=left_margin, r=16),
        hoverlabel=dict(
            bgcolor="#0f172a",
            bordercolor="#334155",
            font=dict(color="#f8fafc", size=12.5),
            align="left",
        ),
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor="#283141",
        tickfont=dict(size=11, color="#cbd5e1"),
        title_font=dict(size=11.5, color="#94a3b8"),
        title_standoff=10,
        automargin=True,
    )
    fig.update_yaxes(
        gridcolor="rgba(148,163,184,0.12)",
        linecolor="#283141",
        tickfont=dict(size=11, color="#cbd5e1"),
        title_font=dict(size=11.5, color="#94a3b8"),
        hoverformat=".2f",
        automargin=True,
    )
    if horizontal_legend:
        fig.update_layout(
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.30,
                xanchor="left",
                x=0.0,
                bgcolor="rgba(0,0,0,0)",
                font=dict(size=11),
            )
        )
    else:
        fig.update_layout(legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11)))

    config = {
        "displaylogo": False,
        "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
    }
    try:
        st.plotly_chart(fig, use_container_width=True, key=key, config=config)
    except TypeError:
        try:
            st.plotly_chart(fig, use_container_width=True, key=key)
        except TypeError:
            st.plotly_chart(fig, use_container_width=True)


def render_table(df: pd.DataFrame, key: str, height: int | None = None):
    kwargs = {"use_container_width": True, "hide_index": True, "key": key}
    if height is not None:
        kwargs["height"] = height
    try:
        st.dataframe(df, **kwargs)
    except TypeError:
        kwargs.pop("key", None)
        st.dataframe(df, **kwargs)


# =============================================================================
# 3. DATA LOADER, SECTOR AUTO-FETCH, FUNDAMENTALS & API VALIDATION
# =============================================================================

def _map_yf_sector(yf_sector: str, yf_industry: str = "") -> str:
    s = (yf_sector or "").strip().lower()
    ind = (yf_industry or "").strip().lower()

    if "bank" in ind or "financial" in s or "credit" in ind or "insurance" in ind:
        return "Banking"
    if "technology" in s or "software" in ind or "it services" in ind:
        return "Information Technology"
    if "energy" in s or "oil" in ind or "gas" in ind or "utilities" in s:
        return "Energy"
    if "consumer defensive" in s or "fmcg" in ind or "tobacco" in ind or "household" in ind:
        return "FMCG"
    if "auto" in ind or "vehicle" in ind:
        return "Auto"
    if "healthcare" in s or "pharma" in ind or "drug" in ind or "biotech" in ind:
        return "Pharma"
    if "basic materials" in s or "steel" in ind or "metal" in ind or "mining" in ind or "aluminum" in ind:
        return "Metals"
    if "communication" in s or "telecom" in ind:
        return "Telecom"
    if "industrial" in s or "engineering" in ind or "construction" in ind or "port" in ind:
        return "Infrastructure"
    if "consumer cyclical" in s or "retail" in ind or "paint" in ind or "luxury" in ind:
        return "Consumer"
    return "Other"


@st.cache_data(ttl=86400, show_spinner=False)
def get_stock_sector(ticker: str) -> str:
    t = ticker.strip().upper()
    if t in STOCK_SECTORS:
        return STOCK_SECTORS[t]
    try:
        import yfinance as yf
        info = yf.Ticker(t).info or {}
        sector = info.get("sector", "")
        industry = info.get("industry", "")
        if sector or industry:
            return _map_yf_sector(sector, industry)
    except Exception:
        pass
    return "Other"


@st.cache_data(ttl=300, show_spinner="Fetching market data...")
def fetch_market_data(tickers_tuple: tuple[str, ...], period: str = "1y") -> pd.DataFrame:
    import yfinance as yf

    try:
        df = yf.download(
            list(tickers_tuple),
            period=period,
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=True,
        )
    except Exception:
        return pd.DataFrame()

    if df is None or df.empty:
        return pd.DataFrame()

    if isinstance(df.columns, pd.MultiIndex):
        if "Close" in df.columns.get_level_values(0):
            closes = df["Close"]
        else:
            closes = df.xs(df.columns.get_level_values(0)[0], axis=1, level=0)
    else:
        closes = df["Close"] if "Close" in df else df

    if isinstance(closes, pd.Series):
        closes = closes.to_frame(name=tickers_tuple[0])

    closes.index = pd.to_datetime(closes.index)
    closes = closes.loc[~closes.index.duplicated(keep="last")].sort_index()
    return closes.ffill()


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_stock_fundamentals(ticker: str) -> dict:
    """Best-effort Yahoo Finance fundamentals with safe N/A fallbacks."""
    t = ticker.strip().upper()
    fallback = {
        "company_name": STOCK_CATALOG.get(t, t),
        "pe_ratio": None,
        "roe": None,
        "debt_to_equity": None,
        "dividend_yield": None,
        "market_cap": None,
        "sector_yf": STOCK_SECTORS.get(t, "Other"),
        "industry_yf": "N/A",
    }
    try:
        import yfinance as yf
        info = yf.Ticker(t).info or {}
        if not info:
            return fallback

        pe = info.get("trailingPE") or info.get("forwardPE")
        roe = info.get("returnOnEquity")
        dte = info.get("debtToEquity")
        div_y = info.get("dividendYield")
        mcap = info.get("marketCap")

        def _num(val):
            try:
                f = float(val)
                return f if np.isfinite(f) else None
            except Exception:
                return None

        roe_num = _num(roe)
        if roe_num is not None and abs(roe_num) <= 1.5:
            roe_num = roe_num * 100.0

        div_num = _num(div_y)
        if div_num is not None and abs(div_num) <= 0.35:
            div_num = div_num * 100.0

        dte_num = _num(dte)
        # Yahoo Finance sometimes reports D/E as percentage (e.g. 45.0) vs ratio (0.45)
        if dte_num is not None and dte_num > 10.0:
            dte_num = dte_num / 100.0

        return {
            "company_name": info.get("longName") or info.get("shortName") or STOCK_CATALOG.get(t, t),
            "pe_ratio": _num(pe),
            "roe": roe_num,
            "debt_to_equity": dte_num,
            "dividend_yield": div_num,
            "market_cap": _num(mcap),
            "sector_yf": info.get("sector") or STOCK_SECTORS.get(t, "Other"),
            "industry_yf": info.get("industry") or "N/A",
        }
    except Exception:
        return fallback


@st.cache_data(ttl=600, show_spinner=False)
def validate_gemini_key(candidate_key: str, candidate_model: str) -> tuple[bool, str]:
    cleaned = candidate_key.strip()
    if not cleaned:
        return False, "No API key entered"
    try:
        client = genai.Client(api_key=cleaned)
        resp = client.models.generate_content(
            model=candidate_model,
            contents="Reply with OK only.",
            config=types.GenerateContentConfig(
                temperature=0.0,
                max_output_tokens=10,
            ),
        )
        if resp and resp.text is not None:
            return True, f"Valid & active ({candidate_model})"
        return False, "Key responded with empty output"
    except Exception as exc:
        err_msg = str(exc)
        if "API_KEY_INVALID" in err_msg or "invalid api key" in err_msg.lower() or "400" in err_msg:
            return False, "Invalid API key"
        if "403" in err_msg or "permission" in err_msg.lower():
            return False, "Key valid but lacks model permission"
        if "429" in err_msg or "quota" in err_msg.lower():
            return False, "Rate/quota limit reached on key"
        return False, f"Could not verify key ({type(exc).__name__})"


# =============================================================================
# 4. PORTFOLIO METRICS ENGINE
# =============================================================================

def sanitize_holdings(raw_df: pd.DataFrame) -> pd.DataFrame:
    clean_df = raw_df.dropna(subset=["Stock", "Quantity", "Purchase_Price"]).copy()
    clean_df["Stock"] = clean_df["Stock"].astype(str).str.strip().str.upper()
    clean_df["Sector"] = clean_df["Sector"].fillna("Other").astype(str).str.strip()
    clean_df["Quantity"] = pd.to_numeric(clean_df["Quantity"], errors="coerce").fillna(0.0)
    clean_df["Purchase_Price"] = pd.to_numeric(clean_df["Purchase_Price"], errors="coerce").fillna(0.0)
    return clean_df[
        (clean_df["Stock"] != "")
        & (clean_df["Quantity"] > 0)
        & (clean_df["Purchase_Price"] > 0)
    ].copy()


def compute_portfolio_metrics(
    clean_df: pd.DataFrame,
    market_data: pd.DataFrame,
    available_stocks: list[str],
    rf_annual_pct: float = 6.5,
) -> dict:
    closing_prices = market_data[available_stocks].ffill()
    benchmark_prices = market_data["^NSEI"].ffill()

    filtered = clean_df[clean_df["Stock"].isin(available_stocks)].copy()
    filtered["Lot_Investment"] = filtered["Quantity"] * filtered["Purchase_Price"]

    stock_agg = (
        filtered.groupby("Stock", as_index=False)
        .agg(Quantity=("Quantity", "sum"), Investment=("Lot_Investment", "sum"))
    )
    stock_agg["Purchase_Price"] = np.where(
        stock_agg["Quantity"] > 0,
        stock_agg["Investment"] / stock_agg["Quantity"],
        0.0,
    )
    stock_sectors = filtered.groupby("Stock", as_index=False)["Sector"].last()
    portfolio = stock_agg.merge(stock_sectors, on="Stock", how="left")
    portfolio = portfolio[["Stock", "Sector", "Quantity", "Purchase_Price", "Investment"]]

    latest_prices = closing_prices.iloc[-1]
    portfolio["Current_Price"] = portfolio["Stock"].map(latest_prices)
    portfolio["Current_Value"] = portfolio["Quantity"] * portfolio["Current_Price"]
    portfolio["Profit_Loss"] = portfolio["Current_Value"] - portfolio["Investment"]
    portfolio["Return_Percentage"] = np.where(
        portfolio["Investment"] > 0,
        (portfolio["Profit_Loss"] / portfolio["Investment"]) * 100.0,
        0.0,
    )

    total_investment = float(portfolio["Investment"].sum())
    current_value = float(portfolio["Current_Value"].sum())
    total_profit_loss = current_value - total_investment
    overall_return = (total_profit_loss / total_investment * 100.0) if total_investment > 0 else 0.0
    portfolio["Allocation_Percentage"] = (
        (portfolio["Investment"] / total_investment * 100.0) if total_investment > 0 else 0.0
    )
    portfolio["Current_Weight_Pct"] = (
        (portfolio["Current_Value"] / current_value * 100.0) if current_value > 0 else 0.0
    )

    n_stocks = len(portfolio)
    equal_weight_pct = (100.0 / n_stocks) if n_stocks > 0 else 0.0
    portfolio["Target_Weight_Pct"] = equal_weight_pct
    portfolio["Drift_Pct"] = portfolio["Current_Weight_Pct"] - portfolio["Target_Weight_Pct"]

    # HHI Concentration (0 to 10,000 scale, plus normalized 0-100)
    hhi_value = float(np.sum((portfolio["Current_Weight_Pct"] / 100.0) ** 2) * 10000.0)
    hhi_label = (
        "Well Spread" if hhi_value < 1500 else ("Moderate Concentration" if hhi_value < 2500 else "Concentrated")
    )

    daily_returns = closing_prices.pct_change(fill_method=None)
    volatility = daily_returns.std().fillna(0.0) * np.sqrt(252) * 100.0
    risk_analysis = pd.DataFrame({"Stock": volatility.index, "Volatility": volatility.values})
    risk_analysis["Risk_Level"] = np.where(
        risk_analysis["Volatility"] < 20,
        "Low",
        np.where(risk_analysis["Volatility"] < 35, "Moderate", "High"),
    )

    sector_allocation = portfolio.groupby("Sector", as_index=False).agg(
        Investment=("Investment", "sum"),
        Current_Value=("Current_Value", "sum"),
        Profit_Loss=("Profit_Loss", "sum"),
    )
    sector_allocation["Allocation_Percentage"] = (
        sector_allocation["Investment"] / total_investment * 100.0 if total_investment > 0 else 0.0
    )
    sector_allocation["Current_Weight_Pct"] = (
        sector_allocation["Current_Value"] / current_value * 100.0 if current_value > 0 else 0.0
    )
    sector_allocation = sector_allocation.sort_values("Allocation_Percentage", ascending=False)

    weights = portfolio.groupby("Stock")["Investment"].sum().reindex(available_stocks).fillna(0.0)
    weights = weights / weights.sum() if weights.sum() > 0 else weights
    portfolio_daily_return = daily_returns.dropna().mul(weights, axis=1).sum(axis=1)
    portfolio_volatility = (
        float(portfolio_daily_return.std() * np.sqrt(252) * 100.0)
        if not portfolio_daily_return.empty
        else 0.0
    )

    stock_concentration = float(portfolio["Allocation_Percentage"].max())
    sector_concentration = float(sector_allocation["Allocation_Percentage"].max())

    volatility_score = min((portfolio_volatility / 50.0) * 100.0, 100.0)
    stock_concentration_score = min((stock_concentration / 50.0) * 100.0, 100.0)
    sector_concentration_score = min((sector_concentration / 60.0) * 100.0, 100.0)
    overall_risk_score = float(
        volatility_score * 0.50
        + stock_concentration_score * 0.25
        + sector_concentration_score * 0.25
    )
    overall_risk_level = (
        "Low Risk"
        if overall_risk_score < 35
        else ("Moderate Risk" if overall_risk_score < 65 else "High Risk")
    )

    correlation_matrix = daily_returns.corr().fillna(1.0 if len(available_stocks) == 1 else 0.0)
    if len(available_stocks) > 1:
        upper = np.triu(np.ones(correlation_matrix.shape), k=1).astype(bool)
        pair_w = np.outer(weights.values, weights.values)[upper]
        pair_c = correlation_matrix.to_numpy()[upper]
        valid = np.isfinite(pair_c) & (pair_w > 0)
        weighted_corr = float(np.average(pair_c[valid], weights=pair_w[valid])) if np.any(valid) else 0.0
    else:
        weighted_corr = 1.0

    diversification_score = float(((1.0 - weighted_corr) / 2.0) * 100.0)
    diversification_level = (
        "Low Diversification"
        if diversification_score < 40
        else ("Moderate Diversification" if diversification_score < 70 else "High Diversification")
    )

    quantities_s = portfolio.groupby("Stock")["Quantity"].sum().reindex(available_stocks)
    hist_val = closing_prices.mul(quantities_s, axis=1).sum(axis=1)
    bench_ret = benchmark_prices.pct_change(fill_method=None)
    port_ret = hist_val.pct_change(fill_method=None)

    comp = pd.concat([port_ret, bench_ret], axis=1).dropna()
    comp.columns = ["Portfolio", "Nifty 50"]
    cumulative_performance = (1.0 + comp).cumprod() * 100.0

    port_growth = (
        float(cumulative_performance["Portfolio"].iloc[-1] - 100.0)
        if not cumulative_performance.empty
        else 0.0
    )
    nifty_growth = (
        float(cumulative_performance["Nifty 50"].iloc[-1] - 100.0)
        if not cumulative_performance.empty
        else 0.0
    )

    # Risk-Adjusted & Benchmark Metrics (Beta, Alpha, Sharpe, Max Drawdown)
    n_obs = len(comp)
    rf_daily = (rf_annual_pct / 100.0) / 252.0
    if n_obs > 5:
        p_series = comp["Portfolio"]
        b_series = comp["Nifty 50"]
        var_b = float(np.var(b_series, ddof=1))
        cov_pb = float(np.cov(p_series, b_series, ddof=1)[0, 1])
        beta = (cov_pb / var_b) if var_b > 1e-12 else 1.0

        ann_p_ret = float((cumulative_performance["Portfolio"].iloc[-1] / 100.0) ** (252.0 / n_obs) - 1.0)
        ann_b_ret = float((cumulative_performance["Nifty 50"].iloc[-1] / 100.0) ** (252.0 / n_obs) - 1.0)
        rf_dec = rf_annual_pct / 100.0
        alpha_annual_pct = (ann_p_ret - (rf_dec + beta * (ann_b_ret - rf_dec))) * 100.0

        excess_daily = p_series - rf_daily
        std_daily = float(np.std(excess_daily, ddof=1))
        sharpe_ratio = (float(np.mean(excess_daily)) / std_daily) * np.sqrt(252.0) if std_daily > 1e-12 else 0.0

        cum_port = cumulative_performance["Portfolio"]
        running_max = cum_port.cummax()
        drawdown_series = (cum_port / running_max - 1.0) * 100.0
        max_drawdown_pct = float(drawdown_series.min())
    else:
        beta = 1.0
        alpha_annual_pct = 0.0
        sharpe_ratio = 0.0
        drawdown_series = pd.Series(dtype=float)
        max_drawdown_pct = 0.0

    # Sector cumulative performance (Base ₹100) for line graph in Allocation & Drift
    sector_map_all = dict(zip(portfolio["Stock"], portfolio["Sector"]))
    sector_series_dict = {}
    for sec in sorted(set(sector_map_all.values())):
        sec_stocks = [s for s in available_stocks if sector_map_all.get(s) == sec]
        if not sec_stocks:
            continue
        sec_q = portfolio[portfolio["Stock"].isin(sec_stocks)].set_index("Stock")["Quantity"].reindex(sec_stocks).fillna(0.0)
        sec_val = closing_prices[sec_stocks].mul(sec_q, axis=1).sum(axis=1)
        sec_ret = sec_val.pct_change(fill_method=None)
        sector_series_dict[sec] = sec_ret
    if sector_series_dict:
        sec_ret_df = pd.DataFrame(sector_series_dict).dropna(how="all").fillna(0.0)
        sector_cumulative_performance = (1.0 + sec_ret_df).cumprod() * 100.0
    else:
        sector_cumulative_performance = pd.DataFrame()

    # Sector vs Stock Contribution to P&L (sum equals total_profit_loss)
    stock_contrib = portfolio[["Stock", "Sector", "Investment", "Current_Value", "Profit_Loss", "Return_Percentage"]].copy()
    stock_contrib["PNL_Share_Pct"] = (
        np.where(abs(total_profit_loss) > 1e-6, (stock_contrib["Profit_Loss"] / total_profit_loss) * 100.0, 0.0)
    )
    sector_contrib = sector_allocation[["Sector", "Investment", "Current_Value", "Profit_Loss", "Allocation_Percentage"]].copy()
    sector_contrib["PNL_Share_Pct"] = (
        np.where(abs(total_profit_loss) > 1e-6, (sector_contrib["Profit_Loss"] / total_profit_loss) * 100.0, 0.0)
    )

    portfolio_summary = json.loads(
        json.dumps(
            {
                "Total Investment": round(total_investment, 2),
                "Current Portfolio Value": round(current_value, 2),
                "Total Profit/Loss": round(total_profit_loss, 2),
                "Overall Return Percentage": round(overall_return, 2),
                "Portfolio Volatility": round(portfolio_volatility, 2),
                "Beta vs Nifty 50": round(beta, 2),
                "Annualized Alpha Pct": round(alpha_annual_pct, 2),
                "Sharpe Ratio": round(sharpe_ratio, 2),
                "Max Drawdown Pct": round(max_drawdown_pct, 2),
                "HHI Concentration": round(hhi_value, 1),
                "Overall Risk Score": round(overall_risk_score, 2),
                "Overall Risk Level": overall_risk_level,
                "Diversification Score": round(diversification_score, 2),
                "Diversification Level": diversification_level,
                "Highest Stock Allocation": round(stock_concentration, 2),
                "Highest Sector Allocation": round(sector_concentration, 2),
                "Portfolio Benchmark Growth": round(port_growth, 2),
                "Nifty 50 Benchmark Growth": round(nifty_growth, 2),
                "Sector Allocation": sector_allocation.round(2).to_dict("records"),
                "Stock Details": portfolio[
                    ["Stock", "Sector", "Investment", "Current_Value", "Profit_Loss", "Return_Percentage", "Drift_Pct"]
                ]
                .round(2)
                .to_dict("records"),
            },
            default=lambda x: x.item() if isinstance(x, np.generic) else str(x),
        )
    )

    return {
        "closing_prices": closing_prices,
        "portfolio": portfolio,
        "risk_analysis": risk_analysis,
        "sector_allocation": sector_allocation,
        "correlation_matrix": correlation_matrix,
        "cumulative_performance": cumulative_performance,
        "drawdown_series": drawdown_series,
        "stock_contrib": stock_contrib,
        "sector_contrib": sector_contrib,
        "sector_cumulative_performance": sector_cumulative_performance,
        "total_investment": total_investment,
        "current_value": current_value,
        "total_profit_loss": total_profit_loss,
        "overall_return": overall_return,
        "portfolio_volatility": portfolio_volatility,
        "volatility_score": volatility_score,
        "stock_concentration_score": stock_concentration_score,
        "sector_concentration_score": sector_concentration_score,
        "overall_risk_score": overall_risk_score,
        "overall_risk_level": overall_risk_level,
        "weighted_corr": weighted_corr,
        "diversification_score": diversification_score,
        "diversification_level": diversification_level,
        "hhi_value": hhi_value,
        "hhi_label": hhi_label,
        "beta": beta,
        "alpha_annual_pct": alpha_annual_pct,
        "sharpe_ratio": sharpe_ratio,
        "max_drawdown_pct": max_drawdown_pct,
        "rf_annual_pct": rf_annual_pct,
        "port_growth": port_growth,
        "nifty_growth": nifty_growth,
        "portfolio_summary": portfolio_summary,
    }


# =============================================================================
# 5. AI ASSISTANT & INTENT ROUTING
# =============================================================================

def clean_question(question: str) -> str:
    return re.sub(r"[^a-zA-Z0-9 ]", " ", question.lower()).strip()


def identify_stock(question: str, valid_stocks: set[str]) -> str | None:
    q = clean_question(question)
    for alias in sorted(STOCK_ALIASES, key=len, reverse=True):
        if re.search(r"\b" + re.escape(alias) + r"\b", q):
            return STOCK_ALIASES[alias]
    for ticker, company_name in STOCK_CATALOG.items():
        short_name = clean_question(
            company_name.replace(" Ltd", "").replace(" Corporation", "").replace(" Industries", "")
        )
        if short_name and len(short_name) >= 3 and re.search(r"\b" + re.escape(short_name) + r"\b", q):
            return ticker
    for s in valid_stocks:
        stem = clean_question(s.replace(".NS", ""))
        if stem and re.search(r"\b" + re.escape(stem) + r"\b", q):
            return s
    return None


def identify_intent(question: str, valid_stocks: set[str]) -> str:
    q = clean_question(question)
    if q in {"hi", "hello", "hey", "how are you", "how are you doing", "good morning", "good afternoon", "good evening"}:
        return "greeting"
    if q in {"thanks", "thank you", "thanks a lot", "ty"}:
        return "thanks"
    if q in {"help", "who are you", "what can you do", "commands"}:
        return "help"
    if any(x in q for x in ["worst performer", "worst stock", "worst performing", "lowest return", "performed worst", "biggest loser", "low performer"]):
        return "worst_return"
    if any(x in q for x in ["best performer", "best stock", "best performing", "top performer", "highest return", "performed best", "high performer", "top gainer"]):
        return "best_return"
    if any(x in q for x in ["top stocks", "top three stocks", "top performers"]):
        return "top_stocks"
    if any(x in q for x in ["total investment", "money invested", "how much have i invested", "how much invested"]):
        return "total_investment"
    if any(x in q for x in ["current value", "portfolio worth", "how much is my portfolio worth", "present value"]):
        return "current_value"
    if any(x in q for x in ["profit loss", "profit or loss", "overall return", "pnl"]):
        return "profit_loss"
    if any(x in q for x in ["portfolio risk", "risk score", "how risky"]):
        return "risk"
    if any(x in q for x in ["biggest risk", "main risk factor"]):
        return "biggest_risk"
    if any(x in q for x in ["most volatile", "highest volatility", "volatility"]):
        return "volatility"
    if any(x in q for x in ["diversification", "diversified"]):
        return "diversification"
    if any(x in q for x in ["sector allocation", "sector exposure", "sector"]):
        return "sector"
    if any(x in q for x in ["compare with nifty", "beating nifty", "nifty 50", "beta", "alpha", "sharpe", "drawdown"]):
        return "benchmark"
    if any(x in q for x in ["correlation", "move together"]):
        return "correlation"
    if identify_stock(question, valid_stocks):
        return "stock_details"

    best_intent, best_score = "advanced", 0
    for intent, examples in INTENT_EXAMPLES.items():
        for ex in examples:
            score = max(fuzz.ratio(q, ex), fuzz.token_set_ratio(q, ex))
            if score > best_score:
                best_score, best_intent = score, intent
    return best_intent if best_score >= 82 else "advanced"


def generate_ai_reply(
    api_key: str,
    model_name: str,
    portfolio_summary: dict,
    recent_history: list[dict],
    question: str,
) -> str:
    if not api_key:
        return (
            "I handled deterministic portfolio lookups offline, and I can also answer open-ended "
            "or analytical questions with Gemini—just add a **Gemini API Key** in the sidebar."
        )

    prompt = f"""
You are an AI assistant for an Indian stock portfolio analysis application.

PORTFOLIO DATA:
{json.dumps(portfolio_summary, separators=(",", ":"))}

RECENT CONVERSATION:
{json.dumps(recent_history[-4:], separators=(",", ":"))}

USER QUESTION:
{question}

STRICT RULES:
1. Use only the supplied portfolio data for portfolio-specific facts.
2. Never invent stock prices, returns, quantities or financial figures.
3. If information is unavailable, clearly say so.
4. Do not present historical prices as live market prices.
5. Explain risk scores as project-defined scores.
6. Do not guarantee future returns.
7. Do not give direct buy or sell recommendations.
8. Use conversation history to understand follow-up questions.
9. Explain concepts in simple language.
10. If a question is unrelated to portfolio analysis, politely explain your purpose.

Give a direct and concise answer.
"""
    client = genai.Client(api_key=api_key)
    models_to_try = [model_name] + [m for m in ["gemini-3.8-flash", "gemini-3.5-flash-lite"] if m != model_name]

    last_err = None
    for m in models_to_try:
        for attempt in range(2):
            try:
                resp = client.models.generate_content(
                    model=m,
                    contents=prompt,
                    config=types.GenerateContentConfig(temperature=0.2, max_output_tokens=500),
                )
                if resp.text:
                    return resp.text
            except Exception as e:
                last_err = e
                if "503" in str(e) and attempt == 0:
                    time.sleep(1.5)
                    continue
                break
    return f"AI service error ({type(last_err).__name__}): {last_err}"


def answer_portfolio_question(
    user_q: str,
    metrics: dict,
    valid_stock_set: set[str],
    api_key: str,
    model_name: str,
) -> str:
    portfolio = metrics["portfolio"]
    risk_analysis = metrics["risk_analysis"]
    sector_allocation = metrics["sector_allocation"]
    correlation_matrix = metrics["correlation_matrix"]

    stock_lookup = portfolio.drop_duplicates(subset=["Stock"], keep="last").set_index("Stock").to_dict(orient="index")
    vol_lookup = risk_analysis.set_index("Stock").to_dict(orient="index")

    intent = identify_intent(user_q, valid_stock_set)
    ticker = identify_stock(user_q, valid_stock_set)
    if ticker:
        st.session_state.last_stock = ticker

    q_clean = clean_question(user_q)
    if (
        not ticker
        and st.session_state.last_stock
        and any(k in q_clean for k in ["what about", "tell me more", "how is it", "its return", "its profit", "that stock"])
    ):
        ticker = st.session_state.last_stock
        intent = "stock_details"

    money = lambda v: f"₹{v:,.2f}"

    if intent == "greeting":
        return "Hello! Ask me about your holdings, P&L, Beta/Sharpe/Drawdown, drift, sectors, or Nifty 50 performance."
    if intent == "thanks":
        return "You're welcome! Ask another question anytime."
    if intent == "help":
        return (
            "I can answer portfolio value, P&L, top/worst stocks, individual stock stats, "
            "risk score, Beta/Alpha/Sharpe/Max Drawdown, HHI & drift, sectors, correlation, and Nifty 50 comparison."
        )
    if intent == "summary":
        return (
            f"**Portfolio Overview**\n"
            f"- Total Investment: {money(metrics['total_investment'])}\n"
            f"- Current Value: {money(metrics['current_value'])}\n"
            f"- Profit/Loss: {money(metrics['total_profit_loss'])} ({metrics['overall_return']:.2f}%)\n"
            f"- Risk: {metrics['overall_risk_level']} ({metrics['overall_risk_score']:.2f}/100)\n"
            f"- Beta: {metrics['beta']:.2f} | Sharpe: {metrics['sharpe_ratio']:.2f} | Max DD: {metrics['max_drawdown_pct']:.2f}%"
        )
    if intent == "total_investment":
        return f"Total Investment: **{money(metrics['total_investment'])}**"
    if intent == "current_value":
        return f"Current Portfolio Value: **{money(metrics['current_value'])}**"
    if intent == "profit_loss":
        return f"Total Profit/Loss: **{money(metrics['total_profit_loss'])}** (**{metrics['overall_return']:.2f}%**)"
    if intent in {"best_return", "worst_return"}:
        row = portfolio.loc[portfolio["Return_Percentage"].idxmax() if intent == "best_return" else portfolio["Return_Percentage"].idxmin()]
        return f"**{row['Stock']}** — Return: **{row['Return_Percentage']:.2f}%**, P&L: **{money(row['Profit_Loss'])}**"
    if intent in {"highest_profit", "lowest_profit"}:
        row = portfolio.loc[portfolio["Profit_Loss"].idxmax() if intent == "highest_profit" else portfolio["Profit_Loss"].idxmin()]
        return f"**{row['Stock']}** — P&L: **{money(row['Profit_Loss'])}**, Return: **{row['Return_Percentage']:.2f}%**"
    if intent == "top_stocks":
        top3 = portfolio.nlargest(3, "Return_Percentage")[["Stock", "Return_Percentage", "Profit_Loss"]].round(2)
        return "Top Performing Stocks:\n" + top3.to_string(index=False)
    if intent == "stock_details" and ticker in stock_lookup:
        row = stock_lookup[ticker]
        v_info = vol_lookup.get(ticker, {})
        return (
            f"**{ticker}** ({row.get('Sector', 'N/A')})\n"
            f"- Qty: {row['Quantity']} | Price: {money(row['Current_Price'])}\n"
            f"- Invested: {money(row['Investment'])} | Value: {money(row['Current_Value'])}\n"
            f"- P&L: {money(row['Profit_Loss'])} ({row['Return_Percentage']:.2f}%)\n"
            f"- Drift vs Equal Wt: {row['Drift_Pct']:+.2f} pp\n"
            f"- Annualised Volatility: {v_info.get('Volatility', 0):.2f}% ({v_info.get('Risk_Level', 'N/A')})"
        )
    if intent in {"highest_allocation", "lowest_allocation"}:
        row = portfolio.loc[portfolio["Allocation_Percentage"].idxmax() if intent == "highest_allocation" else portfolio["Allocation_Percentage"].idxmin()]
        return f"**{row['Stock']}** has **{row['Allocation_Percentage']:.2f}%** of total investment."
    if intent == "risk":
        return (
            f"Risk Score: **{metrics['overall_risk_score']:.2f}/100** ({metrics['overall_risk_level']}) | "
            f"Volatility: **{metrics['portfolio_volatility']:.2f}%** | Max DD: **{metrics['max_drawdown_pct']:.2f}%**"
        )
    if intent == "biggest_risk":
        factors = {
            "Volatility": metrics["volatility_score"],
            "Stock Concentration": metrics["stock_concentration_score"],
            "Sector Concentration": metrics["sector_concentration_score"],
        }
        top_f = max(factors, key=factors.get)
        return f"Biggest Risk Factor: **{top_f}** (**{factors[top_f]:.2f}/100**)"
    if intent == "volatility":
        row = risk_analysis.loc[risk_analysis["Volatility"].idxmax()]
        return f"Most Volatile: **{row['Stock']}** (**{row['Volatility']:.2f}%**, {row['Risk_Level']})"
    if intent == "diversification":
        return (
            f"Diversification Score: **{metrics['diversification_score']:.2f}/100** ({metrics['diversification_level']}) | "
            f"HHI: **{metrics['hhi_value']:.0f}** ({metrics['hhi_label']})"
        )
    if intent == "sector":
        return sector_allocation[["Sector", "Investment", "Allocation_Percentage"]].round(2).to_string(index=False)
    if intent == "benchmark":
        p_g, n_g = metrics["port_growth"], metrics["nifty_growth"]
        return (
            f"Portfolio Growth: **{p_g:.2f}%** vs Nifty 50: **{n_g:.2f}%** (Diff: **{p_g - n_g:+.2f} pp**)\n"
            f"- Beta: **{metrics['beta']:.2f}** | Alpha: **{metrics['alpha_annual_pct']:+.2f}%** | Sharpe: **{metrics['sharpe_ratio']:.2f}**"
        )
    if intent == "correlation":
        return correlation_matrix.round(2).to_string()

    return generate_ai_reply(api_key, model_name, metrics["portfolio_summary"], st.session_state.messages, user_q)


# =============================================================================
# 6. SIDEBAR & DASHBOARD RENDERING
# =============================================================================

def render_sidebar() -> tuple[str, float, str, str]:
    logo_uri = LOGO_DATA_URI
    with st.sidebar:
        st.markdown(
            f"""
            <div style="display:flex;align-items:center;gap:10px;margin-bottom:10px;">
                <img src="{logo_uri}" alt="AlphaPulse" style="width:34px;height:34px;border-radius:9px;">
                <div>
                    <div style="font-weight:800;font-size:0.98rem;color:#f8fafc;line-height:1.1;">AlphaPulse</div>
                    <div style="font-size:0.70rem;color:#94a3b8;letter-spacing:0.04em;">NSE EQUITY DESK</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption("Workspace Controls")
        period = st.selectbox("Lookback Period", ["6mo", "1y", "2y", "5y"], index=1)
        rf_annual_pct = st.number_input(
            "Risk-Free Rate (% p.a. for Sharpe)",
            min_value=0.0,
            max_value=15.0,
            value=6.5,
            step=0.25,
        )

        secret_key = ""
        secrets_paths = [
            os.path.join(os.path.expanduser("~"), ".streamlit", "secrets.toml"),
            os.path.join(os.getcwd(), ".streamlit", "secrets.toml"),
        ]
        if any(os.path.exists(p) for p in secrets_paths):
            try:
                secret_key = st.secrets.get("GEMINI_API_KEY", "")
            except Exception:
                secret_key = ""

        default_key = secret_key or os.environ.get("GEMINI_API_KEY", "")
        api_key = st.text_input(
            "Gemini API Key",
            value=default_key,
            type="password",
            help="Powers custom/analytical AI answers in the assistant when a question goes beyond instant portfolio lookups.",
        )
        model_name = st.selectbox("Gemini Model", ["gemini-3.5-flash-lite", "gemini-3.8-flash"], index=0)
        if api_key.strip():
            is_valid_key, key_status_msg = validate_gemini_key(api_key.strip(), model_name)
            if is_valid_key:
                st.success(f"✅ {key_status_msg}")
            else:
                st.error(f"❌ {key_status_msg}")
        else:
            st.caption("ℹ️ Optional: Local portfolio queries work without a key; add one for custom AI analysis.")

        st.divider()
        st.subheader("Manage Holdings")
        st.caption("Edit cells directly or use the Add / Remove tools below.")

        st.session_state.setdefault("editor_version", 0)
        edited_df = st.data_editor(
            st.session_state.holdings_df,
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
            key=f"sidebar_holdings_editor_{st.session_state.editor_version}",
        )
        if not edited_df.equals(st.session_state.holdings_df):
            st.session_state.holdings_df = edited_df.copy()
            save_persisted_portfolio(st.session_state.holdings_df)
        if st.button("💾 Save Holdings", use_container_width=True, key="save_holdings_btn"):
            if save_persisted_portfolio(st.session_state.holdings_df):
                st.session_state.portfolio_saved_notice = "Saved to saved_portfolio.json"
                st.rerun()
            else:
                st.warning("Could not write saved_portfolio.json on this host.")
        if st.session_state.get("portfolio_saved_notice"):
            st.caption(f"✅ {st.session_state.portfolio_saved_notice}")

        with st.expander("➕ Add Holding", expanded=False):
            search_query = st.text_input(
                "Search Company Name or Ticker",
                placeholder="Type e.g. Reliance, OIL, TCS, ITC...",
                key="stock_dropdown_search",
            )
            all_choices = [f"{name} ({ticker})" for ticker, name in STOCK_CATALOG.items()]
            if search_query.strip():
                sq = search_query.strip().lower()
                filtered_choices = [c for c in all_choices if sq in c.lower()]
            else:
                filtered_choices = all_choices

            if not filtered_choices:
                st.warning("No matching stock found in catalog. Try another name or ticker.")
            else:
                selected_choice = st.selectbox("Matching Stock", filtered_choices, key="matching_stock_select")
                match = re.search(r"\(([^()]+)\)$", selected_choice)
                selected_ticker = match.group(1).strip().upper() if match else selected_choice.strip().upper()

                detected_sector = get_stock_sector(selected_ticker)
                st.caption(f"Auto-detected Sector: **{detected_sector}**")

                with st.form("add_holding_form", clear_on_submit=True):
                    new_qty = st.number_input("Quantity", min_value=1.0, value=10.0, step=1.0)
                    new_price = st.number_input("Purchase Price (₹)", min_value=0.01, value=500.0, step=10.0)
                    submitted_add = st.form_submit_button("Add to Portfolio", use_container_width=True)

                    if submitted_add:
                        row_to_add = pd.DataFrame(
                            {
                                "Stock": [selected_ticker],
                                "Sector": [detected_sector],
                                "Quantity": [float(new_qty)],
                                "Purchase_Price": [float(new_price)],
                            }
                        )
                        st.session_state.holdings_df = pd.concat(
                            [st.session_state.holdings_df, row_to_add], ignore_index=True
                        )
                        save_persisted_portfolio(st.session_state.holdings_df)
                        st.session_state.editor_version += 1
                        st.rerun()

        current_tickers_for_remove = (
            st.session_state.holdings_df["Stock"].dropna().astype(str).str.strip().str.upper().tolist()
        )
        current_tickers_for_remove = [t for t in dict.fromkeys(current_tickers_for_remove) if t]

        with st.expander("🗑️ Remove Holding", expanded=False):
            if current_tickers_for_remove:
                remove_labels = [
                    f"{STOCK_CATALOG[t]} ({t})" if t in STOCK_CATALOG else t
                    for t in current_tickers_for_remove
                ]
                label_to_ticker = dict(zip(remove_labels, current_tickers_for_remove))
                chosen_remove_label = st.selectbox("Select Stock to Remove", remove_labels)
                stock_to_remove = label_to_ticker[chosen_remove_label]
                if st.button("Remove Selected Stock", use_container_width=True):
                    st.session_state.holdings_df = st.session_state.holdings_df[
                        st.session_state.holdings_df["Stock"].astype(str).str.strip().str.upper()
                        != stock_to_remove
                    ].reset_index(drop=True)
                    save_persisted_portfolio(st.session_state.holdings_df)
                    st.session_state.editor_version += 1
                    st.rerun()
            else:
                st.caption("No holdings available to remove.")

        if st.button("↺ Reset to Default Portfolio", use_container_width=True):
            st.session_state.holdings_df = DEFAULT_PORTFOLIO.copy()
            save_persisted_portfolio(st.session_state.holdings_df)
            st.session_state.editor_version += 1
            st.rerun()

    return period, float(rf_annual_pct), api_key, model_name


def render_dashboard(metrics: dict, period: str):
    portfolio = metrics["portfolio"]
    sector_allocation = metrics["sector_allocation"]
    cumulative_performance = metrics["cumulative_performance"]
    drawdown_series = metrics["drawdown_series"]
    risk_analysis = metrics["risk_analysis"]
    correlation_matrix = metrics["correlation_matrix"]
    closing_prices = metrics["closing_prices"]
    stock_contrib = metrics["stock_contrib"]
    sector_contrib = metrics["sector_contrib"]

    st.markdown("#### Executive Analytics")
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "Overview & P&L",
            "Benchmark & Risk",
            "Stock Deep Dive",
            "Allocation & Drift",
            "Holdings Table",
        ]
    )

    # -------------------------------------------------------------------------
    # TAB 1: Overview & P&L (kept & polished)
    # -------------------------------------------------------------------------
    with tab1:
        overview_df = portfolio.copy()
        overview_df["Stock_Label"] = overview_df["Stock"].str.replace(".NS", "", regex=False)

        c1, c2 = st.columns(2, gap="medium")
        fig_alloc = px.pie(
            overview_df,
            names="Stock_Label",
            values="Investment",
            custom_data=["Stock", "Allocation_Percentage", "Current_Value"],
            title="Stock Allocation",
            hole=0.48,
        )
        alloc_hover = [
            f"<b>{s}</b><br>Invested: ₹{inv:,.2f} ({pct:.2f}%)<br>Current Value: ₹{val:,.2f}"
            for s, inv, pct, val in zip(
                overview_df["Stock"],
                overview_df["Investment"],
                overview_df["Allocation_Percentage"],
                overview_df["Current_Value"],
            )
        ]
        fig_alloc.update_traces(
            domain=dict(x=[0.04, 0.96], y=[0.18, 0.96]),
            textposition="inside",
            texttemplate="%{percent:.2%}",
            customdata=alloc_hover,
            hovertemplate="%{customdata}<extra></extra>",
        )
        with c1:
            render_chart(fig_alloc, key="alloc_chart", height=340, horizontal_legend=True, bottom_margin=84, left_margin=16)

        fig_sec = px.pie(
            sector_allocation,
            names="Sector",
            values="Investment",
            custom_data=["Allocation_Percentage"],
            title="Sector Exposure",
            hole=0,
        )
        sec_hover = [
            f"<b>{lbl}</b><br>Invested: ₹{inv:,.2f} ({pct:.2f}%)"
            for lbl, inv, pct in zip(
                sector_allocation["Sector"],
                sector_allocation["Investment"],
                sector_allocation["Allocation_Percentage"],
            )
        ]
        fig_sec.update_traces(
            domain=dict(x=[0.04, 0.96], y=[0.18, 0.96]),
            textposition="inside",
            texttemplate="%{percent:.2%}",
            customdata=sec_hover,
            hovertemplate="%{customdata}<extra></extra>",
        )
        with c2:
            render_chart(fig_sec, key="sector_chart", height=340, horizontal_legend=True, bottom_margin=84, left_margin=16)

        pnl_df = overview_df.copy()
        pnl_df["PNL_Status"] = np.where(
            pnl_df["Profit_Loss"] > 0.01,
            "Profit",
            np.where(pnl_df["Profit_Loss"] < -0.01, "Loss", "Break-even"),
        )
        fig_pnl = px.bar(
            pnl_df,
            x="Stock_Label",
            y="Profit_Loss",
            color="PNL_Status",
            color_discrete_map={"Profit": "#22c55e", "Loss": "#ef4444", "Break-even": "#94a3b8"},
            category_orders={"PNL_Status": ["Profit", "Loss", "Break-even"]},
            custom_data=["Stock", "Purchase_Price", "Current_Price", "Quantity", "Return_Percentage"],
            title="Stock-wise Profit / Loss (₹)",
            labels={"Stock_Label": "Stock", "Profit_Loss": "Profit / Loss (₹)", "PNL_Status": "Status"},
        )
        pnl_hover = [
            f"<b>{s}</b><br>Profit / Loss: ₹{pnl:,.2f} ({ret:+.2f}%)<br>"
            f"Avg Buy: ₹{buy:,.2f} | Latest: ₹{cur:,.2f}<br>Qty: {qty:,.0f}"
            for s, pnl, ret, buy, cur, qty in zip(
                pnl_df["Stock"],
                pnl_df["Profit_Loss"],
                pnl_df["Return_Percentage"],
                pnl_df["Purchase_Price"],
                pnl_df["Current_Price"],
                pnl_df["Quantity"],
            )
        ]
        fig_pnl.update_traces(
            customdata=pnl_hover,
            hovertemplate="%{customdata}<extra></extra>",
        )
        fig_pnl.update_xaxes(tickangle=-25 if len(pnl_df) > 6 else 0)
        fig_pnl.add_hline(y=0, line_width=1.2, line_color="#64748b", opacity=0.8)
        pnl_h = 330 if len(pnl_df) <= 10 else min(520, 330 + (len(pnl_df) - 10) * 14)
        render_chart(fig_pnl, key="pnl_chart", height=pnl_h, horizontal_legend=True)

    # -------------------------------------------------------------------------
    # TAB 2: Benchmark & Risk (+ Beta, Alpha, Sharpe, Max Drawdown)
    # -------------------------------------------------------------------------
    with tab2:
        m1, m2, m3, m4 = st.columns(4, gap="small")
        m1.metric("Beta (vs Nifty)", f"{metrics['beta']:.2f}")
        m2.metric("Alpha (Ann.)", f"{metrics['alpha_annual_pct']:+.2f}%")
        m3.metric("Sharpe Ratio", f"{metrics['sharpe_ratio']:.2f}", f"Rf {metrics['rf_annual_pct']:.1f}%")
        m4.metric("Max Drawdown", f"{metrics['max_drawdown_pct']:.2f}%")

        fig_bench = px.line(
            cumulative_performance.round(2),
            title="Portfolio vs Nifty 50 (Base ₹100)",
            labels={"value": "Indexed Value (₹)", "Date": "Date", "variable": "Series"},
        )
        fig_bench.update_traces(
            hovertemplate="<b>%{fullData.name}</b><br>Date: %{x|%d %b %Y}<br>Index: ₹%{y:,.2f}<extra></extra>"
        )
        fig_bench.update_layout(hovermode="x unified")
        fig_bench.update_xaxes(tickangle=0)
        render_chart(fig_bench, key="bench_chart", height=275, horizontal_legend=True)

        if not drawdown_series.empty:
            fig_dd = go.Figure()
            fig_dd.add_trace(
                go.Scatter(
                    x=drawdown_series.index,
                    y=np.round(drawdown_series.values, 2),
                    mode="lines",
                    name="Drawdown (%)",
                    line=dict(color="#ef4444", width=1.8),
                    fill="tozeroy",
                    fillcolor="rgba(239, 68, 68, 0.18)",
                    hovertemplate="Date: %{x|%d %b %Y}<br>Drawdown: %{y:.2f}%<extra></extra>",
                )
            )
            fig_dd.update_layout(title="Portfolio Underwater Drawdown (%)")
            render_chart(fig_dd, key="dd_chart", height=205, horizontal_legend=False)

        # Full-width stacked layout so adding 15-30+ stocks stays spacious and readable
        vol_df = risk_analysis.copy()
        vol_df["Stock_Label"] = vol_df["Stock"].str.replace(".NS", "", regex=False)
        vol_sorted = vol_df.sort_values("Volatility", ascending=True)

        st.markdown(
            '<div class="panel-card" style="padding:12px 14px;margin-top:8px;">'
            '<div class="panel-title" style="margin-bottom:2px;">Annualised Volatility &amp; Risk Tiers</div>'
            '<div class="panel-sub">Sorted low-to-high; scales automatically as you add holdings.</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        fig_vol = px.bar(
            vol_sorted,
            x="Volatility",
            y="Stock_Label",
            orientation="h",
            color="Risk_Level",
            color_discrete_map={"Low": "#38bdf8", "Moderate": "#f59e0b", "High": "#ef4444"},
            custom_data=["Stock", "Risk_Level"],
            title="Annualised Volatility (%)",
            labels={"Stock_Label": "", "Volatility": "Annualised Volatility (%)", "Risk_Level": ""},
        )
        vol_hover = [
            f"<b>{s}</b><br>Volatility: {v:.2f}% ({lvl})"
            for s, v, lvl in zip(
                vol_sorted["Stock"],
                vol_sorted["Volatility"],
                vol_sorted["Risk_Level"],
            )
        ]
        fig_vol.update_traces(
            customdata=vol_hover,
            hovertemplate="%{customdata}<extra></extra>",
        )
        vol_h = max(280, min(780, len(vol_sorted) * 36 + 110))
        render_chart(fig_vol, key="vol_chart", height=vol_h, horizontal_legend=True, bottom_margin=72, left_margin=56)

        full_tickers = list(correlation_matrix.columns)
        st.markdown(
            '<div class="panel-card" style="padding:12px 14px;margin-top:10px;">'
            '<div class="panel-title" style="margin-bottom:2px;">Return Correlation Matrix</div>'
            '<div class="panel-sub">Pairwise daily return correlation (-1 to +1); filter by sector or ticker and cap size.</div>'
            '</div>',
            unsafe_allow_html=True,
        )

        f_col1, f_col2, f_col3 = st.columns([1.0, 1.2, 1.0], gap="small")
        sector_map = dict(zip(portfolio["Stock"], portfolio["Sector"]))
        available_sectors = ["All Sectors"] + sorted({sector_map.get(t, "Other") for t in full_tickers})
        with f_col1:
            corr_sector = st.selectbox("Sector filter", available_sectors, key="corr_sector_filter")
        with f_col2:
            corr_search = st.text_input(
                "Filter tickers in matrix",
                placeholder="e.g. HDFC, TCS, OIL (comma-separated)",
                key="corr_ticker_filter",
            )
        with f_col3:
            max_cap = max(2, len(full_tickers))
            default_cap = min(10, max_cap)
            top_n_corr = st.slider(
                "Max stocks shown",
                min_value=2,
                max_value=max_cap,
                value=default_cap,
                key="corr_top_n_slider",
            )

        pool_tickers = full_tickers
        if corr_sector != "All Sectors":
            sector_matches = [t for t in full_tickers if sector_map.get(t, "Other") == corr_sector]
            if len(sector_matches) >= 2:
                pool_tickers = sector_matches
            else:
                st.caption(f"{corr_sector} has fewer than 2 stocks; showing all holdings for correlation.")

        if corr_search.strip():
            tokens = [t.strip().upper().replace(".NS", "") for t in corr_search.split(",") if t.strip()]
            matched = [
                t for t in pool_tickers
                if any(tok in t.upper().replace(".NS", "") for tok in tokens)
            ]
            if matched:
                selected_corr_tickers = matched
            else:
                st.caption("No matching tickers for filter; showing top holdings by weight.")
                selected_corr_tickers = (
                    portfolio[portfolio["Stock"].isin(pool_tickers)]
                    .sort_values("Current_Weight_Pct", ascending=False)["Stock"]
                    .head(top_n_corr)
                    .tolist()
                )
        else:
            weighted_order = (
                portfolio[portfolio["Stock"].isin(pool_tickers)]
                .sort_values("Current_Weight_Pct", ascending=False)["Stock"]
                .tolist()
            )
            ordered = [t for t in weighted_order if t in pool_tickers] + [
                t for t in pool_tickers if t not in weighted_order
            ]
            selected_corr_tickers = ordered[:top_n_corr]

        corr_sub = correlation_matrix.reindex(index=selected_corr_tickers, columns=selected_corr_tickers)
        short_tickers = [s.replace(".NS", "") for s in selected_corr_tickers]
        corr_display = corr_sub.copy()
        corr_display.index = short_tickers
        corr_display.columns = short_tickers
        custom_pair_grid = [
            [[selected_corr_tickers[r], selected_corr_tickers[c]] for c in range(len(selected_corr_tickers))]
            for r in range(len(selected_corr_tickers))
        ]

        show_cells = len(selected_corr_tickers) <= 10
        fig_corr = px.imshow(
            corr_display,
            text_auto=".2f" if show_cells else False,
            color_continuous_scale="RdBu_r",
            range_color=[-1, 1],
            title="Return Correlation Matrix",
            labels={"x": "", "y": "", "color": "Corr"},
        )
        corr_vals = corr_sub.to_numpy(dtype=float)
        corr_hover_grid = [
            [
                f"<b>{selected_corr_tickers[r]}</b> vs <b>{selected_corr_tickers[c]}</b><br>Correlation: {corr_vals[r, c]:.2f}"
                for c in range(len(selected_corr_tickers))
            ]
            for r in range(len(selected_corr_tickers))
        ]
        fig_corr.update_traces(
            customdata=corr_hover_grid,
            hovertemplate="%{customdata}<extra></extra>",
        )
        fig_corr.update_xaxes(tickangle=-35 if len(selected_corr_tickers) > 4 else 0, side="bottom")
        fig_corr.update_yaxes(tickangle=0)
        corr_h = max(360, min(820, len(selected_corr_tickers) * 46 + 130))
        render_chart(fig_corr, key="corr_chart", height=corr_h, horizontal_legend=False, bottom_margin=76, left_margin=56)

        st.caption(
            f"Diversification Score: **{metrics['diversification_score']:.2f}/100** "
            f"({metrics['diversification_level']}) • HHI: **{metrics['hhi_value']:.0f}** ({metrics['hhi_label']})"
        )

    # -------------------------------------------------------------------------
    # TAB 3: Stock Deep Dive (52W H/L, 50/200-DMA, fundamentals w/ N/A fallback)
    # -------------------------------------------------------------------------
    with tab3:
        stock_options = portfolio["Stock"].tolist()
        stock_labels = [
            f"{STOCK_CATALOG[s]} ({s})" if s in STOCK_CATALOG else s for s in stock_options
        ]
        label_map = dict(zip(stock_labels, stock_options))

        sel_col, info_col = st.columns([1.2, 1.8], gap="medium")
        with sel_col:
            chosen_label = st.selectbox("Select Holding", stock_labels, key="deep_dive_stock_select")
        selected_stock = label_map[chosen_label]

        series = closing_prices[selected_stock].dropna()
        fundamentals = fetch_stock_fundamentals(selected_stock)

        with info_col:
            st.markdown(
                f"""
                <div class="panel-card" style="margin-bottom:4px;">
                    <div class="panel-title">{fundamentals['company_name']} — {selected_stock}</div>
                    <div class="panel-sub">YF Sector: <b>{fundamentals['sector_yf']}</b> • Industry: <b>{fundamentals['industry_yf']}</b></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if not series.empty:
            last_px = float(series.iloc[-1])
            window_52w = series.tail(min(len(series), 252))
            high_52w = float(window_52w.max())
            low_52w = float(window_52w.min())
            dist_high_pct = ((last_px - high_52w) / high_52w * 100.0) if high_52w > 0 else 0.0
            dist_low_pct = ((last_px - low_52w) / low_52w * 100.0) if low_52w > 0 else 0.0

            dma_50 = float(series.tail(50).mean()) if len(series) >= 50 else float(series.mean())
            dma_200 = float(series.tail(200).mean()) if len(series) >= 200 else float(series.mean())
            dma_50_label = "Above 50-DMA" if last_px >= dma_50 else "Below 50-DMA"
            dma_200_label = "Above 200-DMA" if last_px >= dma_200 else "Below 200-DMA"

            k_a, k_b, k_c, k_d = st.columns(4, gap="small")
            k_a.metric("From 52W High", f"{dist_high_pct:+.2f}%", f"High ₹{high_52w:,.2f}")
            k_b.metric("From 52W Low", f"{dist_low_pct:+.2f}%", f"Low ₹{low_52w:,.2f}")
            k_c.metric("50-DMA Trend", f"₹{dma_50:,.2f}", dma_50_label)
            k_d.metric("200-DMA Trend", f"₹{dma_200:,.2f}", dma_200_label)

            trend_df = pd.DataFrame({"Close": series})
            if len(series) >= 50:
                trend_df["50-DMA"] = series.rolling(50).mean()
            if len(series) >= 200:
                trend_df["200-DMA"] = series.rolling(200).mean()

            fig_px = px.line(
                trend_df.round(2),
                title=f"{selected_stock} Price & Moving Averages ({period})",
                labels={"value": "Price (₹)", "Date": "Date", "variable": "Series"},
            )
            fig_px.update_layout(hovermode="x unified")
            render_chart(fig_px, key="deep_dive_px_chart", height=290, horizontal_legend=True)

        pe_str = f"{fundamentals['pe_ratio']:.2f}x" if fundamentals["pe_ratio"] is not None else "N/A"
        roe_str = f"{fundamentals['roe']:.2f}%" if fundamentals["roe"] is not None else "N/A"
        dte_str = f"{fundamentals['debt_to_equity']:.2f}x" if fundamentals["debt_to_equity"] is not None else "N/A"
        div_str = f"{fundamentals['dividend_yield']:.2f}%" if fundamentals["dividend_yield"] is not None else "N/A"
        mcap_val = fundamentals["market_cap"]
        if mcap_val is not None:
            mcap_str = f"₹{mcap_val / 1e7:,.0f} Cr"
        else:
            mcap_str = "N/A"

        st.markdown(
            f"""
            <div class="panel-card">
                <div class="panel-title">Best-Effort Fundamentals (Yahoo Finance • N/A Fallback)</div>
                <div class="fund-grid">
                    <div class="fund-tile"><div class="fund-k">P/E Ratio</div><div class="fund-v">{pe_str}</div></div>
                    <div class="fund-tile"><div class="fund-k">ROE</div><div class="fund-v">{roe_str}</div></div>
                    <div class="fund-tile"><div class="fund-k">Debt / Equity</div><div class="fund-v">{dte_str}</div></div>
                    <div class="fund-tile"><div class="fund-k">Dividend Yield</div><div class="fund-v">{div_str}</div></div>
                    <div class="fund-tile"><div class="fund-k">Market Cap</div><div class="fund-v">{mcap_str}</div></div>
                    <div class="fund-tile"><div class="fund-k">52W Range</div><div class="fund-v">₹{low_52w:,.0f}–₹{high_52w:,.0f}</div></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # -------------------------------------------------------------------------
    # TAB 4: Allocation & Drift (Actual vs Equal/Target, HHI, P&L Attribution)
    # -------------------------------------------------------------------------
    with tab4:
        a1, a2, a3 = st.columns(3, gap="small")
        a1.metric("HHI Concentration", f"{metrics['hhi_value']:.0f}", metrics["hhi_label"])
        a2.metric("Max Drift (abs)", f"{portfolio['Drift_Pct'].abs().max():.2f} pp")
        a3.metric("Equal Target Wt", f"{portfolio['Target_Weight_Pct'].iloc[0]:.2f}%")

        # 1. Dumbbell / Lollipop Drift Chart (distinct from horizontal bar)
        drift_df = portfolio.copy()
        drift_df["Stock_Label"] = drift_df["Stock"].str.replace(".NS", "", regex=False)
        drift_df = drift_df.sort_values("Drift_Pct", ascending=True)
        fig_drift = go.Figure()
        for _, row in drift_df.iterrows():
            color = "#f59e0b" if row["Drift_Pct"] >= 0 else "#38bdf8"
            fig_drift.add_trace(
                go.Scatter(
                    x=[row["Target_Weight_Pct"], row["Current_Weight_Pct"]],
                    y=[row["Stock_Label"], row["Stock_Label"]],
                    mode="lines",
                    line=dict(color=color, width=3.5),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
        drift_target_hover = [
            f"<b>{lbl}</b><br>Target: {t:.2f}%"
            for lbl, t in zip(drift_df["Stock_Label"], drift_df["Target_Weight_Pct"])
        ]
        fig_drift.add_trace(
            go.Scatter(
                x=drift_df["Target_Weight_Pct"],
                y=drift_df["Stock_Label"],
                mode="markers",
                name="Equal Target %",
                marker=dict(color="#94a3b8", size=9, symbol="diamond"),
                customdata=drift_target_hover,
                hovertemplate="%{customdata}<extra></extra>",
            )
        )
        drift_actual_str = [f"{v:.2f}%" for v in drift_df["Current_Weight_Pct"]]
        drift_delta_str = [f"{v:+.2f} pp" for v in drift_df["Drift_Pct"]]
        drift_hover_text = [
            f"<b>{s}</b><br>Actual: {a} | Drift: {d}"
            for s, a, d in zip(drift_df["Stock"], drift_actual_str, drift_delta_str)
        ]
        fig_drift.add_trace(
            go.Scatter(
                x=np.round(drift_df["Current_Weight_Pct"].to_numpy(dtype=float), 2),
                y=drift_df["Stock_Label"],
                mode="markers",
                name="Actual Weight %",
                marker=dict(color="#38bdf8", size=11, line=dict(color="#0f172a", width=1.5)),
                text=drift_hover_text,
                hovertemplate="%{text}<extra></extra>",
            )
        )
        fig_drift.update_layout(
            title="Weight Drift vs. Equal Target (Actual vs Target %)",
            xaxis_title="Weight (%)",
            yaxis_title="",
        )
        drift_h = max(260, min(580, len(drift_df) * 34 + 125))
        render_chart(fig_drift, key="drift_chart", height=drift_h, horizontal_legend=True, left_margin=56)

        # 2. Stock P&L Contribution (Horizontal Bars)
        sc_df = stock_contrib.copy().sort_values("Profit_Loss", ascending=True)
        sc_labels = sc_df["Stock"].str.replace(".NS", "", regex=False).tolist()
        sc_colors = ["#22c55e" if v >= 0 else "#ef4444" for v in sc_df["Profit_Loss"]]
        fig_sc = go.Figure(
            go.Bar(
                x=sc_df["Profit_Loss"],
                y=sc_labels,
                orientation="h",
                marker=dict(color=sc_colors, line=dict(color="#0f172a", width=1)),
                text=[f"₹{v:+,.2f}" for v in sc_df["Profit_Loss"]],
                textposition="outside",
                textfont=dict(size=11, color="#e2e8f0"),
                cliponaxis=False,
                customdata=[
                    f"<b>{s}</b><br>P&L: ₹{pnl:+,.2f} ({ret:+.2f}%)<br>Share of Total P&L: {sh:+.2f}%"
                    for s, pnl, ret, sh in zip(
                        sc_df["Stock"],
                        sc_df["Profit_Loss"],
                        sc_df["Return_Percentage"],
                        sc_df["PNL_Share_Pct"],
                    )
                ],
                hovertemplate="%{customdata}<extra></extra>",
                showlegend=False,
            )
        )
        fig_sc.add_vline(x=0, line_width=1.2, line_color="#64748b", opacity=0.8)
        fig_sc.update_layout(
            title="Stock P&L Contribution (₹)",
            xaxis_title="Profit / Loss (₹)",
            yaxis_title="",
        )
        sc_h = max(260, min(540, len(sc_df) * 40 + 110))
        render_chart(fig_sc, key="stock_contrib_chart", height=sc_h, horizontal_legend=False, left_margin=78)

        # 3. Sector Cumulative Performance (Line Graph, Base ₹100)
        sec_cum = metrics.get("sector_cumulative_performance", pd.DataFrame())
        if not sec_cum.empty:
            fig_secc = px.line(
                sec_cum.round(2),
                title="Sector Cumulative Performance (Base ₹100)",
                labels={"value": "Indexed Value (₹)", "Date": "Date", "variable": "Sector"},
            )
            fig_secc.update_traces(
                hovertemplate="<b>%{fullData.name}</b><br>Date: %{x|%d %b %Y}<br>Index: ₹%{y:,.2f}<extra></extra>"
            )
            fig_secc.update_layout(hovermode="x unified")
            fig_secc.update_xaxes(tickangle=0)
            render_chart(fig_secc, key="sector_contrib_chart", height=320, horizontal_legend=True, bottom_margin=84, left_margin=56)

        drift_table = portfolio[
            ["Stock", "Sector", "Current_Weight_Pct", "Target_Weight_Pct", "Drift_Pct", "Profit_Loss"]
        ].rename(
            columns={
                "Current_Weight_Pct": "Actual Wt %",
                "Target_Weight_Pct": "Equal Wt %",
                "Drift_Pct": "Drift (pp)",
                "Profit_Loss": "P&L (₹)",
            }
        )
        render_table(drift_table.round(2), key="drift_table", height=210)

    # -------------------------------------------------------------------------
    # TAB 5: Holdings Table (+ CSV Export & Methodology Note)
    # -------------------------------------------------------------------------
    with tab5:
        display_holdings = portfolio[
            [
                "Stock",
                "Sector",
                "Quantity",
                "Purchase_Price",
                "Current_Price",
                "Investment",
                "Current_Value",
                "Profit_Loss",
                "Return_Percentage",
                "Current_Weight_Pct",
            ]
        ].round(2)
        render_table(display_holdings, key="holdings_table", height=360)

        csv_bytes = display_holdings.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Holdings Snapshot (CSV)",
            data=csv_bytes,
            file_name="portfolio_holdings_snapshot.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.markdown(
            """
            <div class="panel-card" style="margin-top:10px;">
                <div class="panel-title">Methodology & Data Caveats</div>
                <div class="panel-sub">
                    Prices use adjusted daily closes from Yahoo Finance (<code>^NSEI</code> for Nifty 50).
                    Duplicate tickers use weighted-average cost basis. Risk scores are project-defined composite
                    indicators, fundamentals are best-effort with N/A fallbacks, and outputs are informational only.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_chat(metrics: dict, valid_stock_set: set[str], api_key: str, model_name: str):
    st.markdown("#### AlphaPulse Co-Pilot")
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("last_stock", None)
    st.session_state.setdefault("pending_prompt", None)

    st.caption("Quick questions:")
    q_cols = st.columns(2)
    for idx, sample_q in enumerate(SAMPLE_QUESTIONS):
        if q_cols[idx % 2].button(sample_q, key=f"sample_q_{idx}", use_container_width=True):
            st.session_state.pending_prompt = sample_q

    if st.session_state.pending_prompt:
        q_to_run = st.session_state.pending_prompt
        st.session_state.pending_prompt = None
        st.session_state.messages.append({"role": "user", "content": q_to_run})
        reply = answer_portfolio_question(q_to_run, metrics, valid_stock_set, api_key, model_name)
        st.session_state.messages.append({"role": "assistant", "content": reply})
        st.session_state.messages = st.session_state.messages[-20:]
        st.rerun()

    if not st.session_state.messages:
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": (
                    "Hi! Ask me about your P&L, Beta/Sharpe/Max Drawdown, HHI & drift, "
                    "sectors, Nifty 50 comparison, or any specific stock."
                ),
            }
        )

    chat_box = st.container(height=620)
    with chat_box:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    prompt_input = st.chat_input("Ask about your portfolio, risk, sectors, or a stock...")
    if prompt_input:
        st.session_state.messages.append({"role": "user", "content": prompt_input})
        reply = answer_portfolio_question(prompt_input, metrics, valid_stock_set, api_key, model_name)
        st.session_state.messages.append({"role": "assistant", "content": reply})
        st.session_state.messages = st.session_state.messages[-20:]
        st.rerun()


# =============================================================================
# 7. MAIN ENTRYPOINT
# =============================================================================

def main():
    logo_uri = LOGO_DATA_URI
    st.markdown(DARK_THEME_CSS, unsafe_allow_html=True)
    st.session_state.setdefault("holdings_df", load_persisted_portfolio())

    period, rf_annual_pct, api_key, model_name = render_sidebar()
    clean_df = sanitize_holdings(st.session_state.holdings_df)

    st.markdown(
        f"""
        <div class="brand-header">
            <div class="brand-left">
                <img src="{logo_uri}" alt="AlphaPulse Logo" class="brand-logo">
                <div>
                    <div class="brand-kicker">Quantitative Equity &amp; AI Intelligence</div>
                    <div class="brand-title">AlphaPulse Portfolio Studio</div>
                    <div class="brand-sub">NSE holdings attribution, Nifty 50 factor risk &amp; conversational co-pilot</div>
                </div>
            </div>
            <div class="brand-badges">
                <span class="brand-pill brand-pill-accent">NSE • ^NSEI</span>
                <span class="brand-pill">Lookback: {period.upper()}</span>
                <span class="brand-pill">Rf: {rf_annual_pct:.2f}%</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if clean_df.empty:
        st.warning("Your holdings list is empty. Add a stock with a valid quantity and price from the sidebar.")
        st.stop()

    stocks = list(dict.fromkeys(clean_df["Stock"].tolist()))
    all_tickers = tuple(stocks + ["^NSEI"])
    market_data = fetch_market_data(all_tickers, period=period)

    available_stocks = [s for s in stocks if s in market_data.columns]
    missing_stocks = [s for s in stocks if s not in available_stocks]
    if missing_stocks:
        st.warning(
            f"Could not fetch market data for: {', '.join(missing_stocks)}. "
            "Check ticker symbols (e.g., use `.NS` for NSE)."
        )

    if not available_stocks or "^NSEI" not in market_data.columns:
        st.error("Could not load valid stock or Nifty 50 (`^NSEI`) data from Yahoo Finance. Try another ticker or period.")
        st.stop()

    metrics = compute_portfolio_metrics(clean_df, market_data, available_stocks, rf_annual_pct=rf_annual_pct)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Investment", f"₹{metrics['total_investment']:,.2f}")
    k2.metric(
        "Current Value",
        f"₹{metrics['current_value']:,.2f}",
        f"{metrics['total_profit_loss']:+,.2f} ₹",
        delta_color="normal",
    )
    k3.metric("Overall Return", f"{metrics['overall_return']:.2f}%")
    k4.metric("Risk Score", f"{metrics['overall_risk_score']:.1f}/100", metrics["overall_risk_level"])

    dash_col, chat_col = st.columns([1.52, 1.0], gap="large")
    with dash_col:
        render_dashboard(metrics, period=period)
    with chat_col:
        render_chat(metrics, set(available_stocks), api_key, model_name)


if __name__ == "__main__":
    main()
