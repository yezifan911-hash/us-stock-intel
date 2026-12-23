"""Local US Stock Intelligence Terminal (Streamlit + Plotly)."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.ai.gemini_analyzer import GeminiAnalyzer
from src.config import (
    BRIEFINGS_VAULT_DIR,
    TICKERS_VAULT_DIR,
    load_config,
    remove_watchlist_ticker,
    resolve_us_ticker,
    save_watchlist_ticker,
)
from src.db import IntelDatabase
from src.engines.quant_engine import compute_indicators
from src.pipeline import run_pipeline

ET = ZoneInfo("America/New_York")

st.set_page_config(
    page_title="US Stock Intel Terminal | 美股本地情报终端",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom dark terminal styling
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    .terminal-header {
        background: linear-gradient(90deg, #0F172A 0%, #1E293B 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1rem 1.4rem;
        margin-bottom: 1.2rem;
    }
    .badge-p0 { background:#7F1D1D; color:#FECACA; padding:2px 8px; border-radius:6px; font-weight:700; font-size:0.78rem; }
    .badge-p1 { background:#78350F; color:#FDE68A; padding:2px 8px; border-radius:6px; font-weight:700; font-size:0.78rem; }
    .badge-p2 { background:#1E293B; color:#CBD5E1; padding:2px 8px; border-radius:6px; font-size:0.78rem; }
    .badge-bull { background:#064E3B; color:#6EE7B7; padding:2px 8px; border-radius:6px; font-weight:600; font-size:0.78rem; }
    .badge-bear { background:#7F1D1D; color:#FCA5A5; padding:2px 8px; border-radius:6px; font-weight:600; font-size:0.78rem; }
    .badge-neu { background:#334155; color:#E2E8F0; padding:2px 8px; border-radius:6px; font-size:0.78rem; }
    .event-card {
        background: #111827;
        border: 1px solid #1F2937;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.65rem;
    }
    .event-card:hover { border-color: #38BDF8; }
    .mobile-stock-card {
        background: linear-gradient(180deg, #111827 0%, #0F172A 100%);
        border: 1px solid #1E293B;
        border-radius: 12px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.75rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _require_password_if_configured(app_password: str) -> bool:
    """Protect cloud deployment with APP_PASSWORD when configured in Secrets/env."""
    if not app_password:
        return True
    if st.session_state.get("authenticated"):
        return True

    st.markdown(
        """
        <div class="terminal-header" style="max-width:460px;margin:3rem auto 1rem auto;text-align:center;">
            <h2 style="margin:0;color:#F8FAFC;">🔐 美股情报终端安全验证</h2>
            <p style="margin:0.4rem 0 0 0;color:#94A3B8;font-size:0.9rem;">请输入你的专属访问密码进入线上看板</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _, mid, _ = st.columns([1, 1.3, 1])
    with mid:
        with st.form("login_form"):
            pwd = st.text_input("访问密码", type="password", placeholder="输入 APP_PASSWORD")
            ok = st.form_submit_button("🔓 解锁终端", use_container_width=True, type="primary")
            if ok:
                if pwd == app_password:
                    st.session_state["authenticated"] = True
                    st.rerun()
                else:
                    st.error("密码不正确，请重试。")
    return False


def _market_session_status(now_et: datetime) -> str:
    if now_et.weekday() >= 5:
        return "休市 (周末)"
    hm = now_et.hour * 100 + now_et.minute
    if 400 <= hm < 930:
        return "🟡 美股盘前 (Pre-Market)"
    if 930 <= hm < 1600:
        return "🟢 美股盘中交易 (Regular)"
    if 1600 <= hm < 2000:
        return "🟣 美股盘后 (After-Hours)"
    return "⚪ 休市 (夜间)"


def _build_quant_chart(ticker: str, ohlcv: pd.DataFrame, snap: dict, params: dict) -> go.Figure:
    ind = compute_indicators(ohlcv, params).tail(140)
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.62, 0.18, 0.20],
        subplot_titles=(f"{ticker} 日线结构 + 均线 + VWAP + ATR风控线", "成交量", "RSI (14)"),
    )

    # Candlestick
    fig.add_trace(
        go.Candlestick(
            x=ind["date"],
            open=ind["open"],
            high=ind["high"],
            low=ind["low"],
            close=ind["close"],
            name="K线",
            increasing_line_color="#10B981",
            decreasing_line_color="#EF4444",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(go.Scatter(x=ind["date"], y=ind["ema_fast"], name="EMA20", line=dict(color="#38BDF8", width=1.4)), row=1, col=1)
    fig.add_trace(go.Scatter(x=ind["date"], y=ind["ema_mid"], name="EMA50", line=dict(color="#F59E0B", width=1.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=ind["date"], y=ind["ema_slow"], name="EMA200", line=dict(color="#A855F7", width=1.6)), row=1, col=1)
    fig.add_trace(
        go.Scatter(x=ind["date"], y=ind["vwap_20"], name="20D VWAP", line=dict(color="#E2E8F0", width=1.2, dash="dot")),
        row=1,
        col=1,
    )

    if snap.get("stop_loss"):
        fig.add_hline(
            y=snap["stop_loss"],
            line_dash="dash",
            line_color="#EF4444",
            annotation_text=f"ATR 止损 ${snap['stop_loss']}",
            annotation_position="bottom right",
            row=1,
            col=1,
        )
    if snap.get("take_profit"):
        fig.add_hline(
            y=snap["take_profit"],
            line_dash="dash",
            line_color="#10B981",
            annotation_text=f"目标止盈 ${snap['take_profit']}",
            annotation_position="top right",
            row=1,
            col=1,
        )

    # Volume
    vol_colors = ["#10B981" if c >= o else "#EF4444" for c, o in zip(ind["close"], ind["open"])]
    fig.add_trace(go.Bar(x=ind["date"], y=ind["volume"], name="成交量", marker_color=vol_colors, opacity=0.75), row=2, col=1)

    # RSI
    fig.add_trace(go.Scatter(x=ind["date"], y=ind["rsi"], name="RSI(14)", line=dict(color="#38BDF8", width=1.6)), row=3, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color="#EF4444", row=3, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="#10B981", row=3, col=1)

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0B1120",
        plot_bgcolor="#0F172A",
        height=680,
        margin=dict(l=10, r=10, t=35, b=10),
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_yaxes(title_text="USD", row=1, col=1)
    fig.update_yaxes(title_text="Vol", row=2, col=1)
    fig.update_yaxes(range=[0, 100], row=3, col=1)
    return fig


def _build_radar_scatter(snapshots: list[dict]) -> go.Figure:
    df = pd.DataFrame(snapshots)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["fundamental_score"],
            y=df["quant_score"],
            mode="markers+text",
            text=df["ticker"],
            textposition="top center",
            textfont=dict(size=13, color="#F8FAFC"),
            marker=dict(
                size=df["fusion_score"].fillna(50) * 0.48,
                color=df["event_score"],
                colorscale="RdYlGn",
                cmin=25,
                cmax=75,
                showscale=True,
                colorbar=dict(title="事件分"),
                line=dict(width=1.5, color="#F8FAFC"),
            ),
            customdata=df[["fusion_score", "fusion_action", "event_bias", "quant_action"]].values,
            hovertemplate=(
                "<b>%{text}</b><br>"
                "基本面分: %{x}<br>"
                "量化择时分: %{y}<br>"
                "三合一综合分: %{customdata[0]} (%{customdata[1]})<br>"
                "事件情绪: %{customdata[2]}<br>"
                "量化状态: %{customdata[3]}<extra></extra>"
            ),
        )
    )
    fig.add_vline(x=65, line_dash="dot", line_color="#475569")
    fig.add_hline(y=65, line_dash="dot", line_color="#475569")
    fig.add_annotation(x=84, y=105, text="黄金共振区 (好公司+好买点)", showarrow=False, font=dict(color="#34D399", size=12))
    fig.add_annotation(x=84, y=14, text="优质标的等回踩/右侧信号", showarrow=False, font=dict(color="#FBBF24", size=11))

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0B1120",
        plot_bgcolor="#0F172A",
        height=400,
        margin=dict(l=15, r=15, t=25, b=15),
        xaxis=dict(title="长期基本面评分 (0-100)", range=[5, 108]),
        yaxis=dict(title="量化买卖择时评分 (0-100)", range=[5, 110]),
    )
    return fig


def main() -> None:
    cfg = load_config()
    if not _require_password_if_configured(cfg.app_password):
        return

    db = IntelDatabase()
    analyzer = GeminiAnalyzer(cfg)
    now_et = datetime.now(ET)

    # ---------- Sidebar ----------
    with st.sidebar:
        st.title("📡 美股本地情报终端")
        st.caption(f"美东时间: `{now_et.strftime('%Y-%m-%d %H:%M ET')}`")
        st.markdown(f"**市场状态**: {_market_session_status(now_et)}")
        st.caption("🤖 云端自动刷新: 工作日 08:30 / 12:30 / 16:45 ET (GitHub Actions)")

        if analyzer.has_api_key:
            st.success(f"Gemini API 已连接 (`{cfg.gemini_fast_model}`)")
        else:
            st.info("AI 模式: 本地规则引擎 + Gemini 会员网页 Prompt 导出（可在 `.env` 填入免费 `GEMINI_API_KEY` 解锁全自动推理）")

        st.divider()
        st.subheader("🔄 一键数据采集")
        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            if st.button("⚡ 全量刷新", use_container_width=True, type="primary"):
                with st.spinner("正在拉取行情、SEC公告、多源快讯并计算三引擎信号..."):
                    res = run_pipeline(mode="full")
                st.success(f"刷新完成！新增快讯 {res.get('news', {}).get('inserted_new', 0)} 条，SEC公告 {res.get('sec', {}).get('filings_inserted', 0)} 条")
                st.rerun()
        with col_btn2:
            if st.button("📡 仅刷快讯", use_container_width=True):
                with st.spinner("正在扫描最新美股事件与 SEC 8-K..."):
                    res = run_pipeline(mode="events")
                st.success(f"快讯刷新完成！新增 {res.get('news', {}).get('inserted_new', 0)} 条")
                st.rerun()

        st.divider()
        st.subheader("🎯 自选股池管理")
        with st.form("add_ticker_form", clear_on_submit=True):
            new_tk = st.text_input("新增美股代码或公司名", placeholder="例如: ORCL / Oracle / AMD / Google")
            new_name = st.text_input("公司名 (可选，留空自动识别)", placeholder="例如: Oracle")
            new_sector = st.text_input("所属赛道 (可选)", placeholder="例如: Cloud / Semiconductors")
            new_aliases = st.text_input("追踪关键词 (逗号分隔)", placeholder="Larry Ellison, OCI, Cloud")
            new_thesis = st.text_area("核心投资逻辑 (可选)", height=68)
            auto_refresh = st.checkbox("加入后立即自动拉取数据", value=True)
            submitted = st.form_submit_button("➕ 加入监控池", use_container_width=True)
            if submitted and new_tk.strip():
                with st.spinner(f"正在解析美股标的「{new_tk.strip()}」..."):
                    resolved = resolve_us_ticker(new_tk.strip())
                if not resolved:
                    st.error(f"未找到美股标的「{new_tk.strip()}」，请检查拼写或输入标准美股代码（如 ORCL, GOOGL, AMZN）。")
                else:
                    real_ticker, detected_name = resolved
                    final_name = new_name.strip() or detected_name
                    aliases_list = [x.strip() for x in new_aliases.split(",") if x.strip()]
                    for auto_a in (real_ticker, final_name, final_name.split(",")[0].strip(), new_tk.strip()):
                        if auto_a and auto_a not in aliases_list:
                            aliases_list.append(auto_a)
                    save_watchlist_ticker(
                        ticker=real_ticker,
                        name=final_name,
                        sector=new_sector.strip() or "US Equity",
                        aliases=aliases_list,
                        thesis=new_thesis,
                    )
                    if auto_refresh:
                        with st.spinner(f"已添加 {real_ticker} ({final_name})，正在自动拉取行情、SEC公告与情报..."):
                            run_pipeline(mode="full")
                        st.success(f"已添加并拉取完成：**{real_ticker}** ({final_name})！")
                    elif real_ticker != new_tk.strip().upper():
                        st.success(f"已自动将「{new_tk.strip()}」识别为标准美股代码 **{real_ticker}** ({final_name}) 并加入监控池！点击上方「⚡ 全量刷新」立即拉取数据。")
                    else:
                        st.success(f"已添加 **{real_ticker}** ({final_name})，点击上方「⚡ 全量刷新」拉取数据！")
                    st.rerun()

        with st.expander("移除监控标的"):
            del_tk = st.selectbox("选择要移除的代码", [""] + cfg.tickers)
            if st.button("🗑️ 确认移除", use_container_width=True) and del_tk:
                remove_watchlist_ticker(del_tk)
                db.delete_ticker_data(del_tk)
                st.warning(f"已从监控池和本地快照移除 {del_tk}")
                st.rerun()

        st.divider()
        st.caption(f"数据目录: `{PROJECT_ROOT / 'data'}`")
        st.caption(f"知识库: `{PROJECT_ROOT / 'vault'}`")

    # ---------- Header ----------
    snapshots = db.get_signal_snapshots()
    all_events = db.get_events(limit=150)
    all_sec = db.get_sec_filings(limit=60)

    p0_events = [e for e in all_events if e.get("priority") == "P0"]
    strong_ops = [s for s in snapshots if (s.get("fusion_score") or 0) >= 65]
    last_updated = snapshots[0]["updated_at"][:19].replace("T", " ") + " UTC" if snapshots else "尚未运行采集"

    st.markdown(
        f"""
        <div class="terminal-header">
            <h2 style="margin:0;color:#F8FAFC;">📡 美股本地情报与量化辅助决策终端</h2>
            <p style="margin:0.3rem 0 0 0;color:#94A3B8;font-size:0.92rem;">
                长期基本面定标的 · 短期事件驱动抓催化 · 量化指标定买卖点与ATR止损 ｜ 最后更新: <code>{last_updated}</code>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("监控美股标的", f"{len(cfg.tickers)} 只", f"基准 {cfg.benchmark}")
    k2.metric("三引擎共振偏多标的", f"{len(strong_ops)} 只", "综合分 >= 65")
    k3.metric("P0 级重磅情报/SEC", f"{len(p0_events)} 条", f"共沉淀 {len(all_events)} 条事件")
    k4.metric("SEC 官方申报档案", f"{len(all_sec)} 份", "10-K/10-Q/8-K/Form 4")

    if not snapshots:
        st.info("📡 当前云端/本地数据库尚未初始化数据（云端免费容器休眠重启后会重置临时缓存）。点击下方按钮约 20 秒即可完成全量拉取：")
        if st.button("🚀 一键初始化并拉取全部自选股数据", type="primary", use_container_width=True):
            with st.spinner("正在拉取美股复权行情、SEC EDGAR 官方公告、多源快讯并运行 Gemini 分析..."):
                run_pipeline(mode="full")
            st.success("初始化完成！")
            st.rerun()
        return

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "🎯 三引擎雷达总览",
            "📈 个股量化买卖点与深研",
            "⚡ 实时事件流 & SEC 公告",
            "🧠 Gemini 会员深研工作台",
            "📚 本地 Vault 档案与日志",
        ]
    )

    # ---------- Tab 1: Radar Overview ----------
    with tab1:
        hdr_l, hdr_r = st.columns([2.2, 1])
        with hdr_l:
            st.subheader("自选股三合一信号排行（基本面 35% + 事件 25% + 量化 40%）")
        with hdr_r:
            view_mode = st.radio(
                "显示视图",
                ["🖥️ 桌面完整表", "📱 iPhone 手机卡片"],
                horizontal=True,
                label_visibility="collapsed",
            )

        if view_mode == "📱 iPhone 手机卡片":
            for s in snapshots:
                c1d = s.get("change_1d_pct")
                c1d_color = "#10B981" if (c1d or 0) >= 0 else "#EF4444"
                c1d_txt = f"{c1d:+.2f}%" if isinstance(c1d, (int, float)) else "N/A"
                fscore = s.get("fusion_score") or 0
                badge_cls = "badge-bull" if fscore >= 65 else ("badge-bear" if fscore <= 42 else "badge-neu")
                st.markdown(
                    f"""
                    <div class="mobile-stock-card">
                        <div style="display:flex;justify-content:space-between;align-items:center;">
                            <div>
                                <span style="font-size:1.15rem;font-weight:800;color:#F8FAFC;">{s['ticker']}</span>
                                <span class="{badge_cls}" style="margin-left:8px;">综合 {s['fusion_score']} · {s['fusion_action']}</span>
                            </div>
                            <div style="text-align:right;">
                                <span style="font-size:1.1rem;font-weight:700;color:#F8FAFC;">${s['close_price']}</span>
                                <span style="color:{c1d_color};font-weight:700;margin-left:6px;">{c1d_txt}</span>
                            </div>
                        </div>
                        <div style="margin-top:0.55rem;color:#CBD5E1;font-size:0.86rem;line-height:1.55;">
                            🏛️ 基本面: <b>{s['fundamental_grade']} ({s['fundamental_score']})</b> &nbsp;|&nbsp;
                            ⚡ 事件: <b>{s['event_bias']} ({s['event_score']})</b> &nbsp;|&nbsp;
                            📐 量化: <b>{s['quant_action']} ({s['quant_score']})</b><br/>
                            🎯 参考买点: <code>{s['entry_zone']}</code><br/>
                            🛡️ ATR 止损: <b style="color:#FCA5A5;">${s['stop_loss']}</b> &nbsp;|&nbsp;
                            💰 目标止盈: <b style="color:#6EE7B7;">${s['take_profit']}</b> &nbsp;|&nbsp;
                            RSI: <b>{s['rsi_14']}</b>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            df_show = pd.DataFrame(
                [
                    {
                        "代码": s["ticker"],
                        "现价 ($)": s["close_price"],
                        "1D 涨跌%": s["change_1d_pct"],
                        "5D 涨跌%": s["change_5d_pct"],
                        "综合分": s["fusion_score"],
                        "综合建议": s["fusion_action"],
                        "基本面": f"{s['fundamental_grade']} ({s['fundamental_score']})",
                        "短期事件": f"{s['event_bias']} ({s['event_score']})",
                        "量化信号": f"{s['quant_action']} ({s['quant_score']})",
                        "趋势": s["trend_state"],
                        "RSI(14)": s["rsi_14"],
                        "20D vs SPY%": s["rs_vs_spy_20d"],
                        "参考买点区间": s["entry_zone"],
                        "ATR 止损 ($)": s["stop_loss"],
                        "目标止盈 ($)": s["take_profit"],
                    }
                    for s in snapshots
                ]
            )
            st.dataframe(df_show, use_container_width=True, hide_index=True)

        col_chart, col_macro = st.columns([1.45, 1])
        with col_chart:
            st.subheader("黄金共振象限图（横轴=基本面，纵轴=量化择时，颜色=事件热度）")
            st.plotly_chart(_build_radar_scatter(snapshots), use_container_width=True)
        with col_macro:
            st.subheader("🌐 最新 P0 级突发与宏观焦点")
            focus_items = [e for e in all_events if e.get("priority") == "P0" or e.get("ticker") == "MACRO"][:7]
            for ev in focus_items:
                pr_cls = "badge-p0" if ev["priority"] == "P0" else ("badge-p1" if ev["priority"] == "P1" else "badge-p2")
                st.markdown(
                    f"""
                    <div class="event-card">
                        <span class="{pr_cls}">{ev['priority']}</span>
                        <strong style="color:#38BDF8;margin-left:6px;">{ev['ticker']}</strong>
                        <span style="color:#64748B;font-size:0.8rem;margin-left:6px;">{str(ev['published_at'])[:16].replace('T',' ')} · {ev['source']}</span><br/>
                        <a href="{ev['url']}" target="_blank" style="color:#F1F5F9;text-decoration:none;font-weight:600;">{ev['title']}</a>
                        <div style="color:#94A3B8;font-size:0.83rem;margin-top:4px;">{ev.get('ai_analysis') or ''}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # ---------- Tab 2: Ticker Deep Dive ----------
    with tab2:
        snap_map = {s["ticker"]: s for s in snapshots}
        selected = st.selectbox("选择个股进行深度诊断与量化买卖点分析", list(snap_map.keys()))
        snap = snap_map[selected]
        item = cfg.get_item(selected)
        fund_data = db.get_fundamental(selected) or {}
        ohlcv = db.get_ohlcv(selected, limit_days=400)
        details = snap.get("details", {})
        fund_eval = details.get("fundamental", {})
        quant_eval = details.get("quant", {})
        qm = quant_eval.get("metrics", {})

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("最新收盘价", f"${snap['close_price']}", f"{snap['change_1d_pct']:+.2f}% (1D)")
        c2.metric("综合共振评分", f"{snap['fusion_score']} / 100", snap["fusion_action"])
        pe_fwd_val = fund_data.get("pe_forward")
        pe_fwd_str = f"Fwd PE: {pe_fwd_val:.1f}x" if isinstance(pe_fwd_val, (int, float)) else "Fwd PE: N/A"
        c3.metric("长期基本面", f"{snap['fundamental_grade']} ({snap['fundamental_score']})", pe_fwd_str)
        c4.metric("量化买卖点", snap["quant_action"], f"评分 {snap['quant_score']} | {snap['trend_state']}")
        c5.metric("风控止损 / 止盈", f"${snap['stop_loss']} / ${snap['take_profit']}", f"盈亏比 {qm.get('rr_ratio', 'N/A')}:1")

        if not ohlcv.empty:
            st.plotly_chart(_build_quant_chart(selected, ohlcv, snap, cfg.quant_params), use_container_width=True)

        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown("#### 🧠 综合诊断与执行简评")
            st.info(snap.get("ai_brief") or "暂无简评")

            st.markdown("#### 📐 量化触发特征与风控参数")
            st.write(f"- **建议入场区间**：`{snap['entry_zone']}`")
            st.write(f"- **动态止损位**：`${snap['stop_loss']}` (风险幅度 `-{qm.get('risk_pct')}%`) | **目标止盈位**：`${snap['take_profit']}` (`+{qm.get('reward_pct')}%`)")
            st.write(f"- **20日相对大盘超额收益**：`{snap['rs_vs_spy_20d']}%` | **量比**：`{qm.get('vol_ratio')}x` | **ATR(14)**：`${qm.get('atr14')}`")
            for sig in quant_eval.get("signals", []):
                st.markdown(f"  - ✅ {sig}")

        with col_r:
            st.markdown("#### 🏛️ 长期基本面与期权情绪体检")
            if item and item.thesis:
                st.caption(f"跟踪逻辑：{item.thesis}")
            f_col1, f_col2, f_col3 = st.columns(3)
            rg = fund_data.get("revenue_growth")
            gm = fund_data.get("gross_margin")
            iv = fund_data.get("atm_iv")
            f_col1.metric("营收增速", f"{rg * 100:.1f}%" if isinstance(rg, (int, float)) else "N/A")
            f_col2.metric("毛利率", f"{gm * 100:.1f}%" if isinstance(gm, (int, float)) else "N/A")
            f_col3.metric("下次财报日", str(fund_data.get("next_earnings_date") or "N/A"))

            o_col1, o_col2, o_col3 = st.columns(3)
            o_col1.metric("华尔街一致目标价", f"${fund_data['target_mean_price']:.2f}" if fund_data.get("target_mean_price") else "N/A")
            o_col2.metric("期权 Put/Call 量比", f"{fund_data['put_call_vol_ratio']}" if fund_data.get("put_call_vol_ratio") else "N/A")
            o_col3.metric("近月 ATM IV", f"{iv * 100:.1f}%" if isinstance(iv, (int, float)) else "N/A")

            st.markdown("**基本面亮点**")
            for h in fund_eval.get("highlights", []):
                st.markdown(f"- 🟢 {h}")
            if fund_eval.get("risks"):
                st.markdown("**需警惕的基本面风险**")
                for r in fund_eval.get("risks", []):
                    st.markdown(f"- 🔴 {r}")

    # ---------- Tab 3: Events & SEC ----------
    with tab3:
        sub_ev, sub_sec = st.columns([1.35, 1])
        with sub_ev:
            st.subheader("⚡ 多源事件驱动情报流")
            f1, f2, f3 = st.columns(3)
            tk_filter = f1.selectbox("筛选标的", ["ALL", "MACRO"] + cfg.tickers)
            pr_filter = f2.selectbox("优先级", ["ALL", "P0", "P1", "P2"])
            sent_filter = f3.selectbox("情绪方向", ["ALL", "bullish", "bearish", "neutral"])

            filtered = db.get_events(ticker=tk_filter, priority=pr_filter, limit=80)
            if sent_filter != "ALL":
                filtered = [e for e in filtered if e.get("sentiment") == sent_filter]

            st.caption(f"共匹配 {len(filtered)} 条情报")
            for ev in filtered[:40]:
                pr_cls = "badge-p0" if ev["priority"] == "P0" else ("badge-p1" if ev["priority"] == "P1" else "badge-p2")
                s_val = ev.get("sentiment", "neutral")
                s_cls = "badge-bull" if s_val == "bullish" else ("badge-bear" if s_val == "bearish" else "badge-neu")
                st.markdown(
                    f"""
                    <div class="event-card">
                        <span class="{pr_cls}">{ev['priority']}</span>
                        <span class="{s_cls}" style="margin-left:4px;">{s_val}</span>
                        <strong style="color:#38BDF8;margin-left:8px;">{ev['ticker']}</strong>
                        <span style="color:#64748B;font-size:0.8rem;margin-left:6px;">{str(ev['published_at'])[:16].replace('T',' ')} · {ev['source']}</span><br/>
                        <a href="{ev['url']}" target="_blank" style="color:#F8FAFC;text-decoration:none;font-weight:600;font-size:0.96rem;">{ev['title']}</a>
                        <div style="color:#94A3B8;font-size:0.84rem;margin-top:4px;">{ev.get('ai_analysis') or ev.get('summary', '')[:160]}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with sub_sec:
            st.subheader("🏛️ SEC EDGAR 官方一手公告")
            sec_tk = st.selectbox("按代码查看 SEC 申报", ["ALL"] + cfg.tickers, key="sec_filter")
            sec_rows = db.get_sec_filings(ticker=sec_tk, limit=40)
            if sec_rows:
                sec_df = pd.DataFrame(
                    [
                        {
                            "代码": r["ticker"],
                            "表格": r["form_type"],
                            "申报日期": r["filing_date"],
                            "级别": r["priority"],
                            "说明": r["description"],
                            "SEC 原文": r["url"],
                        }
                        for r in sec_rows
                    ]
                )
                st.dataframe(
                    sec_df,
                    use_container_width=True,
                    hide_index=True,
                    column_config={"SEC 原文": st.column_config.LinkColumn("SEC 原文", display_text="打开原文")},
                )
            else:
                st.info("暂无 SEC 申报记录。")

    # ---------- Tab 4: Gemini Member Deep Research Workbench ----------
    with tab4:
        st.subheader("🧠 Gemini 会员深研工作台（无缝衔接你的 Gemini 会员套餐）")
        st.markdown(
            """
            这里自动把本地采集到的 **一手基本面数据 + 期权情绪 + 量化指标/止损位 + 近期热点新闻 + SEC 官方公告链接** 打包成标准化投研数据包：
            - **使用 Gemini 网页会员版（零额外 API 费用）**：点击下方代码块右上角「复制」按钮，直接粘贴到 [gemini.google.com](https://gemini.google.com/) 即可用你会员里的顶级模型 / Deep Research 生成华尔街级深度报告！
            - **使用 Gemini API 自动调用**：如果你在 `.env` 中填入了免费申请的 `GEMINI_API_KEY`，也可以直接点下方按钮在本地一键生成深度研报。
            """
        )

        gm_ticker = st.selectbox("选择要打包深研的标的", list(snap_map.keys()), key="gemini_tk")
        gm_snap = snap_map[gm_ticker]
        gm_item = cfg.get_item(gm_ticker)
        gm_fund = db.get_fundamental(gm_ticker)
        gm_sec = db.get_sec_filings(ticker=gm_ticker, limit=8)
        gm_details = gm_snap.get("details", {})

        if gm_item:
            prompt_text = GeminiAnalyzer.build_web_gemini_prompt(
                item=gm_item,
                fund_data=gm_fund,
                fund_eval=gm_details.get("fundamental", {}),
                quant_eval=gm_details.get("quant", {}),
                event_eval=gm_details.get("event", {}),
                sec_filings=gm_sec,
                concise=False,
            )

            col_act1, col_act2 = st.columns([1, 2])
            with col_act1:
                if st.button("✨ 通过 Gemini Pro API 现场生成深度研报", disabled=not analyzer.has_api_key, type="primary"):
                    with st.spinner(f"正在调用 {cfg.gemini_pro_model} 生成 {gm_ticker} 深度投研报告..."):
                        pro_report = analyzer.generate_ticker_brief(
                            item=gm_item,
                            fund_data=gm_fund,
                            fund_eval=gm_details.get("fundamental", {}),
                            quant_eval=gm_details.get("quant", {}),
                            event_eval=gm_details.get("event", {}),
                            sec_filings=gm_sec,
                            use_pro=True,
                        )
                    st.session_state[f"pro_report_{gm_ticker}"] = pro_report
            with col_act2:
                if not analyzer.has_api_key:
                    st.caption("💡 提示：目前未填 `GEMINI_API_KEY`，可直接复制下方 Prompt 粘进 Gemini 会员网页版；如需全自动 API，可去 aistudio.google.com 免费领 Key 填入 `.env`。")

            if st.session_state.get(f"pro_report_{gm_ticker}"):
                st.markdown("### 📑 Gemini Pro 深度研报结果")
                st.markdown(st.session_state[f"pro_report_{gm_ticker}"])
                st.divider()

            st.markdown(f"### 📋 {gm_ticker} 一键复制 Prompt（点右上角复制图标 → 粘贴至 Gemini 会员版）")
            st.code(prompt_text, language="markdown")

    # ---------- Tab 5: Vault & Logs ----------
    with tab5:
        v1, v2 = st.columns([1.4, 1])
        with v1:
            st.subheader("📚 本地 Markdown 投研档案 (可直接用 Obsidian 打开 vault/ 目录)")
            md_files = sorted(list(BRIEFINGS_VAULT_DIR.glob("*.md")), reverse=True) + sorted(
                list(TICKERS_VAULT_DIR.glob("*.md"))
            )
            if md_files:
                file_labels = [f"{p.parent.name}/{p.name}" for p in md_files]
                chosen_idx = st.selectbox("选择要预览的档案", range(len(md_files)), format_func=lambda i: file_labels[i])
                st.markdown(md_files[chosen_idx].read_text(encoding="utf-8"))
            else:
                st.info("暂无生成档案。")
        with v2:
            st.subheader("🧾 采集与调度运行日志")
            runs = db.get_recent_runs(limit=15)
            if runs:
                st.dataframe(pd.DataFrame(runs), use_container_width=True, hide_index=True)
            else:
                st.info("暂无运行记录。")


if __name__ == "__main__":
    main()
