"""Quantitative timing & entry/exit signal engine (pure Pandas/NumPy, zero C dependencies)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_indicators(df: pd.DataFrame, params: dict[str, Any] | None = None) -> pd.DataFrame:
    """Enrich OHLCV DataFrame with EMAs, RSI, MACD, ATR, Bollinger Bands, and 20D VWAP."""
    p = params or {}
    ema_fast = int(p.get("ema_fast", 20))
    ema_mid = int(p.get("ema_mid", 50))
    ema_slow = int(p.get("ema_slow", 200))
    rsi_period = int(p.get("rsi_period", 14))
    atr_period = int(p.get("atr_period", 14))

    out = df.copy().sort_values("date").reset_index(drop=True)
    close = out["close"].astype(float)
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    vol = out["volume"].astype(float).replace(0, np.nan)

    # EMAs
    out["ema_fast"] = close.ewm(span=ema_fast, adjust=False).mean()
    out["ema_mid"] = close.ewm(span=ema_mid, adjust=False).mean()
    out["ema_slow"] = close.ewm(span=ema_slow, adjust=False).mean()

    # RSI (Wilder smoothing)
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / rsi_period, min_periods=rsi_period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / rsi_period, min_periods=rsi_period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out["rsi"] = (100 - (100 / (1 + rs))).fillna(50.0)

    # MACD (12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["macd"] = ema12 - ema26
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]

    # ATR (14)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr"] = tr.ewm(alpha=1 / atr_period, min_periods=atr_period, adjust=False).mean()

    # Bollinger Bands (20, 2)
    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    out["bb_mid"] = bb_mid
    out["bb_upper"] = bb_mid + 2 * bb_std
    out["bb_lower"] = bb_mid - 2 * bb_std
    out["bb_width"] = ((out["bb_upper"] - out["bb_lower"]) / bb_mid.replace(0, np.nan)) * 100

    # Rolling 20-day VWAP & volume ratio
    typical_price = (high + low + close) / 3.0
    out["vwap_20"] = (typical_price * vol).rolling(20).sum() / vol.rolling(20).sum()
    out["vol_ma20"] = vol.rolling(20).mean()
    out["vol_ratio"] = (vol / out["vol_ma20"]).fillna(1.0)

    # Swing support / resistance
    out["high_20"] = high.rolling(20).max()
    out["low_20"] = low.rolling(20).min()
    out["high_60"] = high.rolling(60).max()
    out["low_60"] = low.rolling(60).min()

    return out


def evaluate_quant_signal(
    df: pd.DataFrame,
    benchmark_df: pd.DataFrame | None = None,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate trend, momentum, entry/exit setups, relative strength, and ATR risk levels.
    Supports both mature equities (>=35 bars) and recent IPOs (5-34 bars).
    """
    p = params or {}
    if df is None or len(df) < 5:
        latest_close = round(float(df.iloc[-1]["close"]), 2) if (df is not None and not df.empty) else None
        return {
            "quant_score": 50.0,
            "quant_action": "新股数据极少(<5天)",
            "trend_state": "刚上市",
            "entry_zone": f"${latest_close}" if latest_close else "N/A",
            "stop_loss": round(latest_close * 0.9, 2) if latest_close else None,
            "take_profit": round(latest_close * 1.15, 2) if latest_close else None,
            "rsi_14": None,
            "rs_vs_spy_20d": None,
            "change_1d_pct": None,
            "change_5d_pct": None,
            "close_price": latest_close,
            "signals": [f"历史K线仅 {0 if df is None else len(df)} 天，待交易满5日后激活次新股量化模型"],
            "metrics": {},
        }

    is_recent_ipo = len(df) < 35
    ind = compute_indicators(df, p)
    last = ind.iloc[-1]
    prev = ind.iloc[-2]

    close = float(last["close"])
    prev_close = float(prev["close"])
    change_1d = ((close - prev_close) / prev_close) * 100 if prev_close else 0.0
    close_5d_ago = float(ind.iloc[-6]["close"]) if len(ind) >= 6 else float(ind.iloc[0]["close"])
    change_5d = ((close - close_5d_ago) / close_5d_ago) * 100 if close_5d_ago else 0.0

    ema5 = float(ind["close"].ewm(span=5, adjust=False).mean().iloc[-1])
    ema10 = float(ind["close"].ewm(span=10, adjust=False).mean().iloc[-1])
    ema20 = float(last["ema_fast"])
    ema50 = float(last["ema_mid"])
    ema200 = float(last["ema_slow"])
    rsi = float(last["rsi"])
    macd = float(last["macd"])
    macd_sig = float(last["macd_signal"])
    macd_hist = float(last["macd_hist"])
    prev_hist = float(prev["macd_hist"])

    # Fallback ATR for recent IPOs with fewer than 14 bars
    if pd.notna(last["atr"]):
        atr = float(last["atr"])
    else:
        tr_simple = (ind["high"] - ind["low"]).tail(min(len(ind), 10)).mean()
        atr = float(tr_simple) if pd.notna(tr_simple) and tr_simple > 0 else close * 0.04

    if pd.notna(last["vwap_20"]):
        vwap20 = float(last["vwap_20"])
    else:
        tp = (ind["high"] + ind["low"] + ind["close"]) / 3.0
        vol_sum = float(ind["volume"].sum())
        vwap20 = float((tp * ind["volume"]).sum() / vol_sum) if vol_sum > 0 else ema20

    if pd.notna(last["vol_ratio"]) and not is_recent_ipo:
        vol_ratio = float(last["vol_ratio"])
    else:
        avg_v = float(ind["volume"].mean())
        vol_ratio = float(last["volume"]) / avg_v if avg_v > 0 else 1.0

    high_20 = float(last["high_20"]) if pd.notna(last["high_20"]) else float(ind["high"].max())
    low_20 = float(last["low_20"]) if pd.notna(last["low_20"]) else float(ind["low"].min())
    bb_width = float(last["bb_width"]) if pd.notna(last["bb_width"]) else 12.0
    bb_width_med = float(ind["bb_width"].tail(120).median()) if ind["bb_width"].notna().any() else bb_width

    # Relative Strength vs SPY (20-day or available IPO window)
    rs_vs_spy_20d = None
    if benchmark_df is not None and len(benchmark_df) >= 6:
        win = min(20, len(ind) - 1, len(benchmark_df) - 1)
        if win >= 5:
            stk_ret = (close / float(ind.iloc[-(win + 1)]["close"]) - 1) * 100
            bm_sorted = benchmark_df.sort_values("date").reset_index(drop=True)
            bm_ret = (float(bm_sorted.iloc[-1]["close"]) / float(bm_sorted.iloc[-(win + 1)]["close"]) - 1) * 100
            rs_vs_spy_20d = round(stk_ret - bm_ret, 2)

    score = 50.0
    signals: list[str] = []

    if is_recent_ipo:
        signals.append(f"次新股自适应模式 (已上市 {len(ind)} 个交易日，采用 EMA5/EMA10/上市以来VWAP 评估)")
        if close > ema5 > ema10:
            trend_state = "次新股强势主升"
            score += 18
            signals.append(f"站稳短期均线多头 (Price > EMA5 ${ema5:.2f} > EMA10 ${ema10:.2f})")
        elif close > ema10:
            trend_state = "次新股偏强整理"
            score += 10
            signals.append(f"维持在 EMA10 (${ema10:.2f}) 上方运行")
        else:
            trend_state = "次新股回落筑底"
            score -= 10
            signals.append(f"回落至 EMA10 (${ema10:.2f}) 下方，警惕新股高波动回撤")
    else:
        # 1. Trend structure (mature stocks)
        if close > ema20 > ema50 > ema200:
            trend_state = "强多头排列"
            score += 18
            signals.append("均线呈现标准多头排列 (Price > EMA20 > EMA50 > EMA200)")
        elif close > ema50 and ema50 > ema200:
            trend_state = "多头回踩"
            score += 11
            signals.append("处于长期上升通道内，短线围绕EMA20整理")
        elif close > ema200 and close < ema50:
            trend_state = "中期震荡整理"
            score += 2
            signals.append("价格仍在年线(EMA200)上方，但短中期均线偏弱")
        elif close < ema20 < ema50 < ema200:
            trend_state = "空头趋势"
            score -= 18
            signals.append("均线呈空头排列，警惕下行惯性")
        else:
            trend_state = "底部修复/转换期"
            score -= 5
            signals.append("均线缠绕，处于方向选择阶段")

    # 2. Momentum & MACD
    if macd > macd_sig and macd_hist > prev_hist:
        score += 8
        signals.append("MACD 多头动能增强")
    elif macd > macd_sig and float(prev["macd"]) <= float(prev["macd_signal"]):
        score += 10
        signals.append("MACD 刚刚形成金叉")
    elif macd < macd_sig and macd_hist < prev_hist:
        score -= 8
        signals.append("MACD 空头动能扩大")

    # 3. RSI timing zone
    rsi_os = float(p.get("rsi_oversold", 35))
    rsi_ob = float(p.get("rsi_overbought", 72))
    if rsi <= rsi_os:
        score += 7 if close > ema200 else 2
        signals.append(f"RSI({rsi:.1f}) 进入超卖区，关注左侧止跌反抽机会")
    elif 45 <= rsi <= 65:
        score += 6
        signals.append(f"RSI({rsi:.1f}) 处于健康多头动能区间")
    elif rsi >= rsi_ob:
        score -= 9
        signals.append(f"RSI({rsi:.1f}) 短线超买，追高盈亏比下降，注意分批止盈")

    # 4. Breakout / Pullback / VCP setups
    dist_to_ema20 = ((close - ema20) / ema20) * 100
    dist_to_high20 = ((close - high_20) / high_20) * 100

    is_breakout = dist_to_high20 >= -1.2 and vol_ratio >= 1.25 and close > ema20
    is_pullback_buy = (close > ema50) and (-2.5 <= dist_to_ema20 <= 2.2) and (rsi < 62)
    is_vcp = bb_width < bb_width_med * 0.78 and close > ema50

    if is_breakout:
        score += 10
        signals.append(f"放量逼近/突破20日新高 (量比 {vol_ratio:.2f}x)，属右侧突破买点")
    elif is_pullback_buy:
        score += 8
        signals.append(f"多头趋势中回踩 EMA20 (${ema20:.2f}) 附近，具备低吸买点结构")

    if is_vcp:
        score += 5
        signals.append(f"布林带宽显著收缩 ({bb_width:.1f}% < 中位 {bb_width_med:.1f}%)，处于变盘前夕")

    if close > vwap20:
        score += 4
    else:
        score -= 4
        signals.append(f"价格位于20日机构成本线 VWAP (${vwap20:.2f}) 下方")

    # 5. Relative strength vs SPY
    if rs_vs_spy_20d is not None:
        if rs_vs_spy_20d >= 4.0:
            score += 7
            signals.append(f"近20日跑赢大盘 SPY +{rs_vs_spy_20d:.1f}%，具备领涨强动量")
        elif rs_vs_spy_20d <= -5.0:
            score -= 7
            signals.append(f"近20日跑输大盘 SPY {rs_vs_spy_20d:.1f}%，相对弱势")

    score = round(max(0.0, min(100.0, score)), 1)

    # Action classification
    if score >= 75 and is_breakout:
        quant_action = "突破买点"
    elif score >= 68 and is_pullback_buy:
        quant_action = "回踩低吸"
    elif score >= 65:
        quant_action = "趋势偏多/持有"
    elif rsi >= rsi_ob:
        quant_action = "超买减仓"
    elif score <= 35:
        quant_action = "破位/观望回避"
    else:
        quant_action = "震荡等待信号"

    # Dynamic ATR-based risk management
    stop_mult = float(p.get("atr_stop_multiplier", 2.0))
    target_mult = float(p.get("atr_target_multiplier", 3.0))
    atr_stop = close - stop_mult * atr
    # Anchor stop near max(ATR stop, just below recent 20D low if reasonable)
    stop_loss = round(max(atr_stop, low_20 * 0.985) if low_20 < close else atr_stop, 2)
    if stop_loss >= close * 0.985:
        stop_loss = round(close - stop_mult * atr, 2)
    take_profit = round(close + target_mult * atr, 2)

    # Ideal entry zone
    zone_low = round(min(ema20, vwap20) * 0.99, 2)
    zone_high = round(max(ema20, vwap20) * 1.01, 2)
    if is_breakout:
        entry_zone = f"${high_20 * 0.99:.2f} - ${close * 1.015:.2f} (突破确认)"
    elif close > ema50:
        entry_zone = f"${zone_low:.2f} - ${zone_high:.2f} (均线/VWAP回踩)"
    else:
        entry_zone = f"${low_20:.2f} - ${ema20:.2f} (等待站稳均线)"

    risk_pct = round(((close - stop_loss) / close) * 100, 2) if close else 0.0
    reward_pct = round(((take_profit - close) / close) * 100, 2) if close else 0.0
    rr_ratio = round(reward_pct / risk_pct, 2) if risk_pct > 0 else 0.0

    return {
        "quant_score": score,
        "quant_action": quant_action,
        "trend_state": trend_state,
        "entry_zone": entry_zone,
        "stop_loss": stop_loss,
        "take_profit": take_profit,
        "rsi_14": round(rsi, 1),
        "rs_vs_spy_20d": rs_vs_spy_20d,
        "change_1d_pct": round(change_1d, 2),
        "change_5d_pct": round(change_5d, 2),
        "close_price": round(close, 2),
        "signals": signals,
        "metrics": {
            "ema20": round(ema20, 2),
            "ema50": round(ema50, 2),
            "ema200": round(ema200, 2),
            "vwap20": round(vwap20, 2),
            "atr14": round(atr, 2),
            "vol_ratio": round(vol_ratio, 2),
            "high_20": round(high_20, 2),
            "low_20": round(low_20, 2),
            "bb_width": round(bb_width, 2),
            "risk_pct": risk_pct,
            "reward_pct": reward_pct,
            "rr_ratio": rr_ratio,
        },
    }
