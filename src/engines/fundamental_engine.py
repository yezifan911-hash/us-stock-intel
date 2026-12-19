"""Long-term fundamental quality, growth, and valuation scoring engine."""

from __future__ import annotations

from typing import Any


def evaluate_fundamentals(fund: dict[str, Any] | None) -> dict[str, Any]:
    """Score a stock's fundamental profile (0-100) across growth, profitability, valuation, and safety."""
    if not fund:
        return {
            "fundamental_score": 50.0,
            "fundamental_grade": "N/A",
            "highlights": ["暂无基本面快照数据"],
            "risks": [],
            "upside_to_target_pct": None,
        }

    score = 50.0
    highlights: list[str] = []
    risks: list[str] = []

    rev_g = fund.get("revenue_growth")
    earn_g = fund.get("earnings_growth")
    gross_m = fund.get("gross_margin")
    op_m = fund.get("operating_margin")
    roe = fund.get("roe")
    fcf = fund.get("free_cashflow")
    pe_fwd = fund.get("pe_forward")
    peg = fund.get("peg_ratio")
    dte = fund.get("debt_to_equity")
    price = fund.get("current_price")
    target = fund.get("target_mean_price")

    # 1. Growth
    if rev_g is not None:
        if rev_g >= 0.25:
            score += 14
            highlights.append(f"营收高速增长 (+{rev_g * 100:.1f}% YoY)")
        elif rev_g >= 0.10:
            score += 8
            highlights.append(f"营收稳健增长 (+{rev_g * 100:.1f}% YoY)")
        elif rev_g < 0:
            score -= 10
            risks.append(f"营收同比下滑 ({rev_g * 100:.1f}%)")

    if earn_g is not None:
        if earn_g >= 0.20:
            score += 8
            highlights.append(f"盈利能力扩张 (+{earn_g * 100:.1f}% YoY)")
        elif earn_g < -0.10:
            score -= 8
            risks.append(f"盈利同比承压 ({earn_g * 100:.1f}%)")

    # 2. Profitability & Moat
    if gross_m is not None:
        if gross_m >= 0.55:
            score += 10
            highlights.append(f"高毛利护城河 ({gross_m * 100:.1f}%)")
        elif gross_m >= 0.35:
            score += 4
        elif gross_m < 0.20:
            score -= 6
            risks.append(f"毛利率偏低 ({gross_m * 100:.1f}%)，定价权较弱")

    if op_m is not None:
        if op_m >= 0.25:
            score += 8
            highlights.append(f"卓越的经营利润率 ({op_m * 100:.1f}%)")
        elif op_m < 0.05:
            score -= 7
            risks.append(f"经营利润率偏薄 ({op_m * 100:.1f}%)")

    if roe is not None:
        if roe >= 0.25:
            score += 6
            highlights.append(f"高资本回报率 ROE ({roe * 100:.1f}%)")
        elif roe < 0.08:
            score -= 4

    if fcf is not None:
        if fcf > 0:
            score += 5
            highlights.append(f"正向自由现金流 (${fcf / 1e9:.2f}B)")
        else:
            score -= 8
            risks.append(f"自由现金流为负 (${fcf / 1e9:.2f}B)")

    # 3. Valuation & Street target
    if pe_fwd is not None and pe_fwd > 0:
        if pe_fwd <= 25:
            score += 6
            highlights.append(f"远期市盈率合理 (Fwd PE {pe_fwd:.1f}x)")
        elif pe_fwd >= 60:
            score -= 8
            risks.append(f"估值溢价较高 (Fwd PE {pe_fwd:.1f}x)，对业绩容错率低")

    if peg is not None and peg > 0:
        if peg <= 1.5:
            score += 6
            highlights.append(f"成长估值性价比较高 (PEG {peg:.2f})")
        elif peg >= 3.0:
            score -= 5
            risks.append(f"PEG 偏高 ({peg:.2f})，透支部分成长预期")

    upside_pct = None
    if price and target and price > 0:
        upside_pct = round(((target - price) / price) * 100, 1)
        if upside_pct >= 15:
            score += 4
            highlights.append(f"华尔街一致目标价 ${target:.2f} (潜在空间 +{upside_pct:.1f}%)")
        elif upside_pct <= -10:
            score -= 4
            risks.append(f"当前股价已高于华尔街一致目标价 ${target:.2f} ({upside_pct:.1f}%)")

    # 4. Balance sheet safety
    if dte is not None:
        if dte > 180:
            score -= 5
            risks.append(f"资产负债率偏高 (Debt/Equity {dte:.1f}%)")
        elif dte < 60:
            score += 3

    score = round(max(0.0, min(100.0, score)), 1)
    if score >= 85:
        grade = "A+"
    elif score >= 75:
        grade = "A"
    elif score >= 62:
        grade = "B"
    elif score >= 48:
        grade = "C"
    else:
        grade = "D"

    return {
        "fundamental_score": score,
        "fundamental_grade": grade,
        "highlights": highlights,
        "risks": risks,
        "upside_to_target_pct": upside_pct,
    }
