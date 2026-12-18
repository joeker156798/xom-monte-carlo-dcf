"""
Monte Carlo DCF Valuation Engine: ExxonMobil (XOM)
==================================================
1. Pulls historical public financial statements (via yfinance; falls back to
   embedded FY2019-FY2024 figures if offline) and derives free cash flow.
2. Projects a 5-year FCF stream and a Gordon-growth terminal value.
3. Runs a Monte Carlo simulation on the TWO key valuation drivers:
       - revenue growth rate
       - discount rate (WACC)
4. Charts the simulated distribution of fair values against the current price.

Usage:
    pip install numpy pandas matplotlib yfinance
    python xom_monte_carlo_dcf.py
    python xom_monte_carlo_dcf.py --sims 50000 --growth 0.03 --wacc 0.085
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # render to files; no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TICKER = "XOM"

# --------------------------------------------------------------------------
# Fallback data ($ billions), FY2019-FY2024, from ExxonMobil 10-K filings.
# APPROXIMATE: used only when yfinance is unavailable. Verify against the
# 10-Ks (SEC EDGAR) before relying on any output.
# --------------------------------------------------------------------------
FALLBACK = {
    "years": [2019, 2020, 2021, 2022, 2023, 2024],
    "revenue": [264.9, 181.5, 285.6, 413.7, 344.6, 349.6],
    "cfo": [29.7, 14.7, 45.6, 76.8, 55.4, 55.0],       # cash from operations
    "capex": [24.4, 21.4, 12.1, 18.4, 22.7, 24.3],     # additions to PP&E
    "total_debt": 41.7,
    "cash": 23.0,
    "shares": 4.3,                                      # billions
    "price": 153.0,
}


@dataclass
class Config:
    sims: int = 20_000
    horizon: int = 5               # explicit projection years
    growth_mean: float = 0.03      # mean annual revenue growth
    growth_sd: float = 0.025
    wacc_mean: float = 0.085       # mean discount rate
    wacc_sd: float = 0.010
    terminal_growth: float = 0.02  # held fixed (Gordon growth)
    margin_years: int = 4          # years averaged for normalized FCF margin
    seed: int = 42
    outdir: str = "xom_output"


# --------------------------------------------------------------------------
# 1. Data
# --------------------------------------------------------------------------
def load_financials() -> dict:
    """Try yfinance first; fall back to embedded data on any failure."""
    try:
        import yfinance as yf

        t = yf.Ticker(TICKER)
        inc, cf, bs = t.financials, t.cashflow, t.balance_sheet
        revenue = inc.loc["Total Revenue"]
        cfo = cf.loc["Operating Cash Flow"]
        capex = cf.loc["Capital Expenditure"].abs()
        df = pd.concat([revenue, cfo, capex], axis=1, keys=["revenue", "cfo", "capex"])
        df = (df.dropna().sort_index() / 1e9)
        if len(df) < 3:
            raise ValueError("not enough years returned")

        debt = bs.loc["Total Debt"].iloc[0] / 1e9
        cash_row = next(r for r in ("Cash Cash Equivalents And Short Term Investments",
                                    "Cash And Cash Equivalents") if r in bs.index)
        cash = bs.loc[cash_row].iloc[0] / 1e9
        info = t.info
        shares = info.get("sharesOutstanding", 0) / 1e9
        price = info.get("currentPrice") or info.get("regularMarketPrice")
        if not shares or not price:
            raise ValueError("missing shares/price")

        df.index = [d.year for d in df.index]
        print("Data source: yfinance (live)")
        return dict(df=df, debt=debt, cash=cash, shares=shares, price=float(price))
    except Exception as exc:  # noqa: BLE001
        print(f"Data source: embedded FY2019-24 fallback ({type(exc).__name__}: {exc})")
        df = pd.DataFrame(
            {k: FALLBACK[k] for k in ("revenue", "cfo", "capex")},
            index=FALLBACK["years"],
        )
        return dict(df=df, debt=FALLBACK["total_debt"], cash=FALLBACK["cash"],
                    shares=FALLBACK["shares"], price=FALLBACK["price"])


# --------------------------------------------------------------------------
# 2. DCF core (vectorized so Monte Carlo runs in milliseconds)
# --------------------------------------------------------------------------
def dcf_per_share(growth, wacc, *, rev0, margin, tg, horizon, net_debt, shares):
    """
    Intrinsic value per share. `growth` and `wacc` may be scalars or arrays
    (broadcast together), which is what powers both the simulation and heatmap.
    """
    growth, wacc = np.broadcast_arrays(np.asarray(growth, float), np.asarray(wacc, float))
    pv_fcf = np.zeros_like(growth)
    for t in range(1, horizon + 1):
        fcf_t = rev0 * (1 + growth) ** t * margin
        pv_fcf += fcf_t / (1 + wacc) ** t
    fcf_n = rev0 * (1 + growth) ** horizon * margin
    terminal = fcf_n * (1 + tg) / (wacc - tg)
    pv_terminal = terminal / (1 + wacc) ** horizon
    equity = pv_fcf + pv_terminal - net_debt
    return equity / shares


# --------------------------------------------------------------------------
# 3. Monte Carlo
# --------------------------------------------------------------------------
def run_simulation(cfg: Config, fin: dict) -> dict:
    df = fin["df"].copy()
    df["fcf"] = df["cfo"] - df["capex"]
    df["fcf_margin"] = df["fcf"] / df["revenue"]

    rev0 = df["revenue"].iloc[-1]
    margin = df["fcf_margin"].tail(cfg.margin_years).mean()
    net_debt = fin["debt"] - fin["cash"]
    n_years = len(df) - 1
    hist_cagr = (df["revenue"].iloc[-1] / df["revenue"].iloc[0]) ** (1 / n_years) - 1

    rng = np.random.default_rng(cfg.seed)
    growth = rng.normal(cfg.growth_mean, cfg.growth_sd, cfg.sims)
    wacc = rng.normal(cfg.wacc_mean, cfg.wacc_sd, cfg.sims)
    # Guard: Gordon growth needs WACC comfortably above terminal growth.
    wacc = np.maximum(wacc, cfg.terminal_growth + 0.02)

    kw = dict(rev0=rev0, margin=margin, tg=cfg.terminal_growth,
              horizon=cfg.horizon, net_debt=net_debt, shares=fin["shares"])
    values = dcf_per_share(growth, wacc, **kw)
    base = float(dcf_per_share(cfg.growth_mean, cfg.wacc_mean, **kw))

    return dict(df=df, values=values, growth=growth, wacc=wacc, base=base,
                kw=kw, margin=margin, hist_cagr=hist_cagr, net_debt=net_debt)


# --------------------------------------------------------------------------
# 4. Charts
# --------------------------------------------------------------------------
def make_charts(cfg: Config, fin: dict, res: dict, outdir: Path) -> None:
    price, vals = fin["price"], res["values"]
    p5, p25, p50, p75, p95 = np.percentile(vals, [5, 25, 50, 75, 95])
    prob_under = (vals > price).mean()

    # --- Chart 1: distribution of fair values vs current price ------------
    fig, ax = plt.subplots(figsize=(10, 5.5))
    lo, hi = np.percentile(vals, [0.5, 99.5])
    ax.hist(vals[(vals >= lo) & (vals <= hi)], bins=70, color="#4C78A8",
            alpha=0.85, edgecolor="white", linewidth=0.3)
    ax.axvspan(p5, p95, color="#4C78A8", alpha=0.10, label=f"90% range: \\${p5:,.0f} to \\${p95:,.0f}")
    ax.axvline(price, color="#D62728", lw=2.2, label=f"Current price: ${price:,.2f}")
    ax.axvline(p50, color="black", lw=1.8, ls="--", label=f"Median fair value: ${p50:,.2f}")
    ax.set_title(f"ExxonMobil Monte Carlo DCF ({cfg.sims:,} simulations)\n"
                 f"P(fair value > price) = {prob_under:.0%}", fontsize=13)
    ax.set_xlabel("Intrinsic value per share ($)")
    ax.set_ylabel("Frequency")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(outdir / "1_fair_value_distribution.png", dpi=170)
    plt.close(fig)

    # --- Chart 2: cumulative distribution ---------------------------------
    fig, ax = plt.subplots(figsize=(10, 5.5))
    s = np.sort(vals)
    cdf = np.arange(1, len(s) + 1) / len(s)
    ax.plot(s, cdf, color="#4C78A8", lw=2.2)
    ax.axvline(price, color="#D62728", lw=2.2, label=f"Current price: ${price:,.2f}")
    ax.axhline(1 - prob_under, color="gray", ls=":", lw=1)
    ax.set_xlim(lo, hi)
    ax.set_title(f"Cumulative probability of fair value\n"
                 f"{1 - prob_under:.0%} of scenarios fall below the current price", fontsize=13)
    ax.set_xlabel("Intrinsic value per share ($)")
    ax.set_ylabel("Cumulative probability")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(outdir / "2_cumulative_probability.png", dpi=170)
    plt.close(fig)

    # --- Chart 3: sensitivity heatmap (growth x WACC) ---------------------
    g_axis = np.linspace(cfg.growth_mean - 2 * cfg.growth_sd,
                         cfg.growth_mean + 2 * cfg.growth_sd, 9)
    w_axis = np.linspace(cfg.wacc_mean - 2 * cfg.wacc_sd,
                         cfg.wacc_mean + 2 * cfg.wacc_sd, 9)
    grid = dcf_per_share(g_axis[None, :], w_axis[:, None], **res["kw"])
    fig, ax = plt.subplots(figsize=(10, 5.5))
    im = ax.imshow(grid, origin="lower", aspect="auto", cmap="RdYlGn",
                   vmin=price * 0.5, vmax=price * 1.5)
    ax.set_xticks(range(9), [f"{g:.1%}" for g in g_axis])
    ax.set_yticks(range(9), [f"{w:.1%}" for w in w_axis])
    for i in range(9):
        for j in range(9):
            ax.text(j, i, f"{grid[i, j]:.0f}", ha="center", va="center", fontsize=8)
    ax.set_xlabel("Revenue growth rate")
    ax.set_ylabel("Discount rate (WACC)")
    ax.set_title(f"Fair value per share by growth and WACC (green = above ${price:,.0f} price)",
                 fontsize=13)
    fig.colorbar(im, ax=ax, label="$ per share")
    fig.tight_layout()
    fig.savefig(outdir / "3_sensitivity_heatmap.png", dpi=170)
    plt.close(fig)

    # --- Chart 4: historical FCF the projection is built on ---------------
    df = res["df"]
    fig, ax1 = plt.subplots(figsize=(10, 5.5))
    ax1.bar(df.index.astype(str), df["fcf"], color="#4C78A8", label="Free cash flow ($B)")
    ax1.set_ylabel("Free cash flow ($B)")
    ax2 = ax1.twinx()
    ax2.plot(df.index.astype(str), df["fcf_margin"] * 100, color="#F58518",
             marker="o", lw=2, label="FCF margin (%)")
    ax2.axhline(res["margin"] * 100, color="#F58518", ls="--", lw=1,
                label=f"Normalized margin used: {res['margin']:.1%}")
    ax2.set_ylabel("FCF margin (%)")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, frameon=False, loc="upper left")
    ax1.set_title("Historical free cash flow (CFO - capex)", fontsize=13)
    ax1.spines[["top"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(outdir / "4_historical_fcf.png", dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------
# 5. Main
# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Monte Carlo DCF engine for ExxonMobil")
    ap.add_argument("--sims", type=int, default=Config.sims)
    ap.add_argument("--growth", type=float, default=Config.growth_mean, help="mean revenue growth")
    ap.add_argument("--growth-sd", type=float, default=Config.growth_sd)
    ap.add_argument("--wacc", type=float, default=Config.wacc_mean, help="mean discount rate")
    ap.add_argument("--wacc-sd", type=float, default=Config.wacc_sd)
    ap.add_argument("--terminal", type=float, default=Config.terminal_growth)
    ap.add_argument("--outdir", default=Config.outdir)
    a, _ = ap.parse_known_args()  # tolerant of Jupyter/Colab extra args

    cfg = Config(sims=a.sims, growth_mean=a.growth, growth_sd=a.growth_sd,
                 wacc_mean=a.wacc, wacc_sd=a.wacc_sd, terminal_growth=a.terminal,
                 outdir=a.outdir)
    outdir = Path(cfg.outdir)
    outdir.mkdir(exist_ok=True)

    fin = load_financials()
    res = run_simulation(cfg, fin)
    vals, price = res["values"], fin["price"]
    pct = np.percentile(vals, [5, 25, 50, 75, 95])

    print("\n=== Inputs ===")
    print(f"Latest revenue:        ${res['kw']['rev0']:,.1f}B")
    print(f"Normalized FCF margin: {res['margin']:.1%} (avg of last {cfg.margin_years} yrs)")
    print(f"Historical rev CAGR:   {res['hist_cagr']:.1%}  (reference only; cyclical)")
    print(f"Net debt:              ${res['net_debt']:,.1f}B | Shares: {fin['shares']:.2f}B")
    print(f"Growth ~ N({cfg.growth_mean:.1%}, {cfg.growth_sd:.1%}) | "
          f"WACC ~ N({cfg.wacc_mean:.1%}, {cfg.wacc_sd:.1%}) | terminal g = {cfg.terminal_growth:.1%}")

    print("\n=== Results ===")
    print(f"Current share price:   ${price:,.2f}")
    print(f"Base-case fair value:  ${res['base']:,.2f}")
    print(f"Simulated mean:        ${vals.mean():,.2f}  (std ${vals.std():,.2f})")
    print(f"Percentiles 5/25/50/75/95: " + " / ".join(f"${p:,.0f}" for p in pct))
    print(f"P(fair value > price): {(vals > price).mean():.1%}")

    pd.DataFrame({"growth": res["growth"], "wacc": res["wacc"], "fair_value": vals}) \
        .to_csv(outdir / "simulation_results.csv", index=False)
    make_charts(cfg, fin, res, outdir)
    print(f"\nCharts and CSV saved to ./{outdir}/")


if __name__ == "__main__":
    main()
