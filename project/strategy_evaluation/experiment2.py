import datetime as dt

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ManualStrategy import compute_portfolio_stats
from marketsimcode import compute_portvals
from StrategyLearner import StrategyLearner


def author():
    return "sdwivedi63"


def study_group():
    return "sdwivedi63"


def run_experiment2(symbol="JPM", sv=100000, commission=0.0, impacts=None):
    if impacts is None:
        impacts = [0.0, 0.005, 0.02, 0.05]

    sd = dt.datetime(2008, 1, 1)
    ed = dt.datetime(2009, 12, 31)

    records = []
    for imp in impacts:
        sl = StrategyLearner(verbose=False, impact=imp, commission=commission)
        sl.add_evidence(symbol=symbol, sd=sd, ed=ed, sv=sv)
        trades = sl.testPolicy(symbol=symbol, sd=sd, ed=ed, sv=sv)
        pv = compute_portvals(trades, start_val=sv, com=commission, imp=imp)["PortVal"]
        stats = compute_portfolio_stats(pv)

        non_zero = trades[trades[symbol] != 0.0][symbol]
        trade_count = int(len(non_zero))
        total_shares_traded = float(np.abs(trades[symbol]).sum())

        records.append(
            {
                "impact": imp,
                "trade_count": trade_count,
                "total_shares_traded": total_shares_traded,
                "cum_ret": stats["cum_ret"],
                "std_daily": stats["std_daily"],
                "mean_daily": stats["mean_daily"],
            }
        )

    df = pd.DataFrame(records)
    df.to_csv("./images/exp2_impact_results.csv", index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(df["impact"], df["trade_count"], marker="o", color="navy", linewidth=2)
    ax1.set_title(f"Trade Count vs Market Impact ({symbol} In-Sample)")
    ax1.set_xlabel("Market Impact")
    ax1.set_ylabel("Number of Trades")
    ax1.grid(True, alpha=0.25)

    ax2.plot(df["impact"], df["cum_ret"] * 100.0, marker="s", color="darkgreen", linewidth=2)
    ax2.set_title(f"Cumulative Return % vs Market Impact ({symbol} In-Sample)")
    ax2.set_xlabel("Market Impact")
    ax2.set_ylabel("Cumulative Return %")
    ax2.grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig("./images/exp2_impact.png")
    plt.close()

    return df


if __name__ == "__main__":
    df_exp2 = run_experiment2()
