import pandas as pd
import numpy as np
import datetime as dt
import matplotlib.pyplot as plt

import TheoreticallyOptimalStrategy as tos
import marketsimcode as msc
import indicators as ind
from util import get_data

def author():
    return "sdwivedi63"

def study_group():
    return "sdwivedi63"


def compute_statistics(portvals):
    pv = portvals.squeeze()
    daily_returns = pv.pct_change().dropna()
    cum_ret = (pv.iloc[-1] / pv.iloc[0]) - 1.0
    stdev_daily = daily_returns.std()
    mean_daily = daily_returns.mean()
    return cum_ret, stdev_daily, mean_daily


def run_project():
    symbol = "JPM"
    sd = dt.datetime(2008, 1, 1)
    ed = dt.datetime(2009, 12, 31)
    sv = 100000.0

    trades = tos.testPolicy(symbol=symbol, sd=sd, ed=ed, sv=sv)
    portvals_tos = msc.compute_portvals(trades, start_val=sv, com=0.0, imp=0.0)

    p = get_data([symbol], pd.date_range(sd, ed))
    prices = p[[symbol]]
    jpm_trades = pd.DataFrame(0.0, index=prices.index, columns=[symbol])
    jpm_trades.iloc[0] = 1000.0
    portvals_jpm = msc.compute_portvals(jpm_trades, start_val=sv, com=0.0, imp=0.0)

    norm_tos = portvals_tos / portvals_tos.iloc[0]
    norm_jpm = portvals_jpm / portvals_jpm.iloc[0]

    plt.figure(figsize=(12, 6))
    plt.plot(norm_jpm.index, norm_jpm, label='Benchmark - JPM', color='purple')
    plt.plot(norm_tos.index, norm_tos, label='Theoretically Optimal Strategy', color='red')
    plt.title('Theoretical Optimal Strategy vs. Benchmark - JPM')
    plt.xlabel('Date')
    plt.ylabel('Normalized Portfolio Value')
    plt.legend()
    plt.savefig('./images/tos_vs_jpm.png')
    plt.close()

    cr_bm, std_bm, mean_bm = compute_statistics(portvals_jpm)
    cr_tos, std_tos, mean_tos = compute_statistics(portvals_tos)

    results_text = f"""
    Cumulative Return (JPM):{cr_bm:.6f}
    Cumulative Return (TOS):{cr_tos:.6f}

    Stdev Daily Returns (JPM):{std_bm:.6f}
    Stdev Daily Returns (TOS):{std_tos:.6f}

    Mean Daily Returns (JPM):{mean_bm:.6f}
    Mean Daily Returns (TOS):{mean_tos:.6f}
    """
    print(results_text)

    with open('p6_results.txt', 'w') as f:
        f.write(results_text)

    ind.charts(symbol=symbol, sd=sd, ed=ed)


if __name__ == "__main__":
    run_project()