import datetime as dt

import matplotlib.pyplot as plt
import pandas as pd
from ManualStrategy import ManualStrategy, compute_portfolio_stats
from marketsimcode import compute_portvals
from StrategyLearner import StrategyLearner


def author():
    return "sdwivedi63"


def study_group():
    return "sdwivedi63"


def _benchmark_trades(symbol, index):
    bench = pd.DataFrame(data=0.0, index=index, columns=[symbol], dtype=float)
    if len(index) > 0:
        bench.iloc[0, 0] = 1000.0
    return bench


def _run_and_plot(symbol, sd, ed, sv, commission, impact, manual_trades, learner_trades, out_path, title):
    bench_trades = _benchmark_trades(symbol, manual_trades.index)

    manual_pv = compute_portvals(manual_trades, start_val=sv, com=commission, imp=impact)["PortVal"]
    learner_pv = compute_portvals(learner_trades, start_val=sv, com=commission, imp=impact)["PortVal"]
    bench_pv = compute_portvals(bench_trades, start_val=sv, com=commission, imp=impact)["PortVal"]

    norm_manual = manual_pv / manual_pv.iloc[0]
    norm_learner = learner_pv / learner_pv.iloc[0]
    norm_bench = bench_pv / bench_pv.iloc[0]

    plt.figure(figsize=(11, 6))
    plt.plot(norm_bench.index, norm_bench, label="Benchmark", color="purple", linewidth=1.5)
    plt.plot(norm_manual.index, norm_manual, label="Manual Strategy", color="red", linewidth=1.5)
    plt.plot(norm_learner.index, norm_learner, label="Strategy Learner (Q-Learning)", color="green", linewidth=1.5)

    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Normalized Portfolio Value")
    plt.legend(loc="best")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

    return {
        "manual": compute_portfolio_stats(manual_pv),
        "learner": compute_portfolio_stats(learner_pv),
        "benchmark": compute_portfolio_stats(bench_pv),
    }


def run_experiment1(symbol="JPM", sv=100000, commission=9.95, impact=0.005):
    in_sd = dt.datetime(2008, 1, 1)
    in_ed = dt.datetime(2009, 12, 31)
    out_sd = dt.datetime(2010, 1, 1)
    out_ed = dt.datetime(2011, 12, 31)

    ms = ManualStrategy(verbose=False, impact=impact, commission=commission)
    ms.add_evidence(symbol=symbol, sd=in_sd, ed=in_ed, sv=sv)
    ms_in_trades = ms.testPolicy(symbol=symbol, sd=in_sd, ed=in_ed, sv=sv)
    ms_out_trades = ms.testPolicy(symbol=symbol, sd=out_sd, ed=out_ed, sv=sv)

    sl = StrategyLearner(verbose=False, impact=impact, commission=commission)
    sl.add_evidence(symbol=symbol, sd=in_sd, ed=in_ed, sv=sv)
    sl_in_trades = sl.testPolicy(symbol=symbol, sd=in_sd, ed=in_ed, sv=sv)
    sl_out_trades = sl.testPolicy(symbol=symbol, sd=out_sd, ed=out_ed, sv=sv)

    in_stats = _run_and_plot(
        symbol=symbol,
        sd=in_sd,
        ed=in_ed,
        sv=sv,
        commission=commission,
        impact=impact,
        manual_trades=ms_in_trades,
        learner_trades=sl_in_trades,
        out_path="./images/exp1_in_sample.png",
        title=f"Experiment 1: Manual Strategy vs Strategy Learner (Q-Learner) vs. Benchmark - {symbol} (In-Sample)",
    )
    out_stats = _run_and_plot(
        symbol=symbol,
        sd=out_sd,
        ed=out_ed,
        sv=sv,
        commission=commission,
        impact=impact,
        manual_trades=ms_out_trades,
        learner_trades=sl_out_trades,
        out_path="./images/exp1_out_of_sample.png",
        title=f"Experiment 1: Manual Strategy vs Strategy Learner (Q-Learner) vs. Benchmark - {symbol} (Out-of-Sample)",
    )

    rows = []
    for period_label, stats_dict in [("In-Sample", in_stats), ("Out-of-Sample", out_stats)]:
        for strat_label, key in [("Manual Strategy", "manual"), ("Strategy Learner", "learner"), ("Benchmark", "benchmark")]:
            st = stats_dict[key]
            rows.append(
                {
                    "Period": period_label,
                    "Strategy": strat_label,
                    "Cumulative Return": f"{st['cum_ret']:.6f}",
                    "Daily Return STDEV": f"{st['std_daily']:.6f}",
                    "Daily Return Mean": f"{st['mean_daily']:.6f}",
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv("./images/exp1_summary.csv", index=False)
    return df


if __name__ == "__main__":
    df_res = run_experiment1()