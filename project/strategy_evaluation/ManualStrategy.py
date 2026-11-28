import datetime as dt

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from indicators import get_bbp, get_macd_oscillator, get_rsi
from marketsimcode import compute_portvals
from util import get_data


def author():
    return "sdwivedi63"


def study_group():
    return "sdwivedi63"


def compute_portfolio_stats(portvals):
    vals = portvals["PortVal"] if isinstance(portvals, pd.DataFrame) else portvals
    daily_rets = vals.pct_change().dropna()
    cum_ret = (vals.iloc[-1] / vals.iloc[0]) - 1.0
    std_daily = daily_rets.std()
    mean_daily = daily_rets.mean()
    return {
        "cum_ret": float(cum_ret),
        "std_daily": float(std_daily),
        "mean_daily": float(mean_daily),
    }


class ManualStrategy(object):
    def __init__(self, verbose=False, impact=0.0, commission=0.0):
        self.verbose = verbose
        self.impact = impact
        self.commission = commission

    def add_evidence(self, symbol="IBM", sd=dt.datetime(2008, 1, 1), ed=dt.datetime(2009, 1, 1), sv=100000):
        pass

    def _update_prices_with_buffer_window(self, symbol, sd, ed, buffer_days=90):
        extended_sd = pd.Timestamp(sd) - pd.Timedelta(days=buffer_days)
        raw = get_data([symbol], pd.date_range(extended_sd, ed))
        full_series = raw[symbol].ffill().bfill()
        trading_days = raw.loc[pd.Timestamp(sd) : pd.Timestamp(ed)].index
        return full_series, trading_days

    def testPolicy(self, symbol="IBM", sd=dt.datetime(2009, 1, 1), ed=dt.datetime(2010, 1, 1), sv=100000):
        full_prices, trading_days = self._update_prices_with_buffer_window(symbol, sd, ed)
        if len(trading_days) == 0:
            return pd.DataFrame(columns=[symbol], dtype=float)

        bbp_full = get_bbp(full_prices, window=20)
        rsi_full = get_rsi(full_prices, window=14)
        macd_full = get_macd_oscillator(full_prices)

        price_scale = full_prices.rolling(window=50, min_periods=1).mean().replace(0.0, np.nan).ffill().bfill()
        norm_macd_full = (macd_full / price_scale).fillna(0.0)

        bbp = bbp_full.reindex(trading_days).fillna(0.0)
        rsi = rsi_full.reindex(trading_days).fillna(0.0)
        macd_sig = norm_macd_full.reindex(trading_days).fillna(0.0)

        score = np.zeros(len(trading_days), dtype=float)
        score += np.where(bbp.values < 0.25, 1.0, np.where(bbp.values > 0.75, -1.0, 0.0))
        score += np.where(rsi.values < -0.25, 1.0, np.where(rsi.values > 0.25, -1.0, 0.0))
        score += np.where(macd_sig.values > 0.002, -1.0, np.where(macd_sig.values < -0.002, 1.0, 0.0))

        dynamic_trade_threshold = 1.25 + (10.0 * self.impact)

        target_pos = np.zeros(len(trading_days), dtype=float)
        current_target = 0.0
        for i, s_val in enumerate(score):
            if s_val >= dynamic_trade_threshold:
                current_target = 1000.0
            elif s_val <= -dynamic_trade_threshold:
                current_target = -1000.0
            elif (current_target > 0.0 and s_val < 0.0) or (current_target < 0.0 and s_val > 0.0):
                current_target = 0.0
            target_pos[i] = current_target

        effective_target = np.zeros_like(target_pos)
        if len(target_pos) > 1:
            effective_target[1:] = target_pos[:-1]

        holdings = np.zeros_like(effective_target)
        trades_arr = np.zeros_like(effective_target)
        prev_holding = 0.0
        for i, desired in enumerate(effective_target):
            delta = desired - prev_holding
            if prev_holding + delta > 1000.0:
                delta = 1000.0 - prev_holding
            elif prev_holding + delta < -1000.0:
                delta = -1000.0 - prev_holding
            trades_arr[i] = delta
            prev_holding += delta
            holdings[i] = prev_holding

        trades = pd.DataFrame(data=trades_arr, index=trading_days, columns=[symbol], dtype=float)
        if self.verbose:
            print(f"ManualStrategy ({symbol}): total non-zero trades = {(trades[symbol] != 0).sum()}")
        return trades

    def _benchmark_trades(self, symbol, trading_days):
        bench = pd.DataFrame(data=0.0, index=trading_days, columns=[symbol], dtype=float)
        if len(trading_days) > 0:
            bench.iloc[0, 0] = 1000.0
        return bench

    def _plot_period(self, symbol, sd, ed, sv, out_path, title):
        trades = self.testPolicy(symbol=symbol, sd=sd, ed=ed, sv=sv)
        bench_trades = self._benchmark_trades(symbol, trades.index)

        strat_pv = compute_portvals(trades, start_val=sv, com=self.commission, imp=self.impact)["PortVal"]
        bench_pv = compute_portvals(bench_trades, start_val=sv, com=self.commission, imp=self.impact)["PortVal"]

        norm_strat = strat_pv / strat_pv.iloc[0]
        norm_bench = bench_pv / bench_pv.iloc[0]

        pos = trades[symbol].cumsum()
        long_entries = trades.index[(pos == 1000.0) & (pos.shift(1).fillna(0.0) != 1000.0)]
        short_entries = trades.index[(pos == -1000.0) & (pos.shift(1).fillna(0.0) != -1000.0)]

        plt.figure(figsize=(11, 6))
        plt.plot(norm_bench.index, norm_bench, label="Benchmark", color="purple", linewidth=1.5)
        plt.plot(norm_strat.index, norm_strat, label="Manual Strategy", color="red", linewidth=1.5)

        for idx, dt_val in enumerate(long_entries):
            plt.axvline(
                dt_val,
                color="blue",
                linestyle="--",
                alpha=0.65,
                linewidth=1.0,
                label="Long Entry" if idx == 0 else "",
            )
        for idx, dt_val in enumerate(short_entries):
            plt.axvline(
                dt_val,
                color="black",
                linestyle=":",
                alpha=0.75,
                linewidth=1.0,
                label="Short Entry" if idx == 0 else "",
            )

        plt.title(title)
        plt.xlabel("Date")
        plt.ylabel("Normalized Portfolio Value")
        plt.legend(loc="best")
        plt.grid(True, alpha=0.25)
        plt.tight_layout()
        plt.savefig(out_path)
        plt.close()

        return {
            "manual": compute_portfolio_stats(strat_pv),
            "benchmark": compute_portfolio_stats(bench_pv),
        }

    def generate_report_outputs(self, symbol="JPM", sv=100000):
        in_sd = dt.datetime(2008, 1, 1)
        in_ed = dt.datetime(2009, 12, 31)
        out_sd = dt.datetime(2010, 1, 1)
        out_ed = dt.datetime(2011, 12, 31)

        in_stats = self._plot_period(
            symbol=symbol,
            sd=in_sd,
            ed=in_ed,
            sv=sv,
            out_path="./images/manual_in_sample.png",
            title=f"Manual Strategy vs. Benchmark - {symbol} (In-Sample 2008-2009)",
        )
        out_stats = self._plot_period(
            symbol=symbol,
            sd=out_sd,
            ed=out_ed,
            sv=sv,
            out_path="./images/manual_out_of_sample.png",
            title=f"Manual Strategy vs. Benchmark - {symbol} (Out-of-Sample 2010-2011)",
        )

        rows = [
            ("In-Sample", "Manual Strategy", in_stats["manual"]),
            ("In-Sample", "Benchmark", in_stats["benchmark"]),
            ("Out-of-Sample", "Manual Strategy", out_stats["manual"]),
            ("Out-of-Sample", "Benchmark", out_stats["benchmark"]),
        ]
        summary_df = pd.DataFrame(
            [
                {
                    "Period": period,
                    "Strategy": name,
                    "Cumulative Return": f"{st['cum_ret']:.6f}",
                    "Daily Return STDEV": f"{st['std_daily']:.6f}",
                    "Daily Return Mean": f"{st['mean_daily']:.6f}",
                }
                for period, name, st in rows
            ]
        )
        summary_df.to_csv("./images/manual_summary_table.csv", index=False)
        return summary_df


if __name__ == "__main__":
    ms = ManualStrategy(verbose=False, impact=0.005, commission=9.95)
    df = ms.generate_report_outputs(symbol="JPM", sv=100000)