import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from util import get_data


def author():
    return "sdwivedi63"


def study_group():
    return "sdwivedi63"


def _get_sma(prices, window=14):
    return prices.rolling(window=window, min_periods=1).mean()


def get_bbp(prices, window=20):
    sma = _get_sma(prices, window=window)
    std = prices.rolling(window=window, min_periods=1).std().fillna(0.0)
    denom = 2.0 * std
    bbp = np.where(denom != 0.0, (prices - sma) / denom, 0.0)
    return pd.Series(bbp, index=prices.index, dtype=float).fillna(0.0)


def get_rsi(prices, window=14):
    delta = prices.diff().fillna(0.0)
    gains = delta.where(delta > 0.0, 0.0)
    losses = (-delta.where(delta < 0.0, 0.0))

    avg_gain = gains.rolling(window=window, min_periods=1).mean()
    avg_loss = losses.rolling(window=window, min_periods=1).mean()

    rsi = pd.Series(50.0, index=prices.index, dtype=float)
    both_zero = (avg_gain == 0.0) & (avg_loss == 0.0)
    loss_zero = (avg_loss == 0.0) & (~both_zero)
    normal = (~both_zero) & (~loss_zero)

    rsi.loc[loss_zero] = 100.0
    rs = avg_gain.loc[normal] / avg_loss.loc[normal]
    rsi.loc[normal] = 100.0 - (100.0 / (1.0 + rs))

    scaled_rsi = (rsi - 50.0) / 50.0
    return scaled_rsi.replace([np.inf, -np.inf], 0.0).fillna(0.0)


def get_macd_oscillator(prices, fast=12, slow=26, signal=9):
    ema_fast = prices.ewm(span=fast, adjust=False).mean()
    ema_slow = prices.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    osc = macd_line - signal_line
    return osc.replace([np.inf, -np.inf], 0.0).fillna(0.0)


def charts(symbol="JPM", sd=pd.Timestamp("2008-01-01"), ed=pd.Timestamp("2009-12-31")):

    symbols_list = [symbol] if isinstance(symbol, str) else list(symbol)
    raw_data = get_data(symbols_list, pd.date_range(sd, ed))
    prices = raw_data[symbols_list[0]].ffill().bfill()
    norm_price = prices / prices.iloc[0]

    series_specs = [
        ("./images/bbp.png", get_bbp(prices), "Bollinger Band Percentage (window=20)", "blue", 1.0, -1.0),
        ("./images/rsi.png", get_rsi(prices), "Relative Strength Index (window=14)", "purple", 0.5, -0.5),
        ("./images/macd.png", get_macd_oscillator(prices), "MACD Oscillator (12, 26, 9)", "teal", 0.0, None),
    ]

    for filename, series, title, color, line1, line2 in series_specs:
        plt.figure(figsize=(10, 6))
        plt.plot(prices.index, norm_price, label="Normalized Price", color="black", alpha=0.5)
        plt.plot(prices.index, series, label=title, color=color)
        if line1 is not None:
            plt.axhline(line1, color="red", linestyle="--", alpha=0.5)
        if line2 is not None:
            plt.axhline(line2, color="green", linestyle="--", alpha=0.5)
        plt.title(f"{title} - {symbol}")
        plt.xlabel("Date")
        plt.ylabel("Value")
        plt.legend()
        plt.tight_layout()
        plt.savefig(filename)
        plt.close()


if __name__ == "__main__":
    charts()