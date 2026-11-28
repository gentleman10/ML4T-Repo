import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from util import get_data

def author():
    return "sdwivedi63"

def study_group():
    return "sdwivedi63"

def _get_sma(prices, window=14):
    return prices.rolling(window=window).mean()

def get_bbp(prices, window=20):
    sma = _get_sma(prices, window)
    std = prices.rolling(window=window).std()
    bbp = (prices - sma) / (2 * std)
    return bbp


def get_rsi(prices, window=14):
    delta = prices.diff()
    g = delta.where(delta > 0, 0.0)
    l = -delta.where(delta < 0, 0.0)

    ag = g.rolling(window=window).mean()
    al = l.rolling(window=window).mean()

    rs = ag / al
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return (rsi - 50.0) / 50.0

def get_momentum(prices, window=10):
    return (prices / prices.shift(window)) - 1.0

def get_sma_ratio(prices, window=50):
    sma = _get_sma(prices, window)
    return (prices / sma) - 1.0

def get_macd_oscillator(prices):
    ema12 = prices.ewm(span=12, adjust=False).mean()
    ema26 = prices.ewm(span=26, adjust=False).mean()
    ml = ema12 - ema26
    sl = ml.ewm(span=9, adjust=False).mean()
    return ml - sl


def charts(symbol="JPM", sd=pd.Timestamp("2008-01-01"), ed=pd.Timestamp("2009-12-31")):
    symbols_list = [symbol] if isinstance(symbol, str) else list(symbol)
    raw_data = get_data(symbols_list, pd.date_range(sd, ed))
    prices = raw_data[symbols_list[0]]
    norm_price = prices / prices.iloc[0]
    indicators = [
        ("./images/bbp.png", get_bbp(prices), "Bollinger Band Percentage (window=20)", "blue", 1.0, 0.0),
        ("./images/rsi.png", get_rsi(prices), "Relative Strength Index (window=14)", "purple", 0.5, -0.5),
        ("./images/momentum.png", get_momentum(prices), "Momentum (window=10)", "orange", 0.0, None),
        ("./images/sma_ratio.png", get_sma_ratio(prices), "Price to SMA Ratio (SMA=50)", "brown", 0.0, None),
        ("./images/macd.png", get_macd_oscillator(prices), "MACD Oscillator (12, 26, 9)", "teal", 0.0, None)
    ]

    for filename, series, title, color, line1, line2 in indicators:
        plt.figure(figsize=(10, 6))
        plt.plot(prices.index, norm_price, label="Normalized Price", color="black", alpha=0.5)
        plt.plot(prices.index, series, label=title, color=color)
        if line1 is not None:
            plt.axhline(line1, color='red', linestyle='--', alpha=0.5)
        if line2 is not None:
            plt.axhline(line2, color='green', linestyle='--', alpha=0.5)
        plt.title(title + f" - {symbol}")
        plt.xlabel('Date')
        plt.ylabel('Value')
        plt.legend()
        plt.savefig(filename)
        plt.close()

if __name__ == "__main__":
    charts()