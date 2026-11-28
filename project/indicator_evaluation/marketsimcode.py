import pandas as pd
import numpy as np
from util import get_data

def author():
    return "sdwivedi63"

def study_group():
    return "sdwivedi63"

def compute_portvals(trades, start_val=10000,com=0.0,imp=0.0):
    trades = trades.copy()
    trades = trades.sort_index()
    sd = trades.index.min()
    ed = trades.index.max()
    syms = trades.columns.tolist()

    date_range = pd.date_range(start=sd, end=ed)
    all_prices = get_data(syms, date_range)

    if 'SPY' in all_prices.columns and 'SPY' not in syms:
        prices = all_prices[syms]
    else:
        prices = all_prices[syms if isinstance(syms, list) else [syms]]

    td = prices.index

    holding = pd.DataFrame(0.0, index=td, columns=syms + ['Cash'])

    for date, row in trades.iterrows():
        if date not in holding.index:
            continue
        for sym in syms:
            shares = row[sym]
            if shares == 0.0:
                continue

            price = prices.loc[date, sym]
            if shares > 0:
                ep = price * (1.0 + imp)
            else:
                ep = price * (1.0 - imp)

            tcf = -1.0 * (shares * ep) - com
            holding.loc[date, sym] += shares
            holding.loc[date, 'Cash'] += tcf

    holding[syms] = holding[syms].cumsum()
    holding['Cash'] = holding['Cash'].cumsum() + start_val

    stock_val = (prices[syms] * holding[syms]).sum(axis=1)
    pv = stock_val + holding['Cash']

    return pd.DataFrame(pv, index=td, columns=['PortVal'])