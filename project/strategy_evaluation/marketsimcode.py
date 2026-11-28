import numpy as np
import pandas as pd
from util import get_data


def author():
    return "sdwivedi63"


def study_group():
    return "sdwivedi63"


def compute_portvals(trades, start_val=100000, com=0.0, imp=0.0):
    if trades is None or len(trades) == 0:
        return pd.DataFrame(columns=["PortVal"], dtype=float)

    trades = trades.copy()
    if isinstance(trades, pd.Series):
        trades = trades.to_frame()

    trades.index = pd.to_datetime(trades.index)
    trades = trades.sort_index()
    trades = trades.groupby(trades.index).sum()

    syms = trades.columns.tolist()
    if not syms:
        return pd.DataFrame(columns=["PortVal"], dtype=float)

    sd = trades.index.min()
    ed = trades.index.max()
    date_range = pd.date_range(start=sd, end=ed)

    all_prices = get_data(syms, date_range)
    if all_prices is None or len(all_prices) == 0:
        return pd.DataFrame(columns=["PortVal"], dtype=float)

    if "SPY" in all_prices.columns and "SPY" not in syms:
        prices = all_prices[syms]
    else:
        prices = all_prices[[s for s in syms if s in all_prices.columns]]

    if prices.empty:
        return pd.DataFrame(columns=["PortVal"], dtype=float)

    prices = prices.ffill().bfill()
    td = prices.index
    active_syms = prices.columns.tolist()

    holding = pd.DataFrame(0.0, index=td, columns=active_syms + ["Cash"])

    for date, row in trades.iterrows():
        pos = int(td.searchsorted(date, side="left"))
        if pos >= len(td):
            continue
        exec_date = td[pos]

        for sym in active_syms:
            shares = float(row.get(sym, 0.0))
            if shares == 0.0:
                continue

            price = float(prices.loc[exec_date, sym])
            if shares > 0.0:
                ep = price * (1.0 + imp)
            else:
                ep = price * (1.0 - imp)

            tcf = -1.0 * (shares * ep) - float(com)
            holding.loc[exec_date, sym] += shares
            holding.loc[exec_date, "Cash"] += tcf

    holding[active_syms] = holding[active_syms].cumsum()
    holding["Cash"] = holding["Cash"].cumsum() + float(start_val)

    stock_val = (prices[active_syms] * holding[active_syms]).sum(axis=1)
    pv = stock_val + holding["Cash"]

    return pd.DataFrame(pv, index=td, columns=["PortVal"])