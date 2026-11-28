import pandas as pd
import numpy as np
from util import get_data

def author():
    return "sdwivedi63"

def study_group():
    return "sdwivedi63"

def testPolicy(symbol="JPM", sd=pd.Timestamp("2008-01-01"), ed=pd.Timestamp("2009-12-31"), sv=100000):
    d= pd.date_range(sd,ed)
    p = get_data([symbol],d)
    if 'SPY' in p.columns:
        p = p.drop(columns=['SPY'])

    df_trades = pd.DataFrame(0.0, index=p.index, columns=[symbol])
    cp = 0
    ps = p[symbol].values
    il=p.index

    for i in range(len(ps) -1):
        today = ps[i]
        tomorrow = ps[i+1]

        if tomorrow > today:
            tp = 1000
        else:
            tp = -1000

        trade = tp - cp
        if trade != 0:
            df_trades.loc[il[i], symbol] = trade
            cp = tp

    if len(ps) > 0 and cp != 0:
        df_trades.loc[il[-1], symbol] = -cp

    return df_trades