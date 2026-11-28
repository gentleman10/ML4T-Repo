import datetime as dt
import random

import matplotlib

matplotlib.use("Agg")
import numpy as np

from experiment1 import run_experiment1
from experiment2 import run_experiment2
from indicators import charts
from ManualStrategy import ManualStrategy
from StrategyLearner import StrategyLearner


def author():
    return "sdwivedi63"


def study_group():
    return "sdwivedi63"


def main():
    gtid = 904311589
    np.random.seed(gtid)
    random.seed(gtid)
    symbol = "JPM"
    sv = 100000
    in_sd = dt.datetime(2008, 1, 1)
    in_ed = dt.datetime(2009, 12, 31)
    out_sd = dt.datetime(2010, 1, 1)
    out_ed = dt.datetime(2011, 12, 31)

    charts(symbol=symbol, sd=in_sd, ed=in_ed)
    ms = ManualStrategy(verbose=False, impact=0.005, commission=9.95)
    ms.generate_report_outputs(symbol=symbol, sv=sv)

    sl = StrategyLearner(verbose=False, impact=0.005, commission=9.95)
    sl.add_evidence(symbol=symbol, sd=in_sd, ed=in_ed, sv=sv)
    _ = sl.testPolicy(symbol=symbol, sd=in_sd, ed=in_ed, sv=sv)
    _ = sl.testPolicy(symbol=symbol, sd=out_sd, ed=out_ed, sv=sv)

    run_experiment1(symbol=symbol, sv=sv, commission=9.95, impact=0.005)
    run_experiment2(symbol=symbol, sv=sv, commission=0.0)

if __name__ == "__main__":
    main()