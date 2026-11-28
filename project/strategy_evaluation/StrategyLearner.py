""""""  		  	   		 		  		  		  		    	 		 		   		 		  
"""  		  	   		 		  		  		  		    	 		 		   		 		  
Template for implementing StrategyLearner  (c) 2016 Tucker Balch  		  	   		 		  		  		  		    	 		 		   		 		  
  		  	   		 		  		  		  		    	 		 		   		 		  
Copyright 2018, Georgia Institute of Technology (Georgia Tech)  		  	   		 		  		  		  		    	 		 		   		 		  
Atlanta, Georgia 30332  		  	   		 		  		  		  		    	 		 		   		 		  
All Rights Reserved  		  	   		 		  		  		  		    	 		 		   		 		  
  		  	   		 		  		  		  		    	 		 		   		 		  
Template code for CS 4646/7646  		  	   		 		  		  		  		    	 		 		   		 		  
  		  	   		 		  		  		  		    	 		 		   		 		  
Georgia Tech asserts copyright ownership of this template and all derivative  		  	   		 		  		  		  		    	 		 		   		 		  
works, including solutions to the projects assigned in this course. Students  		  	   		 		  		  		  		    	 		 		   		 		  
and other users of this template code are advised not to share it with others  		  	   		 		  		  		  		    	 		 		   		 		  
or to make it available on publicly viewable websites including repositories  		  	   		 		  		  		  		    	 		 		   		 		  
such as github and gitlab.  This copyright statement should not be removed  		  	   		 		  		  		  		    	 		 		   		 		  
or edited.  		  	   		 		  		  		  		    	 		 		   		 		  
  		  	   		 		  		  		  		    	 		 		   		 		  
We do grant permission to share solutions privately with non-students such  		  	   		 		  		  		  		    	 		 		   		 		  
as potential employers. However, sharing with other current or future  		  	   		 		  		  		  		    	 		 		   		 		  
students of CS 7646 is prohibited and subject to being investigated as a  		  	   		 		  		  		  		    	 		 		   		 		  
GT honor code violation.  		  	   		 		  		  		  		    	 		 		   		 		  
  		  	   		 		  		  		  		    	 		 		   		 		  
-----do not edit anything above this line---  		  	   		 		  		  		  		    	 		 		   		 		  
  		  	   		 		  		  		  		    	 		 		   		 		  
Student Name: Shashank Dwivedi		  	   		 		  		  		  		    	 		 		   		 		  
GT User ID: sdwivedi63 		  	   		 		  		  		  		    	 		 		   		 		  
GT ID: 904311589 		  	   		 		  		  		  		    	 		 		   		 		  
"""  		  	   		 		  		  		  		    	 		 		   		 		  
  		  	   		 		  		  		  		    	 		 		   		 		  
import datetime as dt  		  	   		 		  		  		  		    	 		 		   		 		  
import random  		  	   		 		  		  		  		    	 		 		   		 		  
  		  	   		 		  		  		  		    	 		 		   		 		  
import numpy as np
import pandas as pd
import util as ut
from indicators import get_bbp, get_macd_oscillator, get_rsi
from QLearner import QLearner


def author():
    return "sdwivedi63"


def study_group():
    return "sdwivedi63"


class StrategyLearner(object):
    def __init__(self, verbose=False, impact=0.0, commission=0.0):
        self.verbose = verbose
        self.impact = float(impact)
        self.commission = float(commission)

        self.bbp_bins = 4
        self.rsi_bins = 4
        self.macd_bins = 3
        self.num_pos_states = 3
        self.num_states = self.bbp_bins * self.rsi_bins * self.macd_bins * self.num_pos_states
        self.num_actions = 3

        self.bbp_edges = None
        self.rsi_edges = None
        self.macd_edges = None
        self.learner = None

    def _compute_features(self, symbol, sd, ed, buffer_days=90):
        extended_sd = pd.Timestamp(sd) - pd.Timedelta(days=buffer_days)
        raw = ut.get_data([symbol], pd.date_range(extended_sd, ed))
        full_prices = raw[symbol].ffill().bfill()
        trading_days = raw.loc[pd.Timestamp(sd) : pd.Timestamp(ed)].index

        bbp = get_bbp(full_prices, window=20).reindex(trading_days).fillna(0.0).values
        rsi = get_rsi(full_prices, window=14).reindex(trading_days).fillna(0.0).values
        macd_raw = get_macd_oscillator(full_prices)
        scale = full_prices.rolling(window=50, min_periods=1).mean().replace(0.0, np.nan).ffill().bfill()
        macd = (macd_raw / scale).replace([np.inf, -np.inf], 0.0).fillna(0.0).reindex(trading_days).fillna(0.0).values
        prices = full_prices.reindex(trading_days).ffill().bfill().values

        return trading_days, prices, bbp, rsi, macd

    def _fit_bins(self, bbp, rsi, macd):
        self.bbp_edges = np.percentile(bbp, [25.0, 50.0, 75.0])
        self.rsi_edges = np.percentile(rsi, [25.0, 50.0, 75.0])
        self.macd_edges = np.percentile(macd, [33.33, 66.67])

    def _discretize_val(self, val, edges, num_bins):
        if edges is None or len(edges) == 0:
            return num_bins // 2
        idx = int(np.digitize(val, edges, right=False))
        return max(0, min(num_bins - 1, idx))

    def _encode_state(self, bbp_v, rsi_v, macd_v, pos_unit):
        b_bin = self._discretize_val(bbp_v, self.bbp_edges, self.bbp_bins)
        r_bin = self._discretize_val(rsi_v, self.rsi_edges, self.rsi_bins)
        m_bin = self._discretize_val(macd_v, self.macd_edges, self.macd_bins)
        p_bin = max(0, min(self.num_pos_states - 1, int(pos_unit) + 1))
        return (((b_bin * self.rsi_bins) + r_bin) * self.macd_bins + m_bin) * self.num_pos_states + p_bin

    def _action_to_pos_unit(self, action):
        return int(action) - 1

    def _compute_step_reward(self, pos_unit, delta_units, p_curr, p_next, sv_safe):
        shares_traded = abs(delta_units) * 1000.0
        ret = ((p_next - p_curr) / p_curr) if p_curr != 0.0 else 0.0

        gross_pnl = pos_unit * 1000.0 * p_curr * ret
        impact_cost = shares_traded * p_curr * self.impact
        comm_cost = self.commission if shares_traded > 0.0 else 0.0

        return 100.0 * ((gross_pnl - impact_cost - comm_cost) / sv_safe)

    def add_evidence(
        self,
        symbol="IBM",
        sd=dt.datetime(2008, 1, 1),
        ed=dt.datetime(2009, 1, 1),
        sv=100000,
    ):

        trading_days, prices, bbp, rsi, macd = self._compute_features(symbol, sd, ed)
        if self.verbose:
            print(f"Training StrategyLearner on {symbol} ({len(trading_days)} days)")

        self.learner = QLearner(
            num_states=self.num_states,
            num_actions=self.num_actions,
            alpha=0.3,
            gamma=0.8,
            rar=0.5,
            radr=0.985,
            dyna=0,
            verbose=self.verbose,
        )

        n = len(prices)
        if n < 3:
            self.learner.rar = 0.0
            self.learner.radr = 1.0
            return

        self._fit_bins(bbp, rsi, macd)

        epochs = 160 if self.impact <= 0.01 else 180
        sv_safe = float(sv) if sv and sv > 0 else 10000.0

        for _ in range(epochs):
            pos_unit = 0
            s = self._encode_state(bbp[0], rsi[0], macd[0], pos_unit)
            action = self.learner.querysetstate(s)

            for t in range(n - 2):
                target_pos_unit = self._action_to_pos_unit(action)
                delta_units = target_pos_unit - pos_unit
                pos_unit = target_pos_unit

                reward = self._compute_step_reward(
                    pos_unit=pos_unit,
                    delta_units=delta_units,
                    p_curr=prices[t + 1],
                    p_next=prices[t + 2],
                    sv_safe=sv_safe,
                )

                s_prime = self._encode_state(bbp[t + 1], rsi[t + 1], macd[t + 1], pos_unit)
                action = self.learner.query(s_prime, reward)

        self.learner.rar = 0.0
        self.learner.radr = 1.0

    def testPolicy(
        self,
        symbol="IBM",
        sd=dt.datetime(2009, 1, 1),
        ed=dt.datetime(2010, 1, 1),
        sv=100000,
    ):
        trading_days, prices, bbp, rsi, macd = self._compute_features(symbol, sd, ed)
        trades = pd.DataFrame(data=0.0, index=trading_days, columns=[symbol], dtype=float)
        n = len(trading_days)
        if n == 0 or self.learner is None:
            return trades

        self.learner.rar = 0.0
        self.learner.radr = 1.0

        desired_pos_by_day = np.zeros(n, dtype=float)
        pos_unit = 0

        for t in range(n):
            s = self._encode_state(bbp[t], rsi[t], macd[t], pos_unit)
            action = self.learner.querysetstate(s)
            pos_unit = self._action_to_pos_unit(action)
            desired_pos_by_day[t] = pos_unit * 1000.0

        effective_pos = np.zeros(n, dtype=float)
        if n > 1:
            effective_pos[1:] = desired_pos_by_day[:-1]

        prev_holding = 0.0
        for t in range(n):
            delta = effective_pos[t] - prev_holding
            if prev_holding + delta > 1000.0:
                delta = 1000.0 - prev_holding
            elif prev_holding + delta < -1000.0:
                delta = -1000.0 - prev_holding
            trades.iloc[t,0] = delta
            prev_holding += delta

        if self.verbose:
            print(trades)
        return trades


if __name__ == "__main__":
    print("One does not simply think up a strategy")