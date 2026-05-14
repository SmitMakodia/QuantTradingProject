import sys
if hasattr(sys.stdout, 'reconfigure'):
    try: sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception: pass

import pandas as pd
import numpy as np
import backtrader as bt
import joblib
import os
import glob
import json
from collections import deque

from feature_engineer import compute_features
from train_model import detect_asset_type, load_benchmark

INITIAL_CAPITAL = 100_000_00


def get_latest_run_dir():
    base_dir = 'runs'
    existing_dirs = glob.glob(os.path.join(base_dir, 'output_*'))
    if not existing_dirs:
        raise ValueError("No run directories found.")
    nums = [int(d.split('_')[-1]) for d in existing_dirs]
    return os.path.join(base_dir, f'output_{max(nums):04d}')


class CryptoCommissionScheme(bt.CommInfoBase):
    params = dict(commission=0.001, stocklike=True, commtype=bt.CommInfoBase.COMM_PERC)


class USStockCommissionScheme(bt.CommInfoBase):
    params = dict(commission=0.0002, stocklike=True, commtype=bt.CommInfoBase.COMM_PERC)


class MultiAssetDynamicStrategy(bt.Strategy):
    params = dict(
        buy_threshold=0.55,
        sell_threshold=0.65,
        max_positions=4,
        stop_loss_atr_mult=2.0,
        take_profit_atr_mult=4.0,
        max_position_pct=0.25,
        circuit_breaker_dd=0.20,
        cb_window=60,
    )

    def __init__(self):
        self.orders        = {}
        self.stop_prices   = {}
        self.tp_prices     = {}
        self.atrs          = {data: bt.indicators.ATR(data, period=14) for data in self.datas}
        self.stock_profits = {data._name: 0.0 for data in self.datas}
        self._value_window = deque(maxlen=self.p.cb_window)

    def notify_trade(self, trade):
        if trade.isclosed:
            self.stock_profits[trade.data._name] += trade.pnlcomm

    def _manage_open_position(self, data, sell_conf, dt):
        name = data._name
        if name in self.stop_prices:
            price = data.close[0]
            if price <= self.stop_prices[name]:
                self.close(data=data)
                self.stop_prices.pop(name, None)
                self.tp_prices.pop(name, None)
                return True
            if price >= self.tp_prices[name]:
                self.close(data=data)
                self.stop_prices.pop(name, None)
                self.tp_prices.pop(name, None)
                return True
            new_stop = price - self.atrs[data][0] * self.p.stop_loss_atr_mult
            if new_stop > self.stop_prices[name]:
                self.stop_prices[name] = new_stop

        if sell_conf >= self.p.sell_threshold:
            self.close(data=data)
            self.stop_prices.pop(name, None)
            self.tp_prices.pop(name, None)
            return True
        return False

    def next(self):
        portfolio_value = self.broker.getvalue()
        self._value_window.append(portfolio_value)

        dt = self.datetime.date()

        rolling_peak = max(self._value_window)
        current_dd   = (rolling_peak - portfolio_value) / rolling_peak
        circuit_open = current_dd > self.p.circuit_breaker_dd

        open_positions = sum(1 for d in self.datas if self.getposition(d).size > 0)
        slots_left     = self.p.max_positions - open_positions
        available_cash = self.broker.getcash()

        buy_candidates = []

        for data in self.datas:
            if dt not in self.model_signals[data._name]:
                continue

            signal    = self.model_signals[data._name][dt]
            buy_conf  = signal['buy_conf']
            sell_conf = signal['sell_conf']
            above_200 = signal.get('above_200sma', 1)
            pos       = self.getposition(data)

            if pos.size > 0:
                self._manage_open_position(data, sell_conf, dt)
                continue

            if circuit_open:
                continue

            if buy_conf >= self.p.buy_threshold and not above_200:
                continue

            if buy_conf >= self.p.buy_threshold:
                buy_candidates.append((buy_conf, data))

        if slots_left > 0 and buy_candidates and not circuit_open:
            buy_candidates.sort(key=lambda x: x[0], reverse=True)
            chosen = buy_candidates[:slots_left]

            weights = []
            for conf, data in chosen:
                prof         = max(0, self.stock_profits[data._name])
                profit_scale = 1.0 + prof / 50000.0
                conf_scale   = 0.5 + 0.5 * (conf - self.p.buy_threshold) / max(1.0 - self.p.buy_threshold, 1e-6)
                conf_scale   = min(1.0, max(0.3, conf_scale))
                weights.append(profit_scale * conf_scale)
            total_weight = sum(weights)

            for i, (conf, data) in enumerate(chosen):
                raw_alloc  = available_cash * (weights[i] / total_weight)
                max_alloc  = portfolio_value * self.p.max_position_pct
                alloc_cash = min(raw_alloc, max_alloc)

                size = (alloc_cash * 0.95) / data.close[0]
                if size > 0:
                    self.buy(data=data, size=size)
                    atr_val = self.atrs[data][0]
                    self.stop_prices[data._name] = data.close[0] - atr_val * self.p.stop_loss_atr_mult
                    self.tp_prices[data._name]   = data.close[0] + atr_val * self.p.take_profit_atr_mult
                    available_cash -= alloc_cash


def run_backtest(run_dir):
    print(f"Loading model from {run_dir}")

    model = joblib.load(os.path.join(run_dir, 'lgbm_model.pkl'))
    with open(os.path.join(run_dir, 'run_config.json'), 'r') as f:
        config = json.load(f)
    with open(os.path.join(run_dir, 'features.json'), 'r') as f:
        feature_cols = json.load(f)

    universe      = config.get('universe', ['BTC-USD', 'ETH-USD', 'SOL-USD', 'BNB-USD'])
    universe_name = config.get('universe_name', 'Unknown')
    asset_type    = config.get('asset_type', 'equity')

    cerebro = bt.Cerebro()
    cerebro.broker.setcash(INITIAL_CAPITAL)

    if asset_type == 'crypto':
        cerebro.broker.addcommissioninfo(CryptoCommissionScheme())
        cerebro.broker.set_slippage_perc(0.001)
        print("Fee scheme: Crypto (0.10% commission + 0.10% slippage per fill)")
    else:
        cerebro.broker.addcommissioninfo(USStockCommissionScheme())
        cerebro.broker.set_slippage_perc(0.0005)
        print("Fee scheme: US Stocks (0.02% commission + 0.05% slippage per fill)")

    signal_dict_all = {}
    test_start = pd.to_datetime('2023-09-01')
    test_end   = None

    benchmark_cache = {}

    for ticker in universe:
        if not os.path.exists(f'data/{ticker}.parquet'):
            continue
        df_full = pd.read_parquet(f'data/{ticker}.parquet')
        if df_full.empty:
            continue

        t_asset_type = detect_asset_type(ticker)
        if t_asset_type not in benchmark_cache:
            bm = load_benchmark(t_asset_type)
            benchmark_cache[t_asset_type] = bm
        bm = benchmark_cache[t_asset_type]
        if t_asset_type == 'crypto' and ticker == 'BTC-USD':
            bm = None

        df_feat = compute_features(df_full, bm, asset_type=t_asset_type)
        df_full = df_full.loc[df_feat.index]

        df_test      = df_full.loc[test_start:]
        df_feat_test = df_feat.loc[test_start:]
        if df_test.empty:
            continue

        if test_end is None or df_test.index[-1] > test_end:
            test_end = df_test.index[-1]

        available = [c for c in feature_cols if c in df_feat_test.columns]
        X_test = df_feat_test[available]
        if X_test.empty or len(available) != len(feature_cols):
            print(f"  [WARN] Feature mismatch for {ticker}: expected {len(feature_cols)}, got {len(available)}")
            continue

        probs = model.predict(X_test)

        above_200_series = df_feat_test['above_200sma'] if 'above_200sma' in df_feat_test.columns else None
        sig_dict = {}
        for idx, (dt, p) in enumerate(zip(df_test.index, probs)):
            sig_dict[dt.date()] = {
                'buy_conf':    float(p[2]),
                'sell_conf':   float(p[0]),
                'above_200sma': int(above_200_series.iloc[idx]) if above_200_series is not None else 1,
            }
        signal_dict_all[ticker] = sig_dict

        data_feed = bt.feeds.PandasData(dataname=df_test, name=ticker)
        cerebro.adddata(data_feed)

    if not signal_dict_all:
        print("No valid test data found.")
        return

    print(f"Test period: {test_start.date()} -> {test_end.date()}")
    MultiAssetDynamicStrategy.model_signals = signal_dict_all
    cerebro.addstrategy(MultiAssetDynamicStrategy)

    cerebro.addanalyzer(bt.analyzers.SharpeRatio,  _name='sharpe', riskfreerate=0.065, annualize=True)
    cerebro.addanalyzer(bt.analyzers.DrawDown,     _name='drawdown')
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name='trades')
    cerebro.addanalyzer(bt.analyzers.PyFolio,      _name='pyfolio')

    print(f"Running Rs.1 Crore simulation for {universe_name}...")
    results = cerebro.run()
    strat   = results[0]

    end_val = cerebro.broker.getvalue()
    pnl     = end_val - INITIAL_CAPITAL
    pnl_pct = (pnl / INITIAL_CAPITAL) * 100

    trades     = strat.analyzers.trades.get_analysis()
    total_tr   = trades.get('total', {}).get('closed', 0)
    won        = trades.get('won', {}).get('total', 0)
    win_rate   = (won / total_tr * 100) if total_tr > 0 else 0
    gross_win  = trades.get('won',  {}).get('pnl', {}).get('total', 0)
    gross_loss = abs(trades.get('lost', {}).get('pnl', {}).get('total', 0))
    profit_factor = (gross_win / gross_loss) if gross_loss > 0 else float('inf')

    dd     = strat.analyzers.drawdown.get_analysis()['max']['drawdown']
    sharpe = strat.analyzers.sharpe.get_analysis().get('sharperatio', 0) or 0

    print("\n" + "="*50)
    print(f"RESULTS — {universe_name}")
    print("="*50)
    print(f"Start Capital : Rs.{INITIAL_CAPITAL:,.0f}")
    print(f"End Capital   : Rs.{end_val:,.2f}")
    print(f"Net PnL       : Rs.{pnl:,.2f} ({pnl_pct:.2f}%)")
    print(f"Total Trades  : {total_tr}")
    print(f"Win Rate      : {win_rate:.1f}%")
    print(f"Profit Factor : {profit_factor:.2f}")
    print(f"Max Drawdown  : {dd:.2f}%")
    print(f"Sharpe Ratio  : {sharpe:.2f}")

    returns, positions, transactions, gross_lev = strat.analyzers.pyfolio.get_pf_items()
    transactions.to_csv(os.path.join(run_dir, 'transactions.csv'))

    portfolio_history = pd.DataFrame({'value': (1 + returns).cumprod() * INITIAL_CAPITAL})
    portfolio_history.to_csv(os.path.join(run_dir, 'portfolio_history.csv'))

    results_dict = {
        'universe_name': universe_name,
        'asset_type':    asset_type,
        'net_pnl':       pnl,
        'net_pnl_pct':   pnl_pct,
        'total_trades':  total_tr,
        'win_rate':      win_rate,
        'profit_factor': profit_factor,
        'max_dd':        dd,
        'sharpe':        sharpe,
        'best_threshold': 0.60,
        'start_date':    str(test_start.date()),
        'end_date':      str(test_end.date()),
    }
    with open(os.path.join(run_dir, 'backtest_stats.json'), 'w') as f:
        json.dump(results_dict, f, indent=4)

    print(f"Results saved -> {run_dir}")
    return results_dict


if __name__ == '__main__':
    from logger import TeeLogger
    run_dir = get_latest_run_dir()
    logger  = TeeLogger(os.path.join(run_dir, 'backtest.log'))
    try:
        run_backtest(run_dir)
    finally:
        logger.close()
