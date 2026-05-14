import sys
if hasattr(sys.stdout, 'reconfigure'):
    try: sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception: pass

import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import log_loss, accuracy_score, classification_report
import optuna
import shap
import matplotlib.pyplot as plt
import joblib
import os
import glob
import json
import time

from feature_engineer import compute_features, triple_barrier_label

US_TECH_TICKERS = {'NVDA', 'TSLA', 'PLTR', 'MSTR', 'SPY'}
CRYPTO_TICKERS  = {'BTC-USD', 'ETH-USD', 'SOL-USD', 'BNB-USD', 'AVAX-USD'}


def get_next_run_dir():
    base_dir = 'runs'
    os.makedirs(base_dir, exist_ok=True)
    existing_dirs = glob.glob(os.path.join(base_dir, 'output_*'))
    next_num = max([int(d.split('_')[-1]) for d in existing_dirs], default=-1) + 1
    run_dir = os.path.join(base_dir, f'output_{next_num:04d}')
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


def detect_asset_type(ticker):
    if ticker.upper() in CRYPTO_TICKERS or ticker.endswith('-USD'):
        return 'crypto'
    if ticker.upper() in US_TECH_TICKERS:
        return 'us_stock'
    return 'equity'


def load_benchmark(asset_type):
    if asset_type == 'equity':
        path = 'data/^NSEI.parquet'
    elif asset_type == 'us_stock':
        path = 'data/SPY.parquet'
    elif asset_type == 'crypto':
        path = 'data/BTC-USD.parquet'
    else:
        return None
    return pd.read_parquet(path) if os.path.exists(path) else None


def prepare_data(universe):
    all_X_train, all_y_train = [], []
    all_X_test,  all_y_test  = [], []

    benchmark_cache = {}

    for ticker in universe:
        if not os.path.exists(f'data/{ticker}.parquet'):
            print(f"Skipping {ticker} (no data file)")
            continue

        asset_type = detect_asset_type(ticker)

        if asset_type not in benchmark_cache:
            bm = load_benchmark(asset_type)
            benchmark_cache[asset_type] = bm
        bm = benchmark_cache[asset_type]
        if asset_type == 'crypto' and ticker == 'BTC-USD':
            bm = None

        df = pd.read_parquet(f'data/{ticker}.parquet')
        df = compute_features(df, bm, asset_type=asset_type)
        df = triple_barrier_label(df)
        df = df.dropna()

        drop_cols = ['Open', 'High', 'Low', 'Close', 'Volume', 'label']
        X = df.drop(columns=[c for c in drop_cols if c in df.columns])
        y = df['label'].map({-1: 0, 0: 1, 1: 2})

        split_date = pd.to_datetime('2023-09-01')
        train_mask = X.index < split_date
        test_mask  = X.index >= split_date

        all_X_train.append(X[train_mask])
        all_y_train.append(y[train_mask])
        all_X_test.append(X[test_mask])
        all_y_test.append(y[test_mask])

    if not all_X_train:
        raise ValueError("No data found for the given universe.")

    X_train = pd.concat(all_X_train)
    y_train = pd.concat(all_y_train)
    X_test  = pd.concat(all_X_test)
    y_test  = pd.concat(all_y_test)

    sort_idx = np.argsort(X_train.index)
    X_train = X_train.iloc[sort_idx]
    y_train = y_train.iloc[sort_idx]

    sort_idx = np.argsort(X_test.index)
    X_test = X_test.iloc[sort_idx]
    y_test = y_test.iloc[sort_idx]

    return X_train, y_train, X_test, y_test


def objective(trial, X, y, tscv, weight_map):
    params = {
        'objective':         'multiclass',
        'num_class':         3,
        'metric':            'multi_logloss',
        'verbosity':         -1,
        'boosting_type':     'gbdt',
        'num_leaves':        trial.suggest_int('num_leaves', 30, 200),
        'learning_rate':     trial.suggest_float('learning_rate', 1e-3, 0.1, log=True),
        'feature_fraction':  trial.suggest_float('feature_fraction', 0.5, 1.0),
        'bagging_fraction':  trial.suggest_float('bagging_fraction', 0.5, 1.0),
        'bagging_freq':      trial.suggest_int('bagging_freq', 1, 7),
        'min_child_samples': trial.suggest_int('min_child_samples', 10, 100),
        'lambda_l1':         trial.suggest_float('lambda_l1', 1e-8, 10.0, log=True),
        'lambda_l2':         trial.suggest_float('lambda_l2', 1e-8, 10.0, log=True),
    }

    cv_scores = []

    for train_idx, val_idx in tscv.split(X):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

        train_ds = lgb.Dataset(X_tr, label=y_tr, weight=y_tr.map(weight_map))
        val_ds   = lgb.Dataset(X_val, label=y_val, reference=train_ds, weight=y_val.map(weight_map))

        model = lgb.train(
            params, train_ds,
            num_boost_round=500,
            valid_sets=[val_ds],
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)],
        )
        cv_scores.append(log_loss(y_val, model.predict(X_val)))

    return np.mean(cv_scores)


def train_and_evaluate(run_dir, universe_name, universe):
    print(f"\n{'='*60}")
    print(f"Training universe: {universe_name} — {universe}")
    print(f"{'='*60}")

    X_train, y_train, X_test, y_test = prepare_data(universe)
    print(f"Train: {X_train.shape}  |  Test: {X_test.shape}")

    tscv = TimeSeriesSplit(n_splits=5, gap=5)

    cv_weight_map = {0: 2.0, 1: 1.5, 2: 2.0}

    print("Optuna hyperparameter search (50 trials)...")
    start_time = time.time()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(lambda t: objective(t, X_train, y_train, tscv, cv_weight_map), n_trials=50)

    elapsed = time.time() - start_time
    print(f"Tuning done in {elapsed:.1f}s. Best params: {study.best_params}")

    best_params = {
        **study.best_params,
        'objective': 'multiclass',
        'num_class': 3,
        'metric':    'multi_logloss',
        'verbosity': -1,
    }

    best_lr      = best_params['learning_rate']
    final_rounds = max(600, min(3000, int(13.0 / best_lr)))
    weight_map   = cv_weight_map
    print(f"Retraining on full training set ({final_rounds} rounds, LR={best_lr:.4f}, no early stop)...")
    train_ds = lgb.Dataset(X_train, label=y_train, weight=y_train.map(weight_map))

    model = lgb.train(
        best_params, train_ds,
        num_boost_round=final_rounds,
        callbacks=[lgb.log_evaluation(-1)],
    )

    preds_proba = model.predict(X_test)
    preds       = np.argmax(preds_proba, axis=1)

    print("\nTest Set Evaluation:")
    print(classification_report(y_test, preds, target_names=['Sell(0)', 'Hold(1)', 'Buy(2)']))

    from scipy.stats import spearmanr
    y_dir  = y_test.map({0: -1, 1: 0, 2: 1})
    p_dir  = preds_proba[:, 2] - preds_proba[:, 0]
    ic, pv = spearmanr(p_dir, y_dir)
    print(f"Information Coefficient (IC): {ic:.4f}  (p={pv:.4f})")

    types = [detect_asset_type(t) for t in universe]
    primary_asset_type = max(set(types), key=types.count)

    joblib.dump(model, os.path.join(run_dir, 'lgbm_model.pkl'))

    with open(os.path.join(run_dir, 'features.json'), 'w') as f:
        json.dump(list(X_train.columns), f)

    config = {
        'universe_name':  universe_name,
        'universe':       universe,
        'asset_type':     primary_asset_type,
        'params':         best_params,
        'training_time':  elapsed,
        'test_accuracy':  float(accuracy_score(y_test, preds)),
        'ic':             float(ic),
    }
    with open(os.path.join(run_dir, 'run_config.json'), 'w') as f:
        json.dump(config, f, indent=4)

    print("Running SHAP analysis...")
    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values[:, :, 2], X_test, max_display=20, show=False)
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, 'shap_buy_signals.png'))
    plt.close()

    print(f"Artifacts saved -> {run_dir}")
    return run_dir


if __name__ == '__main__':
    from logger import TeeLogger

    universes = {
        'Crypto':   ['BTC-USD', 'ETH-USD', 'SOL-USD', 'BNB-USD'],
        'US_Tech':  ['NVDA', 'TSLA', 'PLTR', 'MSTR'],
        'Indian_High_Alpha': ['IRCTC.NS', 'SUZLON.NS', 'IRFC.NS', 'TATAPOWER.NS',
                              'ADANIGREEN.NS', 'YESBANK.NS', 'IDEA.NS'],
    }

    target = sys.argv[1] if len(sys.argv) > 1 else 'Crypto'

    if target == '--all':
        for name in ['Crypto', 'US_Tech']:
            run_dir = get_next_run_dir()
            logger  = TeeLogger(os.path.join(run_dir, 'training.log'))
            try:
                train_and_evaluate(run_dir, name, universes[name])
            finally:
                logger.close()
    elif target in universes:
        run_dir = get_next_run_dir()
        logger  = TeeLogger(os.path.join(run_dir, 'training.log'))
        try:
            train_and_evaluate(run_dir, target, universes[target])
        finally:
            logger.close()
    else:
        print(f"Unknown universe: {target}. Options: {list(universes.keys())} or --all")
