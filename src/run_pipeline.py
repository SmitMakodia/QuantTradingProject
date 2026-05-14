import os
import sys
import json
import glob
import time

from logger import TeeLogger

UNIVERSES = {
    'Crypto':  ['BTC-USD', 'ETH-USD', 'SOL-USD', 'BNB-USD'],
    'US_Tech': ['NVDA', 'TSLA', 'PLTR', 'MSTR'],
}


def get_next_run_dir():
    base_dir = 'runs'
    os.makedirs(base_dir, exist_ok=True)
    existing = glob.glob(os.path.join(base_dir, 'output_*'))
    next_num = max([int(d.split('_')[-1]) for d in existing], default=-1) + 1
    run_dir  = os.path.join(base_dir, f'output_{next_num:04d}')
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


def get_latest_run_dir():
    existing = glob.glob(os.path.join('runs', 'output_*'))
    if not existing:
        raise ValueError("No existing run dirs found.")
    nums = [int(d.split('_')[-1]) for d in existing]
    return os.path.join('runs', f'output_{max(nums):04d}')


def run_training(universe_name, universe, run_dir):
    from train_model import train_and_evaluate
    print(f"\n{'='*60}")
    print(f"  TRAINING: {universe_name}")
    print(f"  Output  : {run_dir}")
    print(f"{'='*60}")
    logger = TeeLogger(os.path.join(run_dir, 'training.log'))
    try:
        train_and_evaluate(run_dir, universe_name, universe)
    finally:
        logger.close()


def run_backtest(run_dir):
    from backtest_engine import run_backtest as _run_backtest
    print(f"\n{'='*60}")
    print(f"  BACKTEST: {run_dir}")
    print(f"{'='*60}")
    logger = TeeLogger(os.path.join(run_dir, 'backtest.log'))
    try:
        return _run_backtest(run_dir)
    finally:
        logger.close()


def print_summary(results):
    print("\n" + "="*70)
    print("  COMBINED PIPELINE SUMMARY")
    print("="*70)
    header = f"{'Metric':<22} {'Crypto':>16} {'US Stocks':>16}"
    print(header)
    print("-" * 56)

    keys = [
        ('net_pnl_pct',   'Return (%)',    '{:.2f}%'),
        ('net_pnl',       'Net P&L (Rs.)', 'Rs.{:,.0f}'),
        ('win_rate',      'Win Rate',      '{:.1f}%'),
        ('profit_factor', 'Profit Factor', '{:.2f}'),
        ('max_dd',        'Max Drawdown',  '{:.2f}%'),
        ('sharpe',        'Sharpe Ratio',  '{:.2f}'),
        ('total_trades',  'Total Trades',  '{:.0f}'),
    ]

    crypto_r = results.get('Crypto', {})
    us_r     = results.get('US_Tech', {})

    for key, label, fmt in keys:
        c_val = crypto_r.get(key, float('nan'))
        u_val = us_r.get(key, float('nan'))
        try:
            c_str = fmt.format(c_val)
        except Exception:
            c_str = 'N/A'
        try:
            u_str = fmt.format(u_val)
        except Exception:
            u_str = 'N/A'
        print(f"{label:<22} {c_str:>16} {u_str:>16}")

    print("="*70)


def main():
    skip_training = '--skip-training' in sys.argv

    run_dirs = {}
    results  = {}

    t_total = time.time()

    combined_index = {}
    combined_path = os.path.join('runs', 'combined_latest.json')
    if os.path.exists(combined_path):
        with open(combined_path) as f:
            combined_index = json.load(f)

    for name, universe in UNIVERSES.items():
        if skip_training:
            key_map = {'Crypto': 'crypto_run', 'US_Tech': 'us_run'}
            pinned  = combined_index.get(key_map.get(name, ''), '')
            if pinned and os.path.exists(os.path.join(pinned, 'run_config.json')):
                matched = pinned
            else:
                dirs = sorted(glob.glob(os.path.join('runs', 'output_*')), reverse=True)
                matched = None
                for d in dirs:
                    try:
                        with open(os.path.join(d, 'run_config.json')) as f:
                            cfg = json.load(f)
                        if cfg.get('universe_name') == name:
                            matched = d
                            break
                    except Exception:
                        continue
            if not matched:
                print(f"[WARN] No existing run found for {name}, skipping.")
                continue
            run_dirs[name] = matched
            print(f"Using existing run for {name}: {matched}")
        else:
            run_dir = get_next_run_dir()
            run_dirs[name] = run_dir
            run_training(name, universe, run_dir)

        stats = run_backtest(run_dirs[name])
        if stats:
            results[name] = stats

    combined = {
        'crypto_run': run_dirs.get('Crypto', ''),
        'us_run':     run_dirs.get('US_Tech', ''),
        'timestamp':  time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    with open(combined_path, 'w') as f:
        json.dump(combined, f, indent=4)
    print(f"\nCombined index saved -> {combined_path}")

    print_summary(results)

    elapsed = time.time() - t_total
    print(f"\nTotal pipeline time: {elapsed/60:.1f} minutes")
    print("\nOpen the unified dashboard:")
    print("  python src/app.py")
    print("  -> http://127.0.0.1:8050  (switch to 'Combined' mode)")


if __name__ == '__main__':
    main()
