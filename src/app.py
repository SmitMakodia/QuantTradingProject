import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import dash
from dash import dcc, html, Input, Output, State
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
import glob
import json
import joblib
import logging
import traceback

logging.basicConfig(
    filename='dashboard.log', level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
)

from feature_engineer import compute_features
from train_model import detect_asset_type, load_benchmark

CRYPTO_CLR = '#06b6d4'
US_CLR     = '#f59e0b'
POS_CLR    = '#10b981'
NEG_CLR    = '#ef4444'
NEU_CLR    = '#818cf8'
TEXT_CLR   = '#e2e8f0'
MUTED_CLR  = '#475569'
BG_CARD    = '#0b1526'
BG_PAGE    = '#060a14'
BORDER     = 'rgba(14,165,233,0.15)'

_CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

*, *::before, *::after { box-sizing: border-box; }

body {
    background: #060a14 !important;
    color: #e2e8f0 !important;
    font-family: 'Inter', system-ui, sans-serif !important;
    margin: 0;
    padding: 0;
}

::-webkit-scrollbar { width: 5px; height: 5px; background: #0a0f1e; }
::-webkit-scrollbar-thumb { background: #1e3558; border-radius: 3px; }

.ae-header {
    background: linear-gradient(135deg, #050d20 0%, #0a1535 60%, #07101e 100%);
    border-bottom: 1px solid rgba(14,165,233,0.18);
    padding: 22px 36px 18px;
}

.ae-brand-row { display: flex; align-items: center; gap: 14px; }

.ae-brand-icon {
    width: 38px; height: 38px;
    background: linear-gradient(135deg, #0ea5e9, #6366f1);
    border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    font-size: 18px; font-weight: 700; color: white;
    flex-shrink: 0;
}

.ae-brand {
    font-size: 26px;
    font-weight: 700;
    background: linear-gradient(90deg, #38bdf8 0%, #818cf8 50%, #a78bfa 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    letter-spacing: -0.5px;
    line-height: 1;
}

.ae-tagline {
    font-size: 11px;
    color: #64748b;
    letter-spacing: 2.5px;
    text-transform: uppercase;
    margin-top: 3px;
}

.ae-body { padding: 28px 36px; }

.ae-section-label {
    font-size: 10px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 2px;
    color: #94a3b8;
    margin-bottom: 14px;
}

.ae-control-bar {
    background: linear-gradient(135deg, #0b1526 0%, #0d1830 100%);
    border: 1px solid rgba(14,165,233,0.12);
    border-radius: 14px;
    padding: 18px 22px;
    margin-bottom: 24px;
}

.ae-mode-group { display: flex; gap: 8px; align-items: center; }

.ae-mode-btn {
    background: transparent;
    border: 1px solid #1e3558;
    color: #e2e8f0;
    border-radius: 8px;
    font-size: 12px;
    font-weight: 500;
    padding: 7px 18px;
    cursor: pointer;
    transition: all 0.15s ease;
    letter-spacing: 0.3px;
}

.ae-mode-btn:hover {
    background: rgba(14,165,233,0.08);
    border-color: rgba(14,165,233,0.4);
    color: #ffffff;
}

.ae-mode-btn.ae-active {
    background: rgba(14,165,233,0.12);
    border-color: #0ea5e9;
    color: #38bdf8;
    box-shadow: 0 0 12px rgba(14,165,233,0.15);
}

.ae-kpi {
    background: linear-gradient(135deg, #0b1526 0%, #0e1c38 100%);
    border: 1px solid rgba(14,165,233,0.14);
    border-radius: 12px;
    padding: 18px 20px;
    transition: transform 0.15s ease, box-shadow 0.15s ease, border-color 0.15s ease;
    height: 100%;
    position: relative;
    overflow: hidden;
}

.ae-kpi::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, rgba(14,165,233,0.4), transparent);
}

.ae-kpi:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 32px rgba(14,165,233,0.1);
    border-color: rgba(14,165,233,0.28);
}

.ae-kpi-label {
    font-size: 10px;
    font-weight: 600;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 1.8px;
    margin-bottom: 10px;
}

.ae-kpi-value {
    font-size: 22px;
    font-weight: 700;
    line-height: 1;
    margin-bottom: 4px;
}

.ae-kpi-sub { font-size: 11px; color: #94a3b8; margin-top: 4px; }

.ae-card {
    background: linear-gradient(135deg, #0b1526 0%, #0a1220 100%);
    border: 1px solid rgba(14,165,233,0.12);
    border-radius: 14px;
    overflow: hidden;
}

.ae-card-header {
    background: rgba(14,165,233,0.04);
    border-bottom: 1px solid rgba(14,165,233,0.1);
    padding: 13px 20px;
    font-size: 11px;
    font-weight: 600;
    color: #94a3b8;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}

.ae-compare-table {
    width: 100%;
    border-collapse: separate;
    border-spacing: 0;
}

.ae-compare-table th {
    padding: 12px 20px;
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    color: #94a3b8;
    border-bottom: 1px solid rgba(14,165,233,0.12);
    text-align: left;
}

.ae-compare-table th:nth-child(2) { color: #06b6d4; text-align: right; }
.ae-compare-table th:nth-child(3) { color: #f59e0b; text-align: right; }

.ae-compare-table td {
    padding: 11px 20px;
    border-bottom: 1px solid rgba(255,255,255,0.03);
    font-size: 13px;
    vertical-align: middle;
}

.ae-compare-table td:first-child {
    font-size: 10px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    color: #94a3b8;
}

.ae-compare-table td:nth-child(2),
.ae-compare-table td:nth-child(3) { text-align: right; font-weight: 600; }

.ae-compare-table tr:hover td { background: rgba(14,165,233,0.03); }

.ae-compare-table tr:last-child td { border-bottom: none; }

.nav-tabs { border-bottom: 1px solid rgba(14,165,233,0.12) !important; }
.nav-tabs .nav-link {
    color: #e2e8f0 !important;
    border: none !important;
    padding: 10px 22px !important;
    font-size: 12px !important;
    font-weight: 500 !important;
    letter-spacing: 0.5px !important;
    border-radius: 0 !important;
}
.nav-tabs .nav-link.active {
    color: #38bdf8 !important;
    border-bottom: 2px solid #0ea5e9 !important;
    background: transparent !important;
    box-shadow: 0 -2px 8px rgba(14,165,233,0.1) inset;
}
.nav-tabs .nav-link:hover { color: #ffffff !important; }

.tab-content { padding-top: 20px; }

.Select-control,
.dash-dropdown .Select-control {
    background-color: #0b1526 !important;
    border-color: #1e3558 !important;
    color: #e2e8f0 !important;
}
.Select-menu-outer,
.dash-dropdown .Select-menu-outer {
    background: #0b1526 !important;
    border-color: #1e3558 !important;
    z-index: 9999 !important;
}
.Select-option,
.dash-dropdown .Select-option {
    background: #0b1526 !important;
    color: #e2e8f0 !important;
}
.Select-option:hover,
.Select-option.is-focused,
.dash-dropdown .Select-option:hover,
.dash-dropdown .Select-option.is-focused {
    background: #1e3558 !important;
    color: #ffffff !important;
}
.Select-option.is-selected,
.dash-dropdown .Select-option.is-selected {
    background: rgba(14,165,233,0.15) !important;
    color: #38bdf8 !important;
}
.Select-value-label,
.dash-dropdown .Select-value-label {
    color: #e2e8f0 !important;
}
.Select-placeholder,
.dash-dropdown .Select-placeholder {
    color: #475569 !important;
}
.Select-input input,
.dash-dropdown .Select-input input {
    color: #e2e8f0 !important;
    background: transparent !important;
}
.Select-arrow { border-top-color: #64748b !important; }
.VirtualizedSelectOption { background: #0b1526 !important; color: #e2e8f0 !important; }

.ae-dot-live {
    display: inline-block;
    width: 7px; height: 7px;
    border-radius: 50%;
    background: #10b981;
    box-shadow: 0 0 6px #10b981;
    margin-right: 6px;
    animation: pulse-dot 2s ease-in-out infinite;
}

@keyframes pulse-dot {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.6; transform: scale(0.85); }
}

.ae-badge {
    display: inline-flex; align-items: center;
    background: rgba(16,185,129,0.1);
    border: 1px solid rgba(16,185,129,0.25);
    border-radius: 20px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 500;
    color: #34d399;
    letter-spacing: 0.3px;
}
"""

_INDEX_STRING = '''<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <style>''' + _CUSTOM_CSS + '''</style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>'''


def get_run_dirs():
    dirs = glob.glob(os.path.join('runs', 'output_*'))
    return sorted(dirs, reverse=True)


def _run_label(d):
    try:
        with open(os.path.join(d, 'run_config.json')) as f:
            cfg = json.load(f)
        name = cfg.get('universe_name', os.path.basename(d))
        return f"{os.path.basename(d)}  [{name}]"
    except Exception:
        return os.path.basename(d)


def _get_universe_name(d):
    try:
        with open(os.path.join(d, 'run_config.json')) as f:
            return json.load(f).get('universe_name', '')
    except Exception:
        return ''


def load_run_data(run_dir):
    try:
        with open(os.path.join(run_dir, 'run_config.json'))   as f: config         = json.load(f)
        with open(os.path.join(run_dir, 'backtest_stats.json')) as f: stats         = json.load(f)
        with open(os.path.join(run_dir, 'features.json'))     as f: model_features = json.load(f)

        model = joblib.load(os.path.join(run_dir, 'lgbm_model.pkl'))

        portfolio_file    = os.path.join(run_dir, 'portfolio_history.csv')
        portfolio_history = (
            pd.read_csv(portfolio_file, index_col=0, parse_dates=True)
            if os.path.exists(portfolio_file) else None
        )

        universe   = config.get('universe', [])
        asset_type = config.get('asset_type', 'equity')
        test_start = pd.to_datetime(stats.get('start_date', '2023-09-01'))

        benchmark_cache = {}
        stock_data      = {}

        for ticker in universe:
            ticker_file = f'data/{ticker}.parquet'
            if not os.path.exists(ticker_file):
                continue
            df_full = pd.read_parquet(ticker_file)
            if df_full.empty:
                continue

            t_type = detect_asset_type(ticker)
            if t_type not in benchmark_cache:
                benchmark_cache[t_type] = load_benchmark(t_type)
            bm = benchmark_cache[t_type]
            if t_type == 'crypto' and ticker == 'BTC-USD':
                bm = None

            df_feat = compute_features(df_full, bm, asset_type=t_type)
            df_full = df_full.loc[df_feat.index]

            df_test      = df_full.loc[test_start:]
            df_feat_test = df_feat.loc[test_start:]
            if df_feat_test.empty:
                continue

            missing = set(model_features) - set(df_feat_test.columns)
            for c in missing:
                df_feat_test[c] = 0
            try:
                X_test = df_feat_test[model_features]
            except KeyError as e:
                logging.error(f"Feature mismatch {ticker}: {e}")
                continue

            try:
                probs = model.predict(X_test)
            except Exception as e:
                logging.error(f"Prediction failed {ticker}: {e}")
                continue

            df_test = df_test.copy()
            df_test['buy_conf']  = probs[:, 2]
            df_test['sell_conf'] = probs[:, 0]
            threshold = stats.get('best_threshold', 0.55)
            df_test['signal'] = 0
            df_test.loc[df_test['buy_conf']  > threshold,      'signal'] =  1
            df_test.loc[df_test['sell_conf'] > (threshold + 0.1), 'signal'] = -1

            stock_data[ticker] = df_test

        return stock_data, stats, config, portfolio_history, None

    except Exception:
        return None, None, None, None, traceback.format_exc()


def build_asset_chart(ticker, df, accent_color):
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True,
        row_heights=[0.58, 0.20, 0.22],
        vertical_spacing=0.025,
    )

    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'],
        name='Price',
        increasing_line_color=POS_CLR,  increasing_fillcolor='rgba(16,185,129,0.7)',
        decreasing_line_color=NEG_CLR,  decreasing_fillcolor='rgba(239,68,68,0.7)',
    ), row=1, col=1)

    ma_20 = df['Close'].rolling(20).mean()
    ma_50 = df['Close'].rolling(50).mean()
    fig.add_trace(go.Scatter(
        x=df.index, y=ma_20, mode='lines',
        line=dict(color='rgba(99,102,241,0.7)', width=1, dash='dot'),
        name='SMA 20', hoverinfo='skip',
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=df.index, y=ma_50, mode='lines',
        line=dict(color='rgba(245,158,11,0.6)', width=1, dash='dash'),
        name='SMA 50', hoverinfo='skip',
    ), row=1, col=1)

    buys  = df[df['signal'] ==  1]
    sells = df[df['signal'] == -1]
    if not buys.empty:
        fig.add_trace(go.Scatter(
            x=buys.index, y=buys['Low'] * 0.975,
            mode='markers',
            marker=dict(symbol='triangle-up', size=11, color=POS_CLR,
                        line=dict(width=1.5, color='#064e3b')),
            name='Buy Signal',
        ), row=1, col=1)
    if not sells.empty:
        fig.add_trace(go.Scatter(
            x=sells.index, y=sells['High'] * 1.025,
            mode='markers',
            marker=dict(symbol='triangle-down', size=11, color=NEG_CLR,
                        line=dict(width=1.5, color='#7f1d1d')),
            name='Sell Signal',
        ), row=1, col=1)

    vol_colors = [POS_CLR if c >= o else NEG_CLR
                  for c, o in zip(df['Close'], df['Open'])]
    fig.add_trace(go.Bar(
        x=df.index, y=df['Volume'],
        marker_color=[c.replace(')', ',0.55)').replace('rgb', 'rgba') if 'rgb' in c else c for c in vol_colors],
        name='Volume', showlegend=False,
    ), row=2, col=1)

    fig.add_trace(go.Scatter(
        x=df.index, y=df['buy_conf'],
        mode='lines',
        line=dict(color=accent_color, width=1.5),
        fill='tozeroy',
        fillcolor=f'rgba({",".join(str(int(x*255)) for x in _hex_rgb(accent_color))},0.08)',
        name='Buy Confidence',
    ), row=3, col=1)
    fig.add_hline(
        y=0.55, line_dash='dot', line_color='rgba(255,255,255,0.2)',
        annotation_text='0.55', annotation_position='left',
        annotation_font_color='rgba(255,255,255,0.35)',
        annotation_font_size=9,
        row=3, col=1,
    )

    fig.update_layout(
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(6,10,20,0.6)',
        xaxis_rangeslider_visible=False,
        margin=dict(l=10, r=10, t=10, b=10),
        dragmode='pan',
        hovermode='x unified',
        height=560,
        legend=dict(
            x=0.01, y=0.99,
            bgcolor='rgba(11,21,38,0.8)',
            bordercolor='rgba(14,165,233,0.2)',
            borderwidth=1,
            font=dict(size=11, color='#64748b'),
        ),
        font=dict(family='Inter, system-ui', color='#64748b', size=11),
    )
    fig.update_xaxes(
        showgrid=True, gridcolor='rgba(255,255,255,0.03)',
        zeroline=False, showspikes=True, spikecolor='rgba(14,165,233,0.4)',
        spikethickness=1,
    )
    fig.update_yaxes(
        showgrid=True, gridcolor='rgba(255,255,255,0.04)',
        zeroline=False,
    )
    return fig


def build_portfolio_figure(portfolio_history, label='Portfolio', color=POS_CLR):
    fig = go.Figure()
    if portfolio_history is not None and not portfolio_history.empty:
        rgb = _hex_rgb(color)
        fig.add_trace(go.Scatter(
            x=portfolio_history.index,
            y=portfolio_history['value'],
            mode='lines',
            line=dict(color=color, width=2.5),
            fill='tozeroy',
            fillcolor=f'rgba({rgb[0]},{rgb[1]},{rgb[2]},0.06)',
            name=label,
            hovertemplate='%{x|%b %d, %Y}<br>Rs.%{y:,.0f}<extra></extra>',
        ))

    fig.add_hline(
        y=10_000_000,
        line=dict(color='rgba(100,116,139,0.5)', width=1, dash='dot'),
        annotation_text='Rs.1 Cr  baseline',
        annotation_position='right',
        annotation_font=dict(size=10, color='#334155'),
    )
    fig.update_layout(
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(6,10,20,0.6)',
        margin=dict(l=10, r=10, t=10, b=10),
        hovermode='x unified',
        xaxis=dict(showgrid=False, showspikes=True, spikecolor='rgba(14,165,233,0.3)'),
        yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.04)', zeroline=False),
        font=dict(family='Inter, system-ui', color='#64748b', size=11),
        legend=dict(
            x=0.01, y=0.99,
            bgcolor='rgba(11,21,38,0.8)',
            bordercolor='rgba(14,165,233,0.2)',
            borderwidth=1,
        ),
    )
    return fig


def _hex_rgb(h):
    h = h.lstrip('#')
    return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))


def kpi_card(label, value, sub=None, value_color=TEXT_CLR):
    return dbc.Col(html.Div([
        html.Div(label, className='ae-kpi-label'),
        html.Div(value, className='ae-kpi-value', style={'color': value_color}),
        html.Div(sub or '', className='ae-kpi-sub'),
    ], className='ae-kpi'), className='mb-3')


def build_kpi_row(stats, label_prefix=''):
    p = label_prefix
    pnl_col = POS_CLR if stats['net_pnl'] >= 0 else NEG_CLR
    ret_col = POS_CLR if stats['net_pnl_pct'] >= 0 else NEG_CLR
    return dbc.Row([
        kpi_card(f'{p}Return',        f"{stats['net_pnl_pct']:.2f}%",           value_color=ret_col),
        kpi_card(f'{p}Net P&L',       f"Rs.{stats['net_pnl']:,.0f}",             value_color=pnl_col),
        kpi_card(f'{p}Sharpe Ratio',  f"{stats.get('sharpe', 0):.2f}",           value_color=NEU_CLR),
        kpi_card(f'{p}Max Drawdown',  f"{stats['max_dd']:.2f}%",                 value_color='#fb923c'),
        kpi_card(f'{p}Win Rate',      f"{stats['win_rate']:.1f}%",               value_color=CRYPTO_CLR),
        kpi_card(f'{p}Profit Factor', f"{stats.get('profit_factor', 0):.2f}",    value_color=TEXT_CLR),
        kpi_card(f'{p}Trades',        f"{stats['total_trades']}",                value_color=TEXT_CLR),
    ], className='g-3')


def build_compare_table(c_stats, u_stats):
    def _fmt(val, fmt, col):
        try:
            txt = fmt.format(val)
        except Exception:
            txt = 'N/A'
        return html.Td(txt, style={'color': col})

    rows_def = [
        ('Return',        'net_pnl_pct',   '{:.2f}%',   POS_CLR),
        ('Net P&L',       'net_pnl',       'Rs.{:,.0f}', POS_CLR),
        ('Sharpe Ratio',  'sharpe',        '{:.2f}',    NEU_CLR),
        ('Max Drawdown',  'max_dd',        '{:.2f}%',   '#fb923c'),
        ('Win Rate',      'win_rate',      '{:.1f}%',   CRYPTO_CLR),
        ('Profit Factor', 'profit_factor', '{:.2f}',    TEXT_CLR),
        ('Total Trades',  'total_trades',  '{:.0f}',    TEXT_CLR),
        ('Period',        None,            None,        MUTED_CLR),
    ]

    tbody_rows = []
    for label, key, fmt, col in rows_def:
        if key is None:
            c_td = html.Td(
                f"{c_stats.get('start_date','?')} to {c_stats.get('end_date','?')}",
                style={'color': MUTED_CLR},
            )
            u_td = html.Td(
                f"{u_stats.get('start_date','?')} to {u_stats.get('end_date','?')}",
                style={'color': MUTED_CLR},
            )
        else:
            c_td = _fmt(c_stats.get(key, float('nan')), fmt, col)
            u_td = _fmt(u_stats.get(key, float('nan')), fmt, col)
        tbody_rows.append(html.Tr([html.Td(label), c_td, u_td]))

    return html.Table([
        html.Thead(html.Tr([
            html.Th('Metric'),
            html.Th([
                html.Span(className='ae-dot-live', style={'background': CRYPTO_CLR, 'boxShadow': f'0 0 6px {CRYPTO_CLR}'}),
                'Crypto',
            ]),
            html.Th([
                html.Span(className='ae-dot-live', style={'background': US_CLR, 'boxShadow': f'0 0 6px {US_CLR}'}),
                'US Tech Stocks',
            ]),
        ])),
        html.Tbody(tbody_rows),
    ], className='ae-compare-table')


app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.SLATE],
    suppress_callback_exceptions=True,
)
app.title = 'Quant Trading Project'
app.index_string = _INDEX_STRING

app.layout = html.Div([
    dbc.Toast(
        [
            html.P(id='error-body', style={'whiteSpace': 'pre-wrap', 'fontSize': '12px', 'color': '#94a3b8'}),
            dbc.Button('Copy', id='copy-btn', size='sm', color='secondary', className='mt-2'),
            dcc.Clipboard(id='clipboard', target_id='error-body', style={'display': 'none'}),
        ],
        id='error-toast', header='Error', icon='danger', dismissable=True, is_open=False,
        style={'position': 'fixed', 'top': 20, 'right': 20, 'width': 480, 'zIndex': 9999,
               'maxHeight': '75vh', 'overflowY': 'auto', 'background': '#0b1526',
               'border': '1px solid rgba(239,68,68,0.3)'},
    ),

    html.Div([
        html.Div([
            html.Div([
                html.Div('Q', className='ae-brand-icon'),
                html.Div([
                    html.Div('Quant Trading Project', className='ae-brand'),
                    html.Div('Multi-Asset Quantitative Analytics', className='ae-tagline'),
                ]),
            ], className='ae-brand-row'),
        ], style={'flex': '1'}),
        html.Div([
            html.Span(className='ae-dot-live'),
            html.Span('Live', style={'fontSize': '11px', 'color': '#34d399', 'fontWeight': '500'}),
        ], className='ae-badge'),
    ], className='ae-header', style={'display': 'flex', 'alignItems': 'center', 'justifyContent': 'space-between'}),

    html.Div([
        html.Div([
            html.Div('Dashboard Mode', className='ae-section-label'),
            html.Div([
                html.Button('Single Run', id='btn-single', n_clicks=0, className='ae-mode-btn ae-active'),
                html.Button('Combined: Crypto + US Stocks', id='btn-combined', n_clicks=0, className='ae-mode-btn'),
            ], className='ae-mode-group', style={'marginBottom': '18px'}),

            dbc.Row([
                dbc.Col([
                    html.Div('Run', className='ae-section-label'),
                    dcc.Dropdown(id='run-selector', style={'fontSize': '13px'}),
                ], id='single-col', width=5),
                dbc.Col([
                    html.Div('Crypto Run', className='ae-section-label'),
                    dcc.Dropdown(id='crypto-run-selector', style={'fontSize': '13px'}),
                ], id='crypto-col', width=5, style={'display': 'none'}),
                dbc.Col([
                    html.Div('US Stocks Run', className='ae-section-label'),
                    dcc.Dropdown(id='us-run-selector', style={'fontSize': '13px'}),
                ], id='us-col', width=5, style={'display': 'none'}),
            ]),
        ], className='ae-control-bar'),

        dcc.Store(id='view-mode-store', data='single'),

        html.Div(id='kpi-section', className='mb-4'),

        html.Div([
            html.Div('Portfolio Equity Curve', className='ae-card-header'),
            html.Div(
                dcc.Graph(id='portfolio-chart', config={'displayModeBar': False}),
                style={'padding': '4px'},
            ),
        ], className='ae-card mb-4'),

        html.Div(id='asset-charts-container'),

    ], className='ae-body'),
], style={'background': BG_PAGE, 'minHeight': '100vh'})


@app.callback(
    Output('clipboard', 'content'),
    Input('copy-btn', 'n_clicks'),
    State('error-body', 'children'),
    prevent_initial_call=True,
)
def copy_error(_, text):
    return text


@app.callback(
    Output('run-selector',        'options'), Output('run-selector',        'value'),
    Output('crypto-run-selector', 'options'), Output('crypto-run-selector', 'value'),
    Output('us-run-selector',     'options'), Output('us-run-selector',     'value'),
    Input('run-selector', 'id'),
)
def populate_dropdowns(_):
    dirs    = get_run_dirs()
    options = [{'label': _run_label(d), 'value': d} for d in dirs]
    val     = options[0]['value'] if options else None
    crypto_val = next((d for d in dirs if _get_universe_name(d) in ('Crypto', 'crypto')), val)
    us_val     = next((d for d in dirs if _get_universe_name(d) in ('US_Tech', 'us_tech', 'US Tech')), val)
    return options, val, options, crypto_val, options, us_val


@app.callback(
    Output('view-mode-store',  'data'),
    Output('btn-single',       'className'),
    Output('btn-combined',     'className'),
    Output('single-col',       'style'),
    Output('crypto-col',       'style'),
    Output('us-col',           'style'),
    Input('btn-single',        'n_clicks'),
    Input('btn-combined',      'n_clicks'),
    State('view-mode-store',   'data'),
    prevent_initial_call=True,
)
def toggle_mode(n_single, n_combined, current_mode):
    from dash import ctx
    triggered = ctx.triggered_id
    show = {'display': 'block'}
    hide = {'display': 'none'}
    active   = 'ae-mode-btn ae-active'
    inactive = 'ae-mode-btn'
    if triggered == 'btn-combined':
        return 'combined', inactive, active, hide, show, show
    return 'single', active, inactive, show, hide, hide


@app.callback(
    Output('kpi-section',            'children'),
    Output('portfolio-chart',        'figure'),
    Output('asset-charts-container', 'children'),
    Output('error-toast',            'is_open'),
    Output('error-body',             'children'),
    Input('view-mode-store',         'data'),
    Input('run-selector',            'value'),
    Input('crypto-run-selector',     'value'),
    Input('us-run-selector',         'value'),
)
def update_dashboard(mode, single_run, crypto_run, us_run):
    if mode == 'single':
        return _render_single(single_run)
    return _render_combined(crypto_run, us_run)


def _render_single(run_dir):
    if not run_dir:
        return [], go.Figure(), [], False, ''

    stock_data, stats, config, portfolio_history, err = load_run_data(run_dir)
    if err:
        return [], go.Figure(), [], True, err

    asset_type = config.get('asset_type', 'equity')
    color      = CRYPTO_CLR if asset_type == 'crypto' else US_CLR

    kpis   = build_kpi_row(stats)
    p_fig  = build_portfolio_figure(portfolio_history, label=config.get('universe_name', 'Portfolio'), color=color)
    charts = _build_chart_cards(stock_data, color)
    return kpis, p_fig, charts, False, ''


def _render_combined(crypto_run, us_run):
    if not crypto_run or not us_run:
        return [], go.Figure(), [], False, ''

    c_data, c_stats, c_cfg, c_ph, c_err = load_run_data(crypto_run)
    u_data, u_stats, u_cfg, u_ph, u_err = load_run_data(us_run)

    if c_err or u_err:
        return [], go.Figure(), [], True, (c_err or '') + (u_err or '')

    table_card = html.Div([
        html.Div('Performance Comparison', className='ae-card-header'),
        html.Div(build_compare_table(c_stats, u_stats), style={'padding': '4px'}),
    ], className='ae-card mb-4')

    p_fig = go.Figure()
    for ph, label, color in [(c_ph, 'Crypto (BTC/ETH/SOL/BNB)', CRYPTO_CLR),
                              (u_ph, 'US Tech (NVDA/TSLA/PLTR/MSTR)', US_CLR)]:
        if ph is not None and not ph.empty:
            rgb = _hex_rgb(color)
            p_fig.add_trace(go.Scatter(
                x=ph.index, y=ph['value'],
                mode='lines',
                line=dict(color=color, width=2.5),
                fill='tozeroy',
                fillcolor=f'rgba({rgb[0]},{rgb[1]},{rgb[2]},0.05)',
                name=label,
                hovertemplate='%{x|%b %d, %Y}<br>Rs.%{y:,.0f}<extra></extra>',
            ))
    p_fig.add_hline(
        y=10_000_000,
        line=dict(color='rgba(100,116,139,0.4)', width=1, dash='dot'),
        annotation_text='Rs.1 Cr baseline',
        annotation_position='right',
        annotation_font=dict(size=10, color='#334155'),
    )
    p_fig.update_layout(
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(6,10,20,0.6)',
        margin=dict(l=10, r=10, t=10, b=10),
        hovermode='x unified',
        xaxis=dict(showgrid=False, showspikes=True, spikecolor='rgba(14,165,233,0.3)'),
        yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.04)', zeroline=False),
        font=dict(family='Inter, system-ui', color='#64748b', size=11),
        legend=dict(x=0.01, y=0.99, bgcolor='rgba(11,21,38,0.8)',
                    bordercolor='rgba(14,165,233,0.2)', borderwidth=1),
    )

    tabs = dbc.Tabs([
        dbc.Tab(
            html.Div(_build_chart_cards(c_data, CRYPTO_CLR), style={'paddingTop': '4px'}),
            label='Crypto  —  BTC / ETH / SOL / BNB',
        ),
        dbc.Tab(
            html.Div(_build_chart_cards(u_data, US_CLR), style={'paddingTop': '4px'}),
            label='US Stocks  —  NVDA / TSLA / PLTR / MSTR',
        ),
    ])

    return table_card, p_fig, tabs, False, ''


def _build_chart_cards(stock_data, accent_color):
    if not stock_data:
        return [html.P("No chart data.", style={'color': MUTED_CLR, 'padding': '20px'})]
    cards = []
    for ticker, df in stock_data.items():
        if df is None or df.empty:
            continue
        fig = build_asset_chart(ticker, df, accent_color)
        cards.append(html.Div([
            html.Div([
                html.Span(ticker, style={'color': TEXT_CLR, 'fontWeight': '600'}),
                html.Span(
                    f"  {len(df[df['signal']==1])} buys  /  {len(df[df['signal']==-1])} sells",
                    style={'fontSize': '10px', 'color': MUTED_CLR, 'marginLeft': '10px', 'letterSpacing': '1px'},
                ),
            ], className='ae-card-header'),
            html.Div(dcc.Graph(figure=fig, config={'displayModeBar': False}), style={'padding': '2px'}),
        ], className='ae-card mb-4'))
    return cards


if __name__ == '__main__':
    print("Starting Quant Trading Project dashboard  ->  http://127.0.0.1:8015")
    app.run(debug=True, use_reloader=False, port=8015)
