import json
import math
import random
import sys

import pandas as pd

from ..analysis.portfolio_metrics import (PERIODS_PER_YEAR, _equity,
                                          _portfolio_variance_is_negligible, concentration,
                                          diversification_ratio, portfolio_returns,
                                          risk_contributions, risk_metrics)

ANALYTICS_VERSION = 2
RISK_FREE_RATE = 0.04
RISK_FREE_FUNCTIONS = ('sharpe_ratio', 'sortino_ratio', 'jensen_alpha', 'treynor_ratio')
SINGLE_SERIES_METRICS = {
    'total_return': 'total_return',
    'annualized_return': 'ann_return',
    'annualized_volatility': 'ann_volatility',
    'max_drawdown': 'max_drawdown',
    'sharpe_ratio': 'sharpe',
    'sortino_ratio': 'sortino',
    'calmar_ratio': 'calmar',
    'value_at_risk': 'var_95',
    'conditional_value_at_risk': 'cvar_95',
    'best_day': 'best_day',
    'worst_day': 'worst_day',
    'positive_day_ratio': 'pct_positive_days',
}
BENCHMARK_METRICS = {
    'beta': 'beta',
    'correlation': 'correlation',
    'jensen_alpha': 'alpha',
    'tracking_error': 'tracking_error',
    'information_ratio': 'information_ratio',
    'treynor_ratio': 'treynor',
}
CONCENTRATION_METRICS = {
    'herfindahl_index': 'hhi',
    'effective_position_count': 'effective_positions',
    'largest_weight': 'largest_weight',
}
RISK_FREE_SERIES = ('normal-30d', 'two-days')
RISK_FREE_PAIRS = ('normal-30d',)
EXCLUDED = {
    ('total-loss-mid', 'sharpe_ratio'),
    ('one-day', 'risk_contributions'),
}


def _seeded_returns(seed, days=30, drift=0.001, volatility=0.03):
    rng = random.Random(seed)
    return [round(rng.gauss(drift, volatility), 6) for _ in range(days)]


def _tracking(benchmark, seed, beta=1.2, noise=0.01):
    rng = random.Random(seed)
    return [round(beta * b + rng.gauss(0, noise), 6) for b in benchmark]


def _series():
    return {
        'normal-30d': _seeded_returns(1),
        'one-day': [0.02],
        'two-days': [0.03, -0.01],
        'constant-zero': [0.0] * 10,
        'constant-positive': [0.03125] * 10,
        'all-positive': [0.01, 0.02, 0.005, 0.03, 0.015],
        'total-loss-last': [0.05, -0.02, 0.01, -1.0],
        'total-loss-mid': [0.02, -1.0, 0.0, 0.0],
        'var-cutoff-ties': [-0.04, -0.04, -0.04] + _seeded_returns(2, days=17, drift=0.004,
                                                                    volatility=0.01),
    }


def _benchmark_pairs():
    benchmark = _seeded_returns(3)
    hedge = [0.03125, -0.0625, 0.015625, -0.03125, 0.046875]
    return {
        'normal-30d': (_tracking(benchmark, 4), benchmark),
        'one-day': ([0.02], [0.01]),
        'two-days': ([0.03, -0.01], [0.02, -0.015]),
        'perfect-hedge': ([-b for b in hedge], hedge),
        'flat-benchmark': ([0.01, -0.02, 0.015, 0.005], [0.0] * 4),
        'identical': (hedge, hedge),
        'losing-with-positive-beta': ([-0.03, -0.01, -0.04, 0.005], [-0.02, 0.01, -0.03, 0.015]),
    }


def _portfolios():
    three_assets = [_seeded_returns(seed) for seed in (5, 6, 7)]
    hedge = [0.03125, -0.0625, 0.015625, -0.03125, 0.046875]
    return {
        'three-assets-30d': (three_assets, [0.5, 0.3, 0.2]),
        'with-cash': (three_assets[:2] + [[0.0] * 30], [0.6, 0.3, 0.1]),
        'zero-weight': (three_assets, [0.6, 0.4, 0.0]),
        'short-position': (three_assets[:2], [1.3, -0.3]),
        'perfect-hedge': ([hedge, [-v for v in hedge]], [0.5, 0.5]),
        'all-zero-weights': (three_assets[:2], [0.0, 0.0]),
        'one-day': ([[0.02], [-0.01]], [0.5, 0.5]),
        'two-days': ([[0.02, -0.01], [-0.03, 0.04]], [0.5, 0.5]),
        'near-zero-variance': ([[0.02, -0.04], [0.02, 0.16]], [0.7, 0.3]),
    }


def _concentration_v1(weights):
    w = weights[weights > 0]
    hhi = float((w ** 2).sum())
    return {'hhi': hhi, 'effective_positions': 1 / hhi if hhi > 0 else 0,
            'largest_weight': float(w.max()) if len(w) else 0}


CONCENTRATION_ORACLES = {1: _concentration_v1, 2: concentration}


def _weight_sets(version):
    unnormalized = {
        'unnormalized-single': [2.0],
        'unnormalized-three-to-one': [3.0, 1.0],
        'unnormalized-below-one': [0.2, 0.2],
        'unnormalized-with-short': [2.0, 1.0, -1.0],
    } if version >= 2 else {}
    return {
        'three-positions': [0.5, 0.3, 0.2],
        'single-position': [1.0],
        'equal-four': [0.25] * 4,
        'zero-weight': [0.6, 0.4, 0.0],
        'short-position': [1.3, -0.3],
        'all-zero': [0.0, 0.0],
        'all-negative': [-0.5, -0.5],
        'empty': [],
        **unnormalized,
    }


def _frame(asset_returns, weights):
    columns = [f'asset{i}' for i in range(len(weights))]
    frame = pd.DataFrame(dict(zip(columns, asset_returns)), dtype=float)
    return frame, pd.Series(weights, index=columns, dtype=float)


def _portfolio_variance_is_zero(asset_returns, weights):
    frame, w = _frame(asset_returns, weights)
    return _portfolio_variance_is_negligible(frame, w, float(w @ frame.cov() @ w))


def _undefined_in_contract(function, inputs, version):
    if function == 'herfindahl_index' and version < 2:
        return False
    if function == 'sharpe_ratio':
        return pd.Series(inputs['daily_returns'], dtype=float).std() == 0
    if function == 'risk_contributions':
        return _portfolio_variance_is_zero(inputs['asset_returns'], inputs['weights'])
    if function in ('herfindahl_index', 'effective_position_count', 'largest_weight'):
        return not any(w > 0 for w in inputs['weights'])
    return False


def _json(value):
    if isinstance(value, (list, tuple)):
        return [_json(v) for v in value]
    value = float(value)
    if math.isnan(value):
        return None
    if math.isinf(value):
        raise ValueError('oracle menghasilkan nilai tak hingga')
    return value


def _case(name, function, inputs, oracle_value, version=ANALYTICS_VERSION):
    expected = (None if _undefined_in_contract(function, inputs, version)
                else _json(oracle_value))
    return {'name': f'{name}/{function}', 'function': function, 'inputs': inputs,
            'expected': expected}


def _rates(name, risk_free_names):
    return (0.0, RISK_FREE_RATE) if name in risk_free_names else (0.0,)


def _single_series_cases():
    cases = []
    for name, r in _series().items():
        cases.append(_case(name, 'equity_curve', {'daily_returns': r},
                           _equity(pd.Series(r, dtype=float)).tolist()))
        for rate in _rates(name, RISK_FREE_SERIES):
            metrics = risk_metrics(pd.Series(r, dtype=float), risk_free_rate=rate)
            for function, key in SINGLE_SERIES_METRICS.items():
                if (rate and function not in RISK_FREE_FUNCTIONS) or (name, function) in EXCLUDED:
                    continue
                inputs = {'daily_returns': r}
                if function in RISK_FREE_FUNCTIONS:
                    inputs['annual_risk_free_rate'] = rate
                cases.append(_case(f'{name}/rf-{rate}' if rate else name, function, inputs,
                                   metrics[key]))
    return cases


def _benchmark_cases():
    cases = []
    for name, (r, b) in _benchmark_pairs().items():
        for rate in _rates(name, RISK_FREE_PAIRS):
            metrics = risk_metrics(pd.Series(r, dtype=float), pd.Series(b, dtype=float), rate)
            for function, key in BENCHMARK_METRICS.items():
                if (rate and function not in RISK_FREE_FUNCTIONS) or (name, function) in EXCLUDED:
                    continue
                inputs = {'daily_returns': r, 'benchmark_returns': b}
                if function in RISK_FREE_FUNCTIONS:
                    inputs['annual_risk_free_rate'] = rate
                cases.append(_case(f'{name}/rf-{rate}' if rate else name, function, inputs,
                                   metrics[key]))
    return cases


def _portfolio_cases():
    cases = []
    for name, (asset_returns, weights) in _portfolios().items():
        frame, w = _frame(asset_returns, weights)
        inputs = {'asset_returns': asset_returns, 'weights': weights}
        oracle = {
            'portfolio_returns': lambda: portfolio_returns(frame, w).tolist(),
            'risk_contributions': lambda: risk_contributions(frame, w).tolist(),
            'diversification_ratio': lambda: diversification_ratio(frame, w),
        }
        cases += [_case(name, function, inputs, value())
                  for function, value in oracle.items() if (name, function) not in EXCLUDED]
    return cases


def _concentration_cases(version):
    cases = []
    for name, weights in _weight_sets(version).items():
        metrics = CONCENTRATION_ORACLES[version](pd.Series(weights, dtype=float))
        cases += [_case(name, function, {'weights': weights}, metrics[key], version)
                  for function, key in CONCENTRATION_METRICS.items()]
    return cases


def build(version=ANALYTICS_VERSION) -> dict:
    cases = (_single_series_cases() + _benchmark_cases() + _portfolio_cases()
             + _concentration_cases(version))
    return {'version': version, 'periods_per_year': PERIODS_PER_YEAR,
            'cases': cases}


if __name__ == '__main__':
    with open(sys.argv[1], 'w', encoding='utf-8', newline='\n') as f:
        json.dump(build(int(sys.argv[2]) if len(sys.argv) > 2 else ANALYTICS_VERSION), f,
                  ensure_ascii=False, indent=1)
        f.write('\n')
