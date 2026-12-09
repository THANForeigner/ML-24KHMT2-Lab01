"""Unified evaluation of all 6 final models strictly fit on train (n=35,000, seed=42).

Evaluates MAE, MSE, RMSE, R2 on both validation (n=7,500) and test (n=7,500)
in two separate modes:
  - Raw: unclipped predictions
  - Clipped: np.clip(y_pred, 0.0, 4.0)

Does NOT modify or overwrite any .joblib artifacts used by the Streamlit app.
Outputs:
  - outputs/unified_validation_metrics.csv
  - outputs/unified_test_metrics.csv
"""
import json
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

from lab01_ml.features.elastic_net_features import INPUTS, TARGET
from lab01_ml.models.factory import (
    create_elastic_net_pipeline,
    create_ols_pipeline,
    create_polynomial_pipeline,
)
from lab01_ml.models.piecewise_compat import load_piecewise
from lab01_ml.models.ridge import make_X as ridge_make_X, make_preprocessor as ridge_make_preprocessor


def compute_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        'MAE': float(mean_absolute_error(y_true, y_pred)),
        'MSE': mse,
        'RMSE': float(np.sqrt(mse)),
        'R2': float(r2_score(y_true, y_pred)),
    }


def evaluate_model(name, y_val, pred_val_raw, y_test, pred_test_raw):
    val_rows, test_rows = [], []
    for mode, pv, pt in [
        ('Raw', pred_val_raw, pred_test_raw),
        ('Clipped', np.clip(pred_val_raw, 0.0, 4.0), np.clip(pred_test_raw, 0.0, 4.0)),
    ]:
        val_rows.append({'Model': name, 'Mode': mode, **compute_metrics(y_val, pv)})
        test_rows.append({'Model': name, 'Mode': mode, **compute_metrics(y_test, pt)})
    return val_rows, test_rows


def main():
    train = pd.read_csv(ROOT / 'data' / 'train' / 'dataset.csv')
    val = pd.read_csv(ROOT / 'data' / 'validation' / 'dataset.csv')
    test = pd.read_csv(ROOT / 'data' / 'test' / 'dataset.csv')

    assert len(train) == 35000, f'Expected train n=35000, got {len(train)}'
    assert len(val) == 7500, f'Expected val n=7500, got {len(val)}'
    assert len(test) == 7500, f'Expected test n=7500, got {len(test)}'

    y_tr = train[TARGET].to_numpy(dtype=float)
    y_va = val[TARGET].to_numpy(dtype=float)
    y_te = test[TARGET].to_numpy(dtype=float)

    all_val_rows = []
    all_test_rows = []

    # 1. Simple M03 (Pre_Semester_GPA)
    m_simple = LinearRegression(fit_intercept=True)
    m_simple.fit(train[['Pre_Semester_GPA']], y_tr)
    v_rows, t_rows = evaluate_model(
        'Simple M03',
        y_va, m_simple.predict(val[['Pre_Semester_GPA']]),
        y_te, m_simple.predict(test[['Pre_Semester_GPA']]),
    )
    all_val_rows.extend(v_rows)
    all_test_rows.extend(t_rows)

    # 2. Ridge (alpha=517.9475, 1-SE)
    ridge_pre = ridge_make_preprocessor({
        'use_anxiety': False,
        'drop_first': True,
        'scale_onehot': False,
        'genai_mode': 'raw',
    })
    m_ridge = Pipeline([
        ('prep', ridge_pre),
        ('ridge', Ridge(alpha=517.9474679231213)),
    ])
    m_ridge.fit(ridge_make_X(train, use_anxiety=False), y_tr)
    v_rows, t_rows = evaluate_model(
        'Ridge (alpha=517.9)',
        y_va, m_ridge.predict(ridge_make_X(val, use_anxiety=False)),
        y_te, m_ridge.predict(ridge_make_X(test, use_anxiety=False)),
    )
    all_val_rows.extend(v_rows)
    all_test_rows.extend(t_rows)

    # 3. Interaction I3
    m_inter = create_ols_pipeline(model=3, scenario='full')
    m_inter.fit(train[INPUTS], y_tr)
    v_rows, t_rows = evaluate_model(
        'Interaction I3',
        y_va, m_inter.predict(val[INPUTS]),
        y_te, m_inter.predict(test[INPUTS]),
    )
    all_val_rows.extend(v_rows)
    all_test_rows.extend(t_rows)

    # 4. Piecewise S6 (strictly train-only artifact, n=35,000)
    m_piecewise = load_piecewise(ROOT / 'outputs' / 'piecewise' / 'models' / 's6_train_only.joblib')
    pw_cfg = json.loads((ROOT / 'outputs' / 'piecewise' / 'metrics.json').read_text(encoding='utf-8'))
    def _prep_pw(df):
        out = df[INPUTS].copy()
        for field, levels in [('Year_of_Study', pw_cfg['year_levels']),
                              ('Institutional_Policy', pw_cfg['policy_levels'])]:
            out[field] = out[field].map(levels)
        return out
    v_rows, t_rows = evaluate_model(
        'Piecewise S6',
        y_va, m_piecewise.predict(_prep_pw(val)),
        y_te, m_piecewise.predict(_prep_pw(test)),
    )
    all_val_rows.extend(v_rows)
    all_test_rows.extend(t_rows)

    # 5. Polynomial deg=4 V2 (Ridge alpha=0.0001, Group D included)
    m_poly = create_polynomial_pipeline(
        degree=4, model_type='Ridge', alpha=0.0001, use_group_d=True, random_state=42
    )
    m_poly.fit(train[INPUTS], y_tr)
    v_rows, t_rows = evaluate_model(
        'Polynomial deg=4 V2',
        y_va, m_poly.predict(val[INPUTS]),
        y_te, m_poly.predict(test[INPUTS]),
    )
    all_val_rows.extend(v_rows)
    all_test_rows.extend(t_rows)

    # 6. Elastic Net EN3 (alpha=0.001, l1_ratio=1.0)
    m_en = create_elastic_net_pipeline(
        model_type='EN3', scenario='full', alpha=0.001, l1_ratio=1.0, random_state=42
    )
    m_en.fit(train[INPUTS], y_tr)
    v_rows, t_rows = evaluate_model(
        'Elastic Net EN3',
        y_va, m_en.predict(val[INPUTS]),
        y_te, m_en.predict(test[INPUTS]),
    )
    all_val_rows.extend(v_rows)
    all_test_rows.extend(t_rows)

    val_df = pd.DataFrame(all_val_rows)
    test_df = pd.DataFrame(all_test_rows)

    out_dir = ROOT / 'outputs'
    val_csv = out_dir / 'unified_validation_metrics.csv'
    test_csv = out_dir / 'unified_test_metrics.csv'
    val_df.to_csv(val_csv, index=False, float_format='%.6f')
    test_df.to_csv(test_csv, index=False, float_format='%.6f')

    print('### Unified Validation Metrics (Fit on Train n=35,000; Evaluated on Val n=7,500)\n')
    print(val_df.to_markdown(index=False, floatfmt='.6f'))
    print('\n### Unified Test Metrics (Fit on Train n=35,000; Evaluated on Test n=7,500)\n')
    print(test_df.to_markdown(index=False, floatfmt='.6f'))
    print(f'\nSaved: {val_csv} and {test_csv}')


if __name__ == '__main__':
    main()
