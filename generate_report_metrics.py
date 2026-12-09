"""Standalone script to generate all unified report tables without modifying .joblib artifacts.

Outputs (saved to outputs/report_tables/):
  1. unified_benchmark_val_test.csv   — 6 final models (all train-only fit, n=35,000),
                                        Val & Test, Raw & Clipped, MAE/MSE/RMSE/R2.
  2. eda_interaction_screening.csv    — Systematic 2-way interaction screening on train
                                        (5-fold CV RMSE, Delta_RMSE, Delta_R2, ANOVA p-value).
  3. model_selection_stats.csv        — 5-fold CV on train for Interaction (I0-I4) and
                                        Elastic Net EN3 grid (1-SE, Paired t-test, BIC, non-zero params).
"""
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from statsmodels.stats.anova import anova_lm

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

from lab01_ml.features.elastic_net_features import INPUTS, TARGET
from lab01_ml.models.elastic_net_training import fit_final_elastic_net, tune_elastic_net_cv
from lab01_ml.models.factory import create_ols_pipeline
from lab01_ml.models.piecewise_compat import load_piecewise
from lab01_ml.models.ridge import BIN, CAT, NUM

SEED = 42
OUT_DIR = ROOT / 'outputs' / 'report_tables'
OUT_DIR.mkdir(parents=True, exist_ok=True)


def calc_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        'MAE': float(mean_absolute_error(y_true, y_pred)),
        'MSE': mse,
        'RMSE': float(np.sqrt(mse)),
        'R2': float(r2_score(y_true, y_pred)),
    }


def build_table1_unified_benchmark(train, val, test):
    y_tr = train[TARGET].to_numpy(dtype=float)
    y_va = val[TARGET].to_numpy(dtype=float)
    y_te = test[TARGET].to_numpy(dtype=float)

    # Load all 6 saved .joblib pipelines (never overwrite on disk)
    simple_obj = joblib.load(ROOT / 'outputs/simple/runs/20261125_105509_d606e49/models/M03_raw_ols.joblib')
    ridge_pipe = joblib.load(ROOT / 'outputs/ridge/models/ridge_pipeline.joblib')
    inter_pipe = joblib.load(ROOT / 'outputs/interaction/models/selected.joblib')
    piecewise_pipe = load_piecewise(ROOT / 'outputs/piecewise/models/s6_train_only.joblib')
    poly_pipe = joblib.load(ROOT / 'outputs/polynomial/models/selected_polynomial_pipeline.joblib')
    en_pipe = joblib.load(ROOT / 'outputs/elastic_net/models/selected_elastic_net_pipeline.joblib')

    # Clone & refit Simple M03 and Interaction I3 strictly on train (n=35,000)
    simple_train = clone(simple_obj['estimator']).fit(train[[simple_obj['feature']]], y_tr)
    inter_train = clone(inter_pipe).fit(train[INPUTS], y_tr)

    # In-memory raw prediction for Ridge (does not touch disk artifact)
    ridge_pipe.named_steps['model'].upper = None
    ridge_cols = NUM + BIN + CAT

    # Piecewise ordinal mapping
    pw_cfg = json.loads((ROOT / 'outputs/piecewise/metrics.json').read_text(encoding='utf-8'))
    def prep_pw(df):
        out = df[INPUTS].copy()
        for field, levels in [('Year_of_Study', pw_cfg['year_levels']),
                              ('Institutional_Policy', pw_cfg['policy_levels'])]:
            out[field] = out[field].map(levels)
        return out

    raw_preds = [
        ('Simple M03',
         simple_train.predict(val[[simple_obj['feature']]]),
         simple_train.predict(test[[simple_obj['feature']]])),
        ('Ridge (alpha=517.9)',
         ridge_pipe.predict(val[ridge_cols]),
         ridge_pipe.predict(test[ridge_cols])),
        ('Interaction I3',
         inter_train.predict(val[INPUTS]),
         inter_train.predict(test[INPUTS])),
        ('Piecewise S6',
         piecewise_pipe.predict(prep_pw(val)),
         piecewise_pipe.predict(prep_pw(test))),
        ('Polynomial (deg=4, V2)',
         poly_pipe.predict(val[INPUTS]),
         poly_pipe.predict(test[INPUTS])),
        ('Elastic Net EN3',
         en_pipe.predict(val[INPUTS]),
         en_pipe.predict(test[INPUTS])),
    ]

    rows = []
    for name, pv_raw, pt_raw in raw_preds:
        for split_name, y_true, y_raw in [('Validation', y_va, pv_raw), ('Test', y_te, pt_raw)]:
            for mode, y_pred in [('Raw', y_raw), ('Clipped', np.clip(y_raw, 0.0, 4.0))]:
                rows.append({'Model': name, 'Split': split_name, 'Mode': mode, **calc_metrics(y_true, y_pred)})

    df = pd.DataFrame(rows)
    assert not df.isna().any().any(), 'NaN detected in Table 1!'
    df.to_csv(OUT_DIR / 'unified_benchmark_val_test.csv', index=False, float_format='%.6f')
    return df


def build_table2_eda_interaction_screening(train):
    all_12 = list(INPUTS)
    continuous_vars = ['Pre_Semester_GPA', 'Weekly_GenAI_Hours', 'Traditional_Study_Hours']

    blocks = {}
    for col in all_12:
        if col in continuous_vars:
            s = pd.to_numeric(train[col], errors='coerce')
            s = s.fillna(s.median())
            blocks[col] = pd.DataFrame({col: s.astype(float)}, index=train.index)
        else:
            s = train[col].astype(object)
            if s.isna().any():
                s = s.fillna(s.mode().iloc[0])
            blocks[col] = pd.get_dummies(s.astype(str), prefix=col, drop_first=True, dtype=float)

    X_base_df = pd.concat([blocks[c] for c in all_12], axis=1)
    X_base_ols = sm.add_constant(X_base_df, has_constant='add')
    y_tr = train[TARGET].to_numpy(dtype=float)
    m_base = sm.OLS(y_tr, X_base_ols).fit()

    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    def cv_eval(X_mat):
        rmses, r2s = [], []
        for tr_i, va_i in kf.split(X_mat):
            lr = LinearRegression(fit_intercept=True)
            lr.fit(X_mat[tr_i], y_tr[tr_i])
            pred = lr.predict(X_mat[va_i])
            rmses.append(np.sqrt(mean_squared_error(y_tr[va_i], pred)))
            r2s.append(r2_score(y_tr[va_i], pred))
        return float(np.mean(rmses)), float(np.mean(r2s))

    base_rmse, base_r2 = cv_eval(X_base_df.to_numpy(dtype=float))

    core_vars = ['Weekly_GenAI_Hours', 'Traditional_Study_Hours', 'Pre_Semester_GPA']
    other_vars = [
        'Primary_Use_Case', 'Prompt_Engineering_Skill', 'Major_Category',
        'Year_of_Study', 'Paid_Subscription', 'Tool_Diversity',
        'Perceived_AI_Dependency', 'Anxiety_Level_During_Exams',
    ]
    pairs = [(c, o) for c in core_vars for o in other_vars] + [
        ('Primary_Use_Case', 'Prompt_Engineering_Skill')
    ]

    rows = []
    for a, b in pairs:
        ba, bb = blocks[a], blocks[b]
        inter_df = pd.DataFrame(
            {f'{ca}*{cb}': ba[ca].to_numpy() * bb[cb].to_numpy() for ca in ba.columns for cb in bb.columns},
            index=train.index,
        )
        inter_df = inter_df.loc[:, inter_df.nunique() > 1]
        X_pair_df = pd.concat([X_base_df, inter_df], axis=1)
        m_pair = sm.OLS(y_tr, sm.add_constant(X_pair_df, has_constant='add')).fit()
        p_val = float(anova_lm(m_base, m_pair)['Pr(>F)'].iloc[1])
        pair_rmse, pair_r2 = cv_eval(X_pair_df.to_numpy(dtype=float))
        rows.append({
            'Interaction_Pair': f'{a} × {b}',
            'CV_RMSE_5fold': pair_rmse,
            'Delta_RMSE': base_rmse - pair_rmse,
            'Delta_R2': pair_r2 - base_r2,
            'ANOVA_p_value': p_val,
        })

    df = pd.DataFrame(rows).sort_values('Delta_RMSE', ascending=False).reset_index(drop=True)
    df.to_csv(OUT_DIR / 'eda_interaction_screening.csv', index=False, float_format='%.6f')
    return df


def build_table3_model_selection_stats(train):
    n_splits = 5
    n_train = len(train)
    y_tr = train[TARGET].to_numpy(dtype=float)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    folds = list(kf.split(train))

    all_rows = []

    # --- Part A: Interaction I0–I4 ---
    inter_vecs = {}
    inter_meta = []
    for v in range(5):
        name = f'I{v}'
        fold_rmses = []
        for tr_i, va_i in folds:
            m = create_ols_pipeline(model=v, scenario='full')
            m.fit(train.iloc[tr_i][INPUTS], y_tr[tr_i])
            pred = np.clip(m.predict(train.iloc[va_i][INPUTS]), 0.0, 4.0)
            fold_rmses.append(float(np.sqrt(mean_squared_error(y_tr[va_i], pred))))
        inter_vecs[name] = np.array(fold_rmses, dtype=float)
        full_m = create_ols_pipeline(model=v, scenario='full').fit(train[INPUTS], y_tr)
        pred_tr = np.clip(full_m.predict(train[INPUTS]), 0.0, 4.0)
        mse_tr = float(mean_squared_error(y_tr, pred_tr))
        coef = np.asarray(full_m.named_steps['ols'].coef_, dtype=float)
        k_nz = int(np.sum(np.abs(coef) > 1e-12)) + 1
        bic = float(n_train * np.log(max(mse_tr, 1e-15)) + k_nz * np.log(n_train))
        inter_meta.append({
            'Family': 'Interaction',
            'Config': name,
            'CV_RMSE_mean': float(np.mean(inter_vecs[name])),
            'CV_RMSE_std': float(np.std(inter_vecs[name], ddof=1)),
            'BIC': bic,
            'NonZero_Params': k_nz,
        })

    inter_df = pd.DataFrame(inter_meta)
    best_i = inter_df.sort_values('CV_RMSE_mean').iloc[0]
    i_1se = float(best_i['CV_RMSE_mean'] + best_i['CV_RMSE_std'] / np.sqrt(n_splits))
    best_i_vec = inter_vecs[best_i['Config']]
    for r in inter_meta:
        p = np.nan if r['Config'] == best_i['Config'] else float(stats.ttest_rel(inter_vecs[r['Config']], best_i_vec).pvalue)
        r['1SE_threshold'] = i_1se
        r['Paired_ttest_pvalue'] = p
        all_rows.append(r)

    # --- Part B: Elastic Net EN3 grid ---
    cv_en3, fold_en3 = tune_elastic_net_cv(train, model_type='EN3', scenario='full', n_splits=n_splits, random_state=SEED)
    en_vecs = {
        (float(a), float(l1)): grp.sort_values('fold')['rmse'].to_numpy(dtype=float)
        for (a, l1), grp in fold_en3.groupby(['alpha', 'l1_ratio'])
    }
    best_en = cv_en3.sort_values('cv_rmse_mean').iloc[0]
    best_en_key = (float(best_en['alpha']), float(best_en['l1_ratio']))
    en_1se = float(best_en['cv_rmse_mean'] + best_en['cv_rmse_std'] / np.sqrt(n_splits))
    best_en_vec = en_vecs[best_en_key]

    for _, row in cv_en3.sort_values('cv_rmse_mean').iterrows():
        key = (float(row['alpha']), float(row['l1_ratio']))
        p = np.nan if key == best_en_key else float(stats.ttest_rel(en_vecs[key], best_en_vec).pvalue)
        pipe = fit_final_elastic_net(train, model_type='EN3', alpha=key[0], l1_ratio=key[1], random_state=SEED)
        pred_tr = pipe.predict(train[INPUTS])
        mse_tr = float(mean_squared_error(y_tr, pred_tr))
        coef = np.asarray(pipe.named_steps['regressor'].coef_, dtype=float)
        k_nz = int(np.sum(np.abs(coef) > 1e-6)) + 1
        bic = float(n_train * np.log(max(mse_tr, 1e-15)) + k_nz * np.log(n_train))
        all_rows.append({
            'Family': 'Elastic Net EN3',
            'Config': f'alpha={key[0]}, l1={key[1]}',
            'CV_RMSE_mean': float(row['cv_rmse_mean']),
            'CV_RMSE_std': float(row['cv_rmse_std']),
            '1SE_threshold': en_1se,
            'Paired_ttest_pvalue': p,
            'BIC': bic,
            'NonZero_Params': k_nz,
        })

    cols = ['Family', 'Config', 'CV_RMSE_mean', 'CV_RMSE_std', '1SE_threshold', 'Paired_ttest_pvalue', 'BIC', 'NonZero_Params']
    df = pd.DataFrame(all_rows)[cols]
    df.to_csv(OUT_DIR / 'model_selection_stats.csv', index=False, float_format='%.6f')
    return df


def fmt_md(df, p_cols=(), metric_cols=()):
    out = df.copy()
    for c in metric_cols:
        if c in out.columns:
            out[c] = out[c].map(lambda x: f'{x:.5f}' if pd.notna(x) else '—')
    for c in p_cols:
        if c in out.columns:
            out[c] = out[c].map(lambda x: '—' if pd.isna(x) else ('<0.0001' if x < 1e-4 else f'{x:.4f}'))
    return out.to_markdown(index=False)


def main():
    train = pd.read_csv(ROOT / 'data/train/dataset.csv')
    val = pd.read_csv(ROOT / 'data/validation/dataset.csv')
    test = pd.read_csv(ROOT / 'data/test/dataset.csv')

    t1 = build_table1_unified_benchmark(train, val, test)
    t2 = build_table2_eda_interaction_screening(train)
    t3 = build_table3_model_selection_stats(train)

    print('## Table 1: Unified Benchmark (Val & Test, Train-only Fit n=35,000)\n')
    print(fmt_md(t1, metric_cols=['MAE', 'MSE', 'RMSE', 'R2']))

    print('\n## Table 2: EDA Systematic Interaction Screening (Train n=35,000, Top 15)\n')
    print(fmt_md(t2.head(15), metric_cols=['CV_RMSE_5fold', 'Delta_RMSE', 'Delta_R2'], p_cols=['ANOVA_p_value']))

    print('\n## Table 3A: Model Selection Stats — Interaction (I0–I4)\n')
    t3_inter = t3[t3['Family'] == 'Interaction']
    print(fmt_md(t3_inter, metric_cols=['CV_RMSE_mean', 'CV_RMSE_std', '1SE_threshold', 'BIC'], p_cols=['Paired_ttest_pvalue']))

    print('\n## Table 3B: Model Selection Stats — Elastic Net EN3 (Top 12 by CV RMSE)\n')
    t3_en = t3[t3['Family'] == 'Elastic Net EN3'].head(12)
    print(fmt_md(t3_en, metric_cols=['CV_RMSE_mean', 'CV_RMSE_std', '1SE_threshold', 'BIC'], p_cols=['Paired_ttest_pvalue']))

    print(f'\nAll 3 CSV tables saved to: {OUT_DIR}')


if __name__ == '__main__':
    main()
