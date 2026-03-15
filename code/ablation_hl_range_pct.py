"""
ablation_hl_range_pct.py
------------------------
A1 Ablation test for the `hl_range_pct` feature.

Three controlled experiments run with IDENTICAL train/val/test date splits
and the same random seed so results are directly comparable.

Experiment 1 – Baseline
    Full feature set including hl_range_pct  (same as xgboost_buy_signal.py)

Experiment 2 – Remove
    Drop hl_range_pct entirely from the feature set

Experiment 3 – Lag
    Replace hl_range_pct with hl_range_pct_lag1  (yesterday's value)
    This is the cleanest leakage check — a lagged version has zero future info.

Output
------
• Console table comparing ROC-AUC, PR-AUC, best_iteration, top-5 features
• ablation_comparison.png  — side-by-side feature importance bars
• ablation_results.csv     — machine-readable comparison table
"""

import os
import warnings
import numpy  as np
import pandas as pd
import xgboost as xgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import roc_auc_score, precision_recall_curve, auc

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# CONFIG  — edit paths here only
# ---------------------------------------------------------------------------
PARQUET_FILE = (
    r"C:\Users\vishb\WORK\Bhavcopy base\Indicator add Output"
    r"\20260314_equity_with_indicators.parquet"
)

OUTPUT_DIR = (
    r"C:\Users\vishb\WORK\Bhavcopy base\Indicator add Output"
    r"\xgboost_model\ablation"
)

TRAIN_PCT    = 0.70
VAL_PCT      = 0.15
TARGET_COL   = "Buy_signal"
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Base feature list  (must match xgboost_buy_signal.py)
# ---------------------------------------------------------------------------
BASE_FEATURE_COLS = [
    "ema_14_ratio", "ema_21_ratio", "ema_35_ratio", "ema_49_ratio",
    "rsi_14", "rsi_21",
    "pdi_14", "mdi_14", "adx_14",
    "macd_norm", "macd_signal_norm", "macd_hist_norm",
    "hl_range_pct",
    "co_return_pct",
    "return_lag_1", "return_lag_2", "return_lag_3", "return_lag_5",
    "volume_change",
]

# ---------------------------------------------------------------------------
# Feature engineering  (identical to xgboost_buy_signal.py)
# ---------------------------------------------------------------------------

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive all model features, including hl_range_pct and its lag."""
    df          = df.copy()
    df          = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    cols_before = set(df.columns)

    safe_close = df["close"].where(df["close"] != 0, np.nan)
    safe_open  = df["open" ].where(df["open"]  != 0, np.nan)

    for period in [14, 21, 35, 49]:
        col = f"ema_{period}"
        if col in df.columns:
            df[f"ema_{period}_ratio"] = df[col] / safe_close

    for col in ["macd", "macd_signal", "macd_hist"]:
        if col in df.columns:
            df[f"{col}_norm"] = df[col] / safe_close

    df["hl_range_pct"]  = (df["high"] - df["low"]) / safe_close
    df["co_return_pct"] = (df["close"] - df["open"]) / safe_open

    # Lag version of hl_range_pct  (shift by 1 within each symbol group)
    # This is the feature used in Experiment 3 to test for leakage.
    df["hl_range_pct_lag1"] = df.groupby("symbol")["hl_range_pct"].shift(1)

    for lag in [1, 2, 3, 5]:
        df[f"return_lag_{lag}"] = df.groupby("symbol")["close"].pct_change(lag)

    df["volume_change"] = df.groupby("symbol")["volume"].pct_change()

    MAX_RETURN_PCT = 5.0
    new_cols  = list(set(df.columns) - cols_before)
    df[new_cols] = df[new_cols].replace([np.inf, -np.inf], np.nan)
    clip_cols = [c for c in new_cols if any(
        tag in c for tag in ("return", "change", "pct")
    )]
    if clip_cols:
        df[clip_cols] = df[clip_cols].clip(lower=-MAX_RETURN_PCT, upper=MAX_RETURN_PCT)

    return df


# ---------------------------------------------------------------------------
# Time split  (identical logic to xgboost_buy_signal.py)
# ---------------------------------------------------------------------------

def time_split(df: pd.DataFrame, train_pct: float, val_pct: float):
    unique_dates  = np.sort(df["date"].unique())
    n             = len(unique_dates)
    train_end_idx = int(n * train_pct)
    val_end_idx   = int(n * (train_pct + val_pct))

    val_cut  = unique_dates[train_end_idx]
    test_cut = unique_dates[val_end_idx]

    train_df = df[df["date"] <  val_cut ].copy()
    val_df   = df[(df["date"] >= val_cut) & (df["date"] < test_cut)].copy()
    test_df  = df[df["date"] >= test_cut].copy()

    return train_df, val_df, test_df


# ---------------------------------------------------------------------------
# Model training  (identical hyper-parameters to xgboost_buy_signal.py)
# ---------------------------------------------------------------------------

def train_model(X_train, y_train, X_val, y_val, label: str) -> xgb.XGBClassifier:
    neg, pos   = (y_train == 0).sum(), (y_train == 1).sum()
    scale_pw   = round(neg / pos, 2) if pos > 0 else 1.0

    model = xgb.XGBClassifier(
        n_estimators          = 1000,
        max_depth             = 6,
        min_child_weight      = 10,
        gamma                 = 1.0,
        learning_rate         = 0.05,
        subsample             = 0.8,
        colsample_bytree      = 0.8,
        reg_alpha             = 0.1,
        reg_lambda            = 1.0,
        scale_pos_weight      = scale_pw,
        objective             = "binary:logistic",
        eval_metric           = ["auc", "logloss"],
        random_state          = RANDOM_STATE,
        n_jobs                = -1,
        early_stopping_rounds = 40,
    )

    print(f"\n  [{label}]  scale_pos_weight={scale_pw}  |  training …")
    model.fit(
        X_train, y_train,
        eval_set = [(X_val, y_val)],
        verbose  = False,       # suppress round-by-round output for cleanliness
    )
    print(f"  [{label}]  best_iteration={model.best_iteration}  "
          f"best_val_auc={model.best_score:.4f}")
    return model


# ---------------------------------------------------------------------------
# Single experiment runner
# ---------------------------------------------------------------------------

def run_experiment(
    df:        pd.DataFrame,
    feats:     list,
    label:     str,
    train_df:  pd.DataFrame,
    val_df:    pd.DataFrame,
    test_df:   pd.DataFrame,
) -> dict:
    """
    Train + evaluate one experiment.  Returns a result dict.
    All three experiments share pre-computed train/val/test splits so the
    only variable is the feature set.
    """
    # Filter to columns that actually exist
    available = [c for c in feats if c in df.columns]
    missing   = set(feats) - set(available)
    if missing:
        print(f"  [{label}]  ⚠ missing columns skipped: {sorted(missing)}")

    drop_subset = available + [TARGET_COL]

    # Drop NaN rows (must be done per experiment because different feats → different NaN patterns)
    tr = train_df.dropna(subset=drop_subset)
    vl = val_df  .dropna(subset=drop_subset)
    te = test_df .dropna(subset=drop_subset)

    X_tr = tr[available].astype("float32")
    y_tr = tr[TARGET_COL].astype(int)
    X_vl = vl[available].astype("float32")
    y_vl = vl[TARGET_COL].astype(int)
    X_te = te[available].astype("float32")
    y_te = te[TARGET_COL].astype(int)

    model = train_model(X_tr, y_tr, X_vl, y_vl, label)

    y_prob  = model.predict_proba(X_te)[:, 1]
    roc     = roc_auc_score(y_te, y_prob)
    prec_c, rec_c, _ = precision_recall_curve(y_te, y_prob)
    pr      = auc(rec_c, prec_c)

    # Top-5 features by gain
    importances = model.feature_importances_
    top5_idx    = np.argsort(importances)[::-1][:5]
    top5        = [(available[i], round(importances[i], 4)) for i in top5_idx]

    return {
        "label"         : label,
        "features"      : available,
        "n_features"    : len(available),
        "best_iteration": model.best_iteration,
        "roc_auc"       : round(roc, 4),
        "pr_auc"        : round(pr,  4),
        "top5"          : top5,
        "model"         : model,
        "X_test"        : X_te,
    }


# ---------------------------------------------------------------------------
# Print comparison table
# ---------------------------------------------------------------------------

def print_comparison(results: list):
    print("\n" + "=" * 72)
    print("  ABLATION COMPARISON — hl_range_pct")
    print("=" * 72)
    header = f"{'Experiment':<28} {'Feats':>5} {'BestIter':>8} {'ROC-AUC':>8} {'PR-AUC':>7}"
    print(header)
    print("-" * 72)
    for r in results:
        print(f"{r['label']:<28} {r['n_features']:>5} {r['best_iteration']:>8} "
              f"{r['roc_auc']:>8.4f} {r['pr_auc']:>7.4f}")

    print("\n── Top-5 Features by Gain ─────────────────────────────────────────")
    for r in results:
        print(f"\n  {r['label']}")
        for rank, (feat, score) in enumerate(r["top5"], 1):
            marker = " ◄ hl_range_pct" if feat == "hl_range_pct" else (
                     " ◄ LAG version" if feat == "hl_range_pct_lag1" else "")
            print(f"    {rank}. {feat:<28} {score:.4f}{marker}")

    # Delta vs baseline
    base_roc = results[0]["roc_auc"]
    base_pr  = results[0]["pr_auc"]
    print("\n── Delta vs Baseline ──────────────────────────────────────────────")
    for r in results[1:]:
        d_roc = r["roc_auc"] - base_roc
        d_pr  = r["pr_auc"]  - base_pr
        sign_roc = "+" if d_roc >= 0 else ""
        sign_pr  = "+" if d_pr  >= 0 else ""
        print(f"  {r['label']:<28}  ΔROC {sign_roc}{d_roc:+.4f}   ΔPR {sign_pr}{d_pr:+.4f}")

    print("\n── Interpretation Guide ───────────────────────────────────────────")
    print("  ΔROC ≤ -0.03  : removing/lagging the feature loses real signal")
    print("  ΔROC ≈  0     : feature is noise / model compensates with others")
    print("  ΔROC ≥ +0.01  : feature was hurting  (unlikely but possible)")
    print()
    remove_r = next(r for r in results if "Remove" in r["label"])
    lag_r    = next(r for r in results if "Lag"    in r["label"])
    d_remove = remove_r["roc_auc"] - base_roc
    d_lag    = lag_r["roc_auc"]    - base_roc

    if d_lag < -0.03 and d_remove < -0.03:
        verdict = ("⚠  POSSIBLE LEAKAGE — today's hl_range_pct is significantly "
                   "better than its lagged version AND its removal hurts badly. "
                   "Audit whether hl_range_pct encodes same-day or future price info.")
    elif d_remove < -0.03 and abs(d_lag) < 0.015:
        verdict = ("✓  GENUINE SIGNAL — removal hurts but the lagged version "
                   "performs nearly as well. hl_range_pct is informative and "
                   "not leaking. Consider adding more volatility-based features.")
    elif abs(d_remove) < 0.015:
        verdict = ("～  WEAK CONTRIBUTION — removing hl_range_pct barely changes "
                   "performance. The model is compensating via correlated features. "
                   "Dropping it may reduce over-fitting noise.")
    else:
        verdict = ("?  MIXED — review top-5 features after removal to understand "
                   "what substituted for hl_range_pct.")

    print(f"  Auto-verdict: {verdict}")
    print("=" * 72)


# ---------------------------------------------------------------------------
# Comparison plot
# ---------------------------------------------------------------------------

def plot_comparison(results: list, output_dir: str):
    n_exp = len(results)
    fig, axes = plt.subplots(1, n_exp, figsize=(6 * n_exp, 7), sharey=False)
    fig.suptitle(
        "A1 Ablation — hl_range_pct Feature Importance Comparison\n"
        "(gain score, top-10 features per experiment)",
        fontsize=12, fontweight="bold",
    )

    for ax, r in zip(axes, results):
        model  = r["model"]
        feats  = r["features"]
        imps   = model.feature_importances_
        top_n  = min(10, len(feats))
        idx    = np.argsort(imps)[-top_n:]
        labels = np.array(feats)[idx]
        colors = [
            "#e05c5c" if f == "hl_range_pct" else
            "#e09c5c" if f == "hl_range_pct_lag1" else
            "steelblue"
            for f in labels
        ]
        ax.barh(labels, imps[idx], color=colors, edgecolor="white")
        ax.set_title(
            f"{r['label']}\nROC-AUC={r['roc_auc']:.4f}  PR-AUC={r['pr_auc']:.4f}",
            fontsize=10,
        )
        ax.set_xlabel("Gain score")

    plt.tight_layout()
    path = os.path.join(output_dir, "ablation_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"\nPlot saved : {path}")


# ---------------------------------------------------------------------------
# Save CSV
# ---------------------------------------------------------------------------

def save_csv(results: list, output_dir: str):
    rows = []
    for r in results:
        row = {
            "experiment"    : r["label"],
            "n_features"    : r["n_features"],
            "best_iteration": r["best_iteration"],
            "roc_auc"       : r["roc_auc"],
            "pr_auc"        : r["pr_auc"],
        }
        for rank, (feat, score) in enumerate(r["top5"], 1):
            row[f"top{rank}_feat"]  = feat
            row[f"top{rank}_score"] = score
        rows.append(row)

    path = os.path.join(output_dir, "ablation_results.csv")
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"CSV saved  : {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── 1. Load ────────────────────────────────────────────────────────────
    print(f"\nLoading: {PARQUET_FILE}")
    df = pd.read_parquet(PARQUET_FILE)
    df["date"] = pd.to_datetime(df["date"])
    print(f"Shape: {df.shape}   |   Symbols: {df['symbol'].nunique():,}")

    # ── 2. Build ALL features (all three experiments use the same enriched df)
    print("\nBuilding features …")
    df = build_features(df)

    # ── 3. Compute chronological split ONCE (same splits for all experiments)
    train_df, val_df, test_df = time_split(df, TRAIN_PCT, VAL_PCT)
    print(f"\nSplit  →  train={len(train_df):,}  val={len(val_df):,}  test={len(test_df):,} rows")

    # ── 4. Define feature sets for each experiment ─────────────────────────
    feats_without = [c for c in BASE_FEATURE_COLS if c != "hl_range_pct"]
    feats_lag     = [
        "hl_range_pct_lag1" if c == "hl_range_pct" else c
        for c in BASE_FEATURE_COLS
    ]

    experiments = [
        ("Exp1 — Baseline (with hl_range_pct)",  BASE_FEATURE_COLS),
        ("Exp2 — Remove hl_range_pct",            feats_without),
        ("Exp3 — Lag hl_range_pct by 1 day",      feats_lag),
    ]

    # ── 5. Run experiments ─────────────────────────────────────────────────
    results = []
    print("\n" + "=" * 60)
    print("  RUNNING ABLATION EXPERIMENTS")
    print("=" * 60)
    for label, feats in experiments:
        r = run_experiment(df, feats, label, train_df, val_df, test_df)
        results.append(r)

    # ── 6. Report ─────────────────────────────────────────────────────────
    print_comparison(results)
    plot_comparison(results, OUTPUT_DIR)
    save_csv(results, OUTPUT_DIR)

    print(f"\nAll outputs saved to: {OUTPUT_DIR}")


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    main()
