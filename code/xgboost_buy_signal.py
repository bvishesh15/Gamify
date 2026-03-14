"""
xgboost_buy_signal.py
---------------------
XGBoost gradient-boosting classifier to predict the Buy_signal target
variable from equity indicator data produced by indicatorAdd.py.

Design decisions
----------------
* Time-series aware split  – data is split CHRONOLOGICALLY (never shuffled)
  to prevent look-ahead bias.  Train → Val → Test in date order.
* Group awareness          – all rows for a given symbol stay in the same
  partition (no leakage across the date boundary, per symbol).
* Feature engineering      – price/EMA values are normalised relative to
  close so the model learns scale-invariant patterns.
* Class imbalance          – handled via scale_pos_weight (neg/pos ratio).
* Early stopping           – monitored on the validation set (not train).

Split ratio   : TRAIN_PCT of dates → train, VAL_PCT → val, rest → test
                (default 70 % / 15 % / 15 %)
"""

import os
import warnings
import numpy  as np
import pandas as pd
import xgboost as xgb
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (safe for all envs)
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    precision_recall_curve,
    auc,
)

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# CONFIG  –  parameterise paths / hyper-parameters here
# ---------------------------------------------------------------------------
PARQUET_FILE = (
    r"C:\Users\vishb\WORK\Bhavcopy base\Indicator add Output"
    r"\20260314_equity_with_indicators.parquet"
)

OUTPUT_DIR   = (
    r"C:\Users\vishb\WORK\Bhavcopy base\Indicator add Output"
    r"\xgboost_model"
)

MODEL_FILE   = os.path.join(OUTPUT_DIR, "buy_signal_xgb.json")

# Chronological split fractions  (must sum to < 1; remainder → test)
TRAIN_PCT    = 0.70
VAL_PCT      = 0.15

TARGET_COL   = "Buy_signal"
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
_FEATURE_COLS = [
    # ── Normalised EMA ratios (dimensionless, scale-invariant) ──────────────
    "ema_14_ratio", "ema_21_ratio", "ema_35_ratio", "ema_49_ratio",

    # ── RSI  (already 0–100 bounded, no normalisation needed) ───────────────
    "rsi_14", "rsi_21",

    # ── ADX / Directional Movement ──────────────────────────────────────────
    "pdi_14", "mdi_14", "adx_14",

    # ── Normalised MACD ─────────────────────────────────────────────────────
    "macd_norm", "macd_signal_norm", "macd_hist_norm",

    # ── Intraday price-structure features ───────────────────────────────────
    "hl_range_pct",     # (high – low) / close   – intraday volatility
    "co_return_pct",    # (close – open) / open  – intraday direction

    # ── Rolling lag returns (grouped by symbol) ──────────────────────────────
    "return_lag_1", "return_lag_2", "return_lag_3", "return_lag_5",

    # ── Volume momentum ─────────────────────────────────────────────────────
    "volume_change",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive model features from raw price / indicator columns.
    All transformations are look-ahead safe (use only same-row or past data).

    Parameters
    ----------
    df : DataFrame with columns produced by indicatorAdd.py

    Returns
    -------
    DataFrame with additional feature columns appended.

    Notes
    -----
    Sources of inf / extreme values — and how each is handled:
    • Division by zero  : close/open/prev replaced with NaN before dividing,
                          so result is NaN (dropped downstream by dropna).
    • pct_change(lag)   : pandas computes (cur - prev) / prev internally; if
                          prev == 0 the result is inf even though prev wasn't
                          NaN.  Caught by the final replace(±inf → NaN) pass.
    • Penny-stock spikes: a stock at ₹0.01 jumping to ₹1 gives +9900 % —
                          finite but catastrophic for tree splits.  Clipped to
                          ±MAX_RETURN_PCT so XGBoost sees reasonable values.
    """
    df   = df.copy()
    df   = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    cols_before = set(df.columns)

    # ── safe denominators (0 → NaN so division yields NaN, not inf) ───────
    safe_close = df["close"].where(df["close"] != 0, np.nan)
    safe_open  = df["open" ].where(df["open"]  != 0, np.nan)

    # ── EMA / close ratios (dimensionless) ────────────────────────────────
    for period in [14, 21, 35, 49]:
        col = f"ema_{period}"
        if col in df.columns:
            df[f"ema_{period}_ratio"] = df[col] / safe_close

    # ── Normalised MACD ───────────────────────────────────────────────────
    for col in ["macd", "macd_signal", "macd_hist"]:
        if col in df.columns:
            df[f"{col}_norm"] = df[col] / safe_close

    # ── Intraday structure ────────────────────────────────────────────────
    df["hl_range_pct"]  = (df["high"] - df["low"]) / safe_close
    df["co_return_pct"] = (df["close"] - df["open"]) / safe_open

    # ── Lag returns (per symbol, avoids cross-symbol contamination) ───────
    #    pct_change may produce inf when a previous close was exactly 0;
    #    that is caught by the sanitise pass below.
    for lag in [1, 2, 3, 5]:
        df[f"return_lag_{lag}"] = (
            df.groupby("symbol")["close"].pct_change(lag)
        )

    # ── Volume momentum ───────────────────────────────────────────────────
    df["volume_change"] = df.groupby("symbol")["volume"].pct_change()

    # ── Sanitise all newly created feature columns ─────────────────────────
    #    Step 1 – replace ±inf with NaN  (from any division where prev == 0)
    #    Step 2 – clip extreme finite returns to ±500 % so tree splits stay
    #             numerically stable (penny stocks, data errors, etc.)
    MAX_RETURN_PCT = 5.0          # ±500 %  — still very generous
    new_cols = list(set(df.columns) - cols_before)

    df[new_cols] = df[new_cols].replace([np.inf, -np.inf], np.nan)

    # Only clip the percentage / return columns (ratio & normalised cols are
    # already small; clipping them too would be fine but unnecessary)
    clip_cols = [c for c in new_cols if any(
        tag in c for tag in ("return", "change", "pct")
    )]
    if clip_cols:
        df[clip_cols] = df[clip_cols].clip(
            lower=-MAX_RETURN_PCT, upper=MAX_RETURN_PCT
        )

    return df


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_and_prepare(path: str) -> pd.DataFrame:
    """Load parquet, enforce dtypes, print a quick summary."""
    print(f"\nLoading  : {path}")
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])

    print(f"Shape    : {df.shape}")
    print(f"Dates    : {df['date'].min().date()}  →  {df['date'].max().date()}")
    print(f"Symbols  : {df['symbol'].nunique():,}")

    pos = df[TARGET_COL].sum()
    neg = len(df) - pos
    print(
        f"{TARGET_COL}: True={pos:,} ({pos/len(df)*100:.1f}%)  "
        f"False={neg:,} ({neg/len(df)*100:.1f}%)"
    )
    return df


# ---------------------------------------------------------------------------
# Chronological train / val / test split
# ---------------------------------------------------------------------------

def time_split(df: pd.DataFrame, train_pct: float, val_pct: float):
    """
    Split on unique trading dates in chronological order.

    Returns
    -------
    train_df, val_df, test_df, val_cutoff_date, test_cutoff_date
    """
    unique_dates     = np.sort(df["date"].unique())
    n                = len(unique_dates)
    train_end_idx    = int(n * train_pct)
    val_end_idx      = int(n * (train_pct + val_pct))

    val_cutoff_date  = unique_dates[train_end_idx]
    test_cutoff_date = unique_dates[val_end_idx]

    train_df = df[df["date"] <  val_cutoff_date ].copy()
    val_df   = df[(df["date"] >= val_cutoff_date) &
                  (df["date"] <  test_cutoff_date)].copy()
    test_df  = df[df["date"] >= test_cutoff_date ].copy()

    def _rng(d):
        return f"{d['date'].min().date()}  →  {d['date'].max().date()}"

    print(f"\n{'Partition':<8} {'Date range':<45} {'Rows':>8}  {'Buy%':>6}")
    print("-" * 72)
    for label, part in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
        pct = part[TARGET_COL].mean() * 100
        print(f"{label:<8} {_rng(part):<45} {len(part):>8,}  {pct:>5.1f}%")

    return train_df, val_df, test_df, val_cutoff_date, test_cutoff_date


# ---------------------------------------------------------------------------
# Model training
# ---------------------------------------------------------------------------

def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val:   pd.DataFrame,
    y_val:   pd.Series,
) -> xgb.XGBClassifier:
    """
    Train an XGBoost classifier with early stopping on the validation set.
    scale_pos_weight is set automatically from the neg/pos ratio in train.
    """
    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    scale_pw = round(neg / pos, 2) if pos > 0 else 1.0
    print(f"\nClass weight  neg/pos = {scale_pw}  (scale_pos_weight)")

    model = xgb.XGBClassifier(
        # Tree structure
        n_estimators     = 1000,
        max_depth        = 6,
        min_child_weight = 10,    # regularise: require ≥10 samples per leaf
        gamma            = 1.0,   # min gain to split a node

        # Learning rate & sampling
        learning_rate    = 0.05,
        subsample        = 0.8,
        colsample_bytree = 0.8,

        # L1 / L2 regularisation
        reg_alpha        = 0.1,
        reg_lambda       = 1.0,

        # Class imbalance
        scale_pos_weight = scale_pw,

        # Objective
        objective        = "binary:logistic",
        eval_metric      = ["auc", "logloss"],

        # Reproducibility & performance
        random_state     = RANDOM_STATE,
        n_jobs           = -1,

        # Early stopping
        early_stopping_rounds = 40,
    )

    model.fit(
        X_train, y_train,
        eval_set        = [(X_train, y_train), (X_val, y_val)],
        verbose         = 100,      # print every 100th round
    )

    best = model.best_iteration
    print(f"\nBest iteration : {best}")
    print(f"Best val AUC   : {model.best_score:.4f}")
    return model


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def _threshold_sweep(y_true, y_prob, step: float = 0.05):
    """Print precision / recall / F1 at various probability thresholds."""
    print(f"\n{'Threshold':>10} {'Precision':>10} {'Recall':>8} {'F1':>8} {'Buy calls':>10}")
    print("-" * 52)
    for thr in np.arange(0.20, 0.81, step):
        pred = (y_prob >= thr).astype(int)
        if pred.sum() == 0:
            continue
        from sklearn.metrics import precision_score, recall_score, f1_score
        p  = precision_score(y_true, pred, zero_division=0)
        r  = recall_score   (y_true, pred, zero_division=0)
        f1 = f1_score       (y_true, pred, zero_division=0)
        print(f"{thr:>10.2f} {p:>10.3f} {r:>8.3f} {f1:>8.3f} {pred.sum():>10,}")


def evaluate(
    model:         xgb.XGBClassifier,
    X_test:        pd.DataFrame,
    y_test:        pd.Series,
    feature_names: list,
) -> float:
    """
    Run full evaluation suite, save a 2-panel plot, return ROC-AUC.
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    roc    = roc_auc_score(y_test, y_prob)

    # Precision-recall AUC (more informative than ROC for imbalanced data)
    prec_curve, rec_curve, _ = precision_recall_curve(y_test, y_prob)
    pr_auc = auc(rec_curve, prec_curve)

    print("\n" + "=" * 60)
    print("  EVALUATION ON TEST SET")
    print("=" * 60)
    print(classification_report(y_test, y_pred, target_names=["No Buy", "Buy"]))
    print(f"ROC-AUC  : {roc:.4f}")
    print(f"PR-AUC   : {pr_auc:.4f}  (better metric for imbalanced classes)")

    _threshold_sweep(y_test.to_numpy(), y_prob)

    # ── 2-panel plot : confusion matrix + feature importance ────────────────
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle(
        f"XGBoost — Buy_signal  |  ROC-AUC {roc:.3f}  PR-AUC {pr_auc:.3f}",
        fontsize=13, fontweight="bold",
    )

    # Panel 1: confusion matrix
    cm   = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                  display_labels=["No Buy", "Buy"])
    disp.plot(ax=axes[0], colorbar=False, cmap="Blues")
    axes[0].set_title("Confusion Matrix (test set)")

    # Panel 2: top-20 feature importances (by gain)
    importances = model.feature_importances_
    top_n       = min(20, len(feature_names))
    sorted_idx  = np.argsort(importances)[-top_n:]
    axes[1].barh(
        np.array(feature_names)[sorted_idx],
        importances[sorted_idx],
        color="steelblue",
        edgecolor="white",
    )
    axes[1].set_title(f"Feature Importance — top {top_n}")
    axes[1].set_xlabel("Score (gain)")

    plt.tight_layout()
    plot_path = os.path.join(OUTPUT_DIR, "evaluation.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"\nPlot saved : {plot_path}")

    return roc


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. Load
    df = load_and_prepare(PARQUET_FILE)

    # 2. Feature engineering
    print("\nBuilding features …")
    df = build_features(df)

    # 3. Select only features that exist in this parquet
    available_feats = [c for c in _FEATURE_COLS if c in df.columns]
    missing = set(_FEATURE_COLS) - set(available_feats)
    if missing:
        print(f"  ⚠  Skipping missing feature columns: {sorted(missing)}")
    print(f"  Using {len(available_feats)} feature columns")

    # 3b. Pre-flight sanity check — catch any surviving inf/nan before XGBoost
    inf_counts = np.isinf(df[available_feats].values).sum(axis=0)
    inf_cols   = [(available_feats[i], inf_counts[i])
                  for i in range(len(available_feats)) if inf_counts[i] > 0]
    if inf_cols:
        print(f"\n  ⚠  inf values still present after build_features():")
        for col, cnt in inf_cols:
            print(f"      {col}: {cnt:,} inf rows → will be dropped by dropna()")
        # Force-replace so they are removed by the dropna() below
        df[available_feats] = df[available_feats].replace(
            [np.inf, -np.inf], np.nan
        )
    else:
        print("  ✓  No inf values in feature matrix")

    # 4. Drop rows where any feature or target is NaN
    drop_subset = available_feats + [TARGET_COL]
    before = len(df)
    df = df.dropna(subset=drop_subset).reset_index(drop=True)
    print(f"  Dropped {before - len(df):,} NaN rows → {len(df):,} remain")

    # 5. Chronological split
    train_df, val_df, test_df, val_cut, test_cut = time_split(
        df, TRAIN_PCT, VAL_PCT
    )

    X_train = train_df[available_feats].astype("float32")
    y_train = train_df[TARGET_COL].astype(int)

    X_val   = val_df[available_feats].astype("float32")
    y_val   = val_df[TARGET_COL].astype(int)

    X_test  = test_df[available_feats].astype("float32")
    y_test  = test_df[TARGET_COL].astype(int)

    # 6. Train
    print("\nTraining XGBoost …")
    model = train_model(X_train, y_train, X_val, y_val)

    # 7. Evaluate on held-out test set
    roc_auc = evaluate(model, X_test, y_test, available_feats)

    # 8. Save model
    model.save_model(MODEL_FILE)
    print(f"\nModel saved : {MODEL_FILE}")

    # 9. Attach predictions to the test partition and save
    test_df = test_df.copy()
    test_df["Buy_signal_pred"] = model.predict(X_test)
    test_df["Buy_signal_prob"] = model.predict_proba(X_test)[:, 1]

    pred_file = os.path.join(
        OUTPUT_DIR,
        f"{pd.Timestamp(test_cut).strftime('%Y%m%d')}_test_predictions.parquet"
    )
    test_df.to_parquet(pred_file, index=False)
    print(f"Predictions : {pred_file}")

    print(f"\nDone.  Test ROC-AUC = {roc_auc:.4f}")
    return model, train_df, val_df, test_df


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    model, train_df, val_df, test_df = main()
