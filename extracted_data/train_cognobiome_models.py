"""
train_cognobiome_models.py
==========================
Comprehensive Multi-Paradigm Training Pipeline for CognoBiome Extracted Data.

Covers:
  1. Classification   — 9 models + Stacking Ensemble with Stratified K-Fold CV
  2. Regression        — 6 models for continuous targets (Shannon, age, duration)
  3. Feature Importance — Permutation importance + optional SHAP explanations
  4. Cross-Cohort Transfer Learning — Train on one cohort, test on another
  5. Consolidated Reporting — CSV exports + publication-quality summary tables

Usage:
    python extracted_data/train_cognobiome_models.py

Author: CognoBiome Digital Twin Pipeline (2026)
"""

from __future__ import annotations

import os
import sys
import time
import json
import warnings
import traceback
from datetime import datetime
from typing import Dict, List, Tuple, Optional

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats

# ─── sklearn ────────────────────────────────────────────────────────
from sklearn.model_selection import (
    StratifiedKFold, KFold, cross_val_score,
    cross_val_predict, RepeatedStratifiedKFold,
)
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, roc_auc_score, f1_score, balanced_accuracy_score,
    classification_report, confusion_matrix,
    mean_squared_error, mean_absolute_error, r2_score,
)
from sklearn.linear_model import LogisticRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier,
    RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor,
    StackingClassifier, AdaBoostClassifier,
    VotingClassifier,
)
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.inspection import permutation_importance
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif

# ─── XGBoost (graceful fallback) ────────────────────────────────────
try:
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

# ─── SHAP (optional) ────────────────────────────────────────────────
try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

# ═══════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(CURRENT_DIR, "training_results")

DATASETS = [
    "DS01_IBS_Stress",
    "DS02_Military_Deployment",
    "DS03_Insomnia_CrossCohort",
    "DS07_Insomnia_China",
    "DS09_NASA_Spaceflight_Animal",
    "DS11_Insomnia_OlderAdults",
    "DS12_Sleep_Quality",
    "DS13_Sleep_Deprivation_FMT",
]

# Preferred binary classification target per dataset
PREFERRED_CLF_TARGET = {
    "DS01_IBS_Stress":             "y_ibsd",
    "DS02_Military_Deployment":    "y_binary",
    "DS03_Insomnia_CrossCohort":   "y",          # insomnia vs healthy
    "DS07_Insomnia_China":         "y",
    "DS09_NASA_Spaceflight_Animal":"y_spaceflight",
    "DS11_Insomnia_OlderAdults":   "y",
    "DS12_Sleep_Quality":          "y",
    "DS13_Sleep_Deprivation_FMT":  "y_binary",
}

# Cross-cohort transfer pairs (train→test) — biologically meaningful
TRANSFER_PAIRS = [
    ("DS03_Insomnia_CrossCohort", "DS07_Insomnia_China"),
    ("DS07_Insomnia_China", "DS03_Insomnia_CrossCohort"),
    ("DS03_Insomnia_CrossCohort", "DS11_Insomnia_OlderAdults"),
    ("DS03_Insomnia_CrossCohort", "DS12_Sleep_Quality"),
]

RANDOM_STATE = 42
N_CV_FOLDS = 5


# ═══════════════════════════════════════════════════════════════════
# UTILITY FUNCTIONS
# ═══════════════════════════════════════════════════════════════════
def _banner(text: str, char: str = "=", width: int = 78):
    print(f"\n{char * width}")
    print(f"  {text}")
    print(f"{char * width}")


def _load_classification(ds_name: str) -> Optional[Tuple[pd.DataFrame, pd.DataFrame,
                                                          np.ndarray, np.ndarray, str]]:
    """Load classification X_train, X_test, y_train, y_test for a dataset."""
    clf_dir = os.path.join(CURRENT_DIR, ds_name, "classification")
    if not os.path.isdir(clf_dir):
        return None

    xt_path = os.path.join(clf_dir, "X_train.csv")
    xte_path = os.path.join(clf_dir, "X_test.csv")
    if not os.path.exists(xt_path) or not os.path.exists(xte_path):
        return None

    X_train = pd.read_csv(xt_path, index_col=0)
    X_test = pd.read_csv(xte_path, index_col=0)

    # Find the preferred target
    pref = PREFERRED_CLF_TARGET.get(ds_name, "y")
    train_file = f"{pref}_train.csv"
    test_file = f"{pref}_test.csv"

    if not os.path.exists(os.path.join(clf_dir, train_file)):
        # Fallback: search for any y_*_train.csv
        candidates = [f for f in os.listdir(clf_dir) if f.startswith("y_") and f.endswith("_train.csv")]
        if not candidates:
            return None
        train_file = candidates[0]
        test_file = train_file.replace("_train.csv", "_test.csv")

    y_train = pd.read_csv(os.path.join(clf_dir, train_file), index_col=0).values.ravel()
    y_test = pd.read_csv(os.path.join(clf_dir, test_file), index_col=0).values.ravel()

    # Encode string labels to ints if needed
    if y_train.dtype.kind in ("U", "S", "O"):
        le = LabelEncoder()
        y_train = le.fit_transform(y_train)
        y_test = le.transform(y_test)

    target_name = train_file.replace("_train.csv", "")
    return X_train, X_test, y_train, y_test, target_name


def _load_regression(ds_name: str) -> List[Tuple[pd.DataFrame, pd.DataFrame,
                                                   np.ndarray, np.ndarray, str]]:
    """Load all regression targets for a dataset."""
    reg_dir = os.path.join(CURRENT_DIR, ds_name, "regression")
    if not os.path.isdir(reg_dir):
        return []

    xt_path = os.path.join(reg_dir, "X_train.csv")
    xte_path = os.path.join(reg_dir, "X_test.csv")
    if not os.path.exists(xt_path) or not os.path.exists(xte_path):
        return []

    X_train = pd.read_csv(xt_path, index_col=0)
    X_test = pd.read_csv(xte_path, index_col=0)

    results = []
    y_files = [f for f in os.listdir(reg_dir) if f.startswith("y_") and f.endswith("_train.csv")]
    for yf in y_files:
        yte_file = yf.replace("_train.csv", "_test.csv")
        if not os.path.exists(os.path.join(reg_dir, yte_file)):
            continue
        y_tr = pd.read_csv(os.path.join(reg_dir, yf), index_col=0).values.ravel()
        y_te = pd.read_csv(os.path.join(reg_dir, yte_file), index_col=0).values.ravel()
        target_name = yf.replace("_train.csv", "")
        results.append((X_train.copy(), X_test.copy(), y_tr, y_te, target_name))

    return results


def _load_all_samples(ds_name: str, task: str = "classification") -> Optional[Tuple[pd.DataFrame, np.ndarray]]:
    """Load X_all, y_all for a dataset (used for cross-cohort transfer)."""
    task_dir = os.path.join(CURRENT_DIR, ds_name, task)
    x_all = os.path.join(task_dir, "X_all.csv")
    if not os.path.exists(x_all):
        return None

    X = pd.read_csv(x_all, index_col=0)

    pref = PREFERRED_CLF_TARGET.get(ds_name, "y")
    y_all_file = f"{pref}_all.csv"
    if not os.path.exists(os.path.join(task_dir, y_all_file)):
        candidates = [f for f in os.listdir(task_dir) if f.startswith("y_") and f.endswith("_all.csv")]
        if not candidates:
            return None
        y_all_file = candidates[0]

    y = pd.read_csv(os.path.join(task_dir, y_all_file), index_col=0).values.ravel()
    if y.dtype.kind in ("U", "S", "O"):
        le = LabelEncoder()
        y = le.fit_transform(y)
    return X, y


# ═══════════════════════════════════════════════════════════════════
# 1. CLASSIFICATION PIPELINE
# ═══════════════════════════════════════════════════════════════════
def _build_classifiers(n_train: int) -> Dict[str, object]:
    """Build a dictionary of classification models, tuned for small cohorts."""
    n_neighbors = min(5, max(1, n_train - 1))

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=None, min_samples_leaf=2,
            class_weight="balanced", random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, max_depth=3, learning_rate=0.08,
            subsample=0.8, random_state=RANDOM_STATE),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=200, min_samples_leaf=2,
            class_weight="balanced", random_state=RANDOM_STATE),
        "AdaBoost": AdaBoostClassifier(
            n_estimators=100, learning_rate=0.1, random_state=RANDOM_STATE),
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                max_iter=2000, C=0.5, penalty="l2",
                class_weight="balanced", random_state=RANDOM_STATE))
        ]),
        "SVM (RBF)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(probability=True, class_weight="balanced",
                        random_state=RANDOM_STATE))
        ]),
        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=n_neighbors, weights="distance"))
        ]),
        "MLP Neural Net": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(
                hidden_layer_sizes=(128, 64, 32), max_iter=800,
                early_stopping=True, validation_fraction=0.15,
                alpha=0.01, random_state=RANDOM_STATE))
        ]),
    }

    if HAS_XGB:
        models["XGBoost"] = XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.08,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric="logloss", verbosity=0,
            use_label_encoder=False, random_state=RANDOM_STATE)

    return models


def run_classification(ds_name: str) -> List[Dict]:
    """Run full classification benchmark on a single dataset."""
    data = _load_classification(ds_name)
    if data is None:
        print(f"  [SKIP] {ds_name}: no classification data found")
        return []

    X_train, X_test, y_train, y_test, target_name = data
    n_classes = len(np.unique(y_train))
    min_class = min(np.bincount(y_train.astype(int)))

    _banner(f"{ds_name} — Classification ({target_name})")
    print(f"  Train: {len(X_train)} | Test: {len(X_test)} | Features: {X_train.shape[1]} | "
          f"Classes: {n_classes} | Min-class: {min_class}")

    # Adaptive CV splits
    cv_folds = min(N_CV_FOLDS, min_class)
    cv_folds = max(2, cv_folds)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)

    models = _build_classifiers(len(X_train))

    # Add stacking ensemble (only if enough samples)
    if len(X_train) >= 20 and min_class >= 3:
        stack = StackingClassifier(
            estimators=[
                ("rf", RandomForestClassifier(
                    n_estimators=100, class_weight="balanced", random_state=RANDOM_STATE)),
                ("gb", GradientBoostingClassifier(
                    n_estimators=100, max_depth=3, random_state=RANDOM_STATE)),
                ("lr", Pipeline([
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(
                        max_iter=2000, C=0.5, class_weight="balanced",
                        random_state=RANDOM_STATE))
                ])),
            ],
            final_estimator=LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            cv=min(3, min_class),
            stack_method="predict_proba",
        )
        models["Stacking Ensemble"] = stack

    results = []
    print(f"\n  {'Model':<24} {'Test Acc':>9} {'Bal Acc':>9} {'CV Acc':>9} "
          f"{'CV+/-Std':>9} {'F1':>7} {'AUC':>7}")
    print(f"  {'---'*24}")

    for m_name, model in models.items():
        try:
            t0 = time.time()

            # Cross-validation
            cv_scores = cross_val_score(model, X_train, y_train, cv=cv,
                                        scoring="accuracy", n_jobs=-1)

            # Fit on full training set
            model.fit(X_train, y_train)
            preds = model.predict(X_test)

            test_acc = accuracy_score(y_test, preds)
            bal_acc = balanced_accuracy_score(y_test, preds)
            f1 = f1_score(y_test, preds, average="weighted", zero_division=0)

            # AUC (binary only or OVR)
            auc = np.nan
            if hasattr(model, "predict_proba"):
                try:
                    proba = model.predict_proba(X_test)
                    if n_classes == 2:
                        auc = roc_auc_score(y_test, proba[:, 1])
                    else:
                        auc = roc_auc_score(y_test, proba, multi_class="ovr", average="weighted")
                except Exception:
                    pass

            elapsed = time.time() - t0
            auc_str = f"{auc:.3f}" if not np.isnan(auc) else "  n/a"

            print(f"  {m_name:<24} {test_acc*100:8.1f}% {bal_acc*100:8.1f}% "
                  f"{cv_scores.mean()*100:8.1f}% {cv_scores.std()*100:7.1f}% "
                  f"{f1:6.3f} {auc_str:>7}   ({elapsed:.1f}s)")

            results.append({
                "Cohort": ds_name, "Target": target_name, "Task": "Classification",
                "Model": m_name,
                "Test_Accuracy": round(test_acc, 4),
                "Balanced_Accuracy": round(bal_acc, 4),
                "CV_Accuracy_Mean": round(cv_scores.mean(), 4),
                "CV_Accuracy_Std": round(cv_scores.std(), 4),
                "F1_Score": round(f1, 4),
                "AUC_ROC": round(auc, 4) if not np.isnan(auc) else None,
                "N_Train": len(X_train), "N_Test": len(X_test),
                "N_Features": X_train.shape[1], "N_Classes": n_classes,
                "Time_s": round(elapsed, 2),
            })
        except Exception as e:
            print(f"  {m_name:<24} ERROR: {e}")

    return results


# ═══════════════════════════════════════════════════════════════════
# 2. REGRESSION PIPELINE
# ═══════════════════════════════════════════════════════════════════
def _build_regressors() -> Dict[str, object]:
    models = {
        "Random Forest": RandomForestRegressor(
            n_estimators=200, min_samples_leaf=2, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=150, max_depth=3, learning_rate=0.08,
            subsample=0.8, random_state=RANDOM_STATE),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=200, min_samples_leaf=2, random_state=RANDOM_STATE),
        "Ridge Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("reg", Ridge(alpha=1.0))
        ]),
        "ElasticNet": Pipeline([
            ("scaler", StandardScaler()),
            ("reg", ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=2000,
                               random_state=RANDOM_STATE))
        ]),
        "MLP Regressor": Pipeline([
            ("scaler", StandardScaler()),
            ("reg", MLPRegressor(
                hidden_layer_sizes=(128, 64), max_iter=800,
                early_stopping=True, alpha=0.01, random_state=RANDOM_STATE))
        ]),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBRegressor(
            n_estimators=200, max_depth=4, learning_rate=0.08,
            subsample=0.8, colsample_bytree=0.8, verbosity=0,
            random_state=RANDOM_STATE)
    return models


def run_regression(ds_name: str) -> List[Dict]:
    """Run regression benchmark on all continuous targets of a dataset."""
    tasks = _load_regression(ds_name)
    if not tasks:
        return []

    all_results = []
    for X_train, X_test, y_train, y_test, target_name in tasks:
        _banner(f"{ds_name} — Regression ({target_name})", char="-")
        print(f"  Train: {len(X_train)} | Test: {len(X_test)} | "
              f"Target range: [{y_train.min():.2f}, {y_train.max():.2f}]")

        cv_folds = min(N_CV_FOLDS, len(X_train))
        cv_folds = max(2, cv_folds)
        cv = KFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)

        models = _build_regressors()

        print(f"\n  {'Model':<24} {'Test R2':>9} {'Test MAE':>10} {'Test RMSE':>10} "
              f"{'CV R2':>9} {'CV+/-Std':>9}")
        print(f"  {'---'*24}")

        for m_name, model in models.items():
            try:
                t0 = time.time()
                cv_scores = cross_val_score(model, X_train, y_train, cv=cv,
                                            scoring="r2", n_jobs=-1)
                model.fit(X_train, y_train)
                preds = model.predict(X_test)

                r2 = r2_score(y_test, preds)
                mae = mean_absolute_error(y_test, preds)
                rmse = np.sqrt(mean_squared_error(y_test, preds))
                elapsed = time.time() - t0

                print(f"  {m_name:<24} {r2:8.3f} {mae:9.3f} {rmse:9.3f} "
                      f"{cv_scores.mean():8.3f} {cv_scores.std():8.3f}   ({elapsed:.1f}s)")

                all_results.append({
                    "Cohort": ds_name, "Target": target_name, "Task": "Regression",
                    "Model": m_name,
                    "Test_R2": round(r2, 4),
                    "Test_MAE": round(mae, 4),
                    "Test_RMSE": round(rmse, 4),
                    "CV_R2_Mean": round(cv_scores.mean(), 4),
                    "CV_R2_Std": round(cv_scores.std(), 4),
                    "N_Train": len(X_train), "N_Test": len(X_test),
                    "N_Features": X_train.shape[1],
                    "Time_s": round(elapsed, 2),
                })
            except Exception as e:
                print(f"  {m_name:<24} ERROR: {e}")

    return all_results


# ═══════════════════════════════════════════════════════════════════
# 3. FEATURE IMPORTANCE & SHAP EXPLANATIONS
# ═══════════════════════════════════════════════════════════════════
def run_feature_importance(ds_name: str, top_k: int = 20) -> Optional[pd.DataFrame]:
    """Extract feature importance from the best RF/GB model for a dataset."""
    data = _load_classification(ds_name)
    if data is None:
        return None

    X_train, X_test, y_train, y_test, target_name = data
    feature_names = list(X_train.columns)

    _banner(f"{ds_name} — Feature Importance ({target_name})", char="-")

    # Fit a Gradient Boosting model
    model = GradientBoostingClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.08,
        subsample=0.8, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)

    # 1) Gini / split importance
    gini_imp = model.feature_importances_

    # 2) Permutation importance on held-out test set
    perm = permutation_importance(
        model, X_test, y_test, n_repeats=15, random_state=RANDOM_STATE, n_jobs=-1)
    perm_imp = perm.importances_mean

    # 3) SHAP (if available)
    shap_imp = np.zeros(len(feature_names))
    if HAS_SHAP:
        try:
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(X_test)
            if isinstance(sv, list):
                # Multi-class: average absolute SHAP across classes
                shap_imp = np.mean([np.abs(s).mean(axis=0) for s in sv], axis=0)
            else:
                shap_imp = np.abs(sv).mean(axis=0)
        except Exception as e:
            print(f"  SHAP failed: {e}")

    df = pd.DataFrame({
        "feature": feature_names,
        "gini_importance": gini_imp,
        "permutation_importance": perm_imp,
        "shap_importance": shap_imp,
    })

    # Composite rank
    for col in ["gini_importance", "permutation_importance", "shap_importance"]:
        df[f"rank_{col}"] = df[col].rank(ascending=False)
    df["mean_rank"] = df[[c for c in df.columns if c.startswith("rank_")]].mean(axis=1)
    df = df.sort_values("mean_rank").reset_index(drop=True)

    print(f"\n  Top {top_k} features (by composite rank):")
    print(f"  {'Rank':<6} {'Feature':<16} {'Gini':>8} {'Perm':>8} {'SHAP':>8}")
    print(f"  {'---'*16}")
    for i, row in df.head(top_k).iterrows():
        print(f"  {i+1:<6} {row['feature']:<16} {row['gini_importance']:7.4f} "
              f"{row['permutation_importance']:7.4f} {row['shap_importance']:7.4f}")

    # Save
    out_path = os.path.join(OUTPUT_DIR, f"{ds_name}_feature_importance.csv")
    df.to_csv(out_path, index=False)
    print(f"\n  -> Saved to {os.path.basename(out_path)}")

    return df


# ═══════════════════════════════════════════════════════════════════
# 4. CROSS-COHORT TRANSFER LEARNING
# ═══════════════════════════════════════════════════════════════════
def run_transfer_learning() -> List[Dict]:
    """Train on one cohort and test on another to evaluate generalizability."""
    _banner("CROSS-COHORT TRANSFER LEARNING")
    results = []

    for source_ds, target_ds in TRANSFER_PAIRS:
        src = _load_all_samples(source_ds)
        tgt = _load_all_samples(target_ds)
        if src is None or tgt is None:
            print(f"  [SKIP] {source_ds} -> {target_ds}: data not available")
            continue

        X_src, y_src = src
        X_tgt, y_tgt = tgt

        # Align feature columns
        shared_cols = list(set(X_src.columns) & set(X_tgt.columns))
        shared_cols.sort()
        if len(shared_cols) < 50:
            print(f"  [SKIP] {source_ds} -> {target_ds}: only {len(shared_cols)} shared features")
            continue

        X_src = X_src[shared_cols]
        X_tgt = X_tgt[shared_cols]

        # Ensure binary labels
        if len(np.unique(y_src)) != 2 or len(np.unique(y_tgt)) != 2:
            print(f"  [SKIP] {source_ds} -> {target_ds}: not binary classification")
            continue

        print(f"\n  {source_ds} (n={len(X_src)}) -> {target_ds} (n={len(X_tgt)}) "
              f"| {len(shared_cols)} features")

        models = {
            "Logistic Regression": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=2000, C=0.5,
                                           class_weight="balanced",
                                           random_state=RANDOM_STATE))
            ]),
            "Random Forest": RandomForestClassifier(
                n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE),
            "Gradient Boosting": GradientBoostingClassifier(
                n_estimators=150, max_depth=3, random_state=RANDOM_STATE),
        }
        if HAS_XGB:
            models["XGBoost"] = XGBClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.08,
                eval_metric="logloss", verbosity=0,
                use_label_encoder=False, random_state=RANDOM_STATE)

        for m_name, model in models.items():
            try:
                model.fit(X_src, y_src)
                preds = model.predict(X_tgt)
                acc = accuracy_score(y_tgt, preds)
                bal_acc = balanced_accuracy_score(y_tgt, preds)
                f1 = f1_score(y_tgt, preds, average="weighted", zero_division=0)

                auc = np.nan
                if hasattr(model, "predict_proba"):
                    try:
                        proba = model.predict_proba(X_tgt)
                        auc = roc_auc_score(y_tgt, proba[:, 1])
                    except Exception:
                        pass

                auc_str = f"{auc:.3f}" if not np.isnan(auc) else "n/a"
                print(f"    {m_name:<24} Acc: {acc*100:5.1f}%  Bal: {bal_acc*100:5.1f}%  "
                      f"F1: {f1:.3f}  AUC: {auc_str}")

                results.append({
                    "Source": source_ds, "Target": target_ds,
                    "Model": m_name, "Task": "Transfer",
                    "Test_Accuracy": round(acc, 4),
                    "Balanced_Accuracy": round(bal_acc, 4),
                    "F1_Score": round(f1, 4),
                    "AUC_ROC": round(auc, 4) if not np.isnan(auc) else None,
                    "N_Source": len(X_src), "N_Target": len(X_tgt),
                    "N_Shared_Features": len(shared_cols),
                })
            except Exception as e:
                print(f"    {m_name:<24} ERROR: {e}")

    return results


# ═══════════════════════════════════════════════════════════════════
# 5. SUMMARY REPORT GENERATION
# ═══════════════════════════════════════════════════════════════════
def _generate_summary_report(clf_results: List[Dict], reg_results: List[Dict],
                              transfer_results: List[Dict]):
    """Generate a consolidated Markdown summary report."""
    report_path = os.path.join(OUTPUT_DIR, "TRAINING_REPORT.md")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# CognoBiome AI - Comprehensive Training Report\n\n")
        f.write(f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"**Datasets trained**: {len(DATASETS)}\n")
        f.write(f"**XGBoost available**: {'Yes' if HAS_XGB else 'No'}\n")
        f.write(f"**SHAP available**: {'Yes' if HAS_SHAP else 'No'}\n\n")

        # --- Classification Summary ---
        if clf_results:
            f.write("## 1. Classification Results\n\n")
            df = pd.DataFrame(clf_results)

            # Best model per cohort
            f.write("### Best Model per Cohort\n\n")
            f.write("| Cohort | Best Model | Test Acc | Bal Acc | F1 | AUC |\n")
            f.write("|--------|------------|---------|---------|------|------|\n")
            for cohort in df["Cohort"].unique():
                sub = df[df["Cohort"] == cohort]
                best = sub.loc[sub["Balanced_Accuracy"].idxmax()]
                auc_s = f"{best['AUC_ROC']:.3f}" if best["AUC_ROC"] is not None else "n/a"
                f.write(f"| {cohort} | {best['Model']} | "
                        f"{best['Test_Accuracy']*100:.1f}% | "
                        f"{best['Balanced_Accuracy']*100:.1f}% | "
                        f"{best['F1_Score']:.3f} | {auc_s} |\n")

            # Cross-dataset averages
            f.write("\n### Model Performance Averages (across all cohorts)\n\n")
            f.write("| Model | Mean Test Acc | Mean Bal Acc | Mean F1 | Mean CV Acc |\n")
            f.write("|-------|--------------|-------------|---------|------------|\n")
            model_avg = df.groupby("Model").agg({
                "Test_Accuracy": "mean", "Balanced_Accuracy": "mean",
                "F1_Score": "mean", "CV_Accuracy_Mean": "mean"
            }).sort_values("Balanced_Accuracy", ascending=False)
            for model_name, row in model_avg.iterrows():
                f.write(f"| {model_name} | {row['Test_Accuracy']*100:.1f}% | "
                        f"{row['Balanced_Accuracy']*100:.1f}% | "
                        f"{row['F1_Score']:.3f} | {row['CV_Accuracy_Mean']*100:.1f}% |\n")

        # --- Regression Summary ---
        if reg_results:
            f.write("\n## 2. Regression Results\n\n")
            df_r = pd.DataFrame(reg_results)
            f.write("| Cohort | Target | Best Model | Test R2 | MAE | RMSE |\n")
            f.write("|--------|--------|------------|---------|-----|------|\n")
            for (cohort, target), sub in df_r.groupby(["Cohort", "Target"]):
                best = sub.loc[sub["Test_R2"].idxmax()]
                f.write(f"| {cohort} | {target} | {best['Model']} | "
                        f"{best['Test_R2']:.3f} | {best['Test_MAE']:.3f} | "
                        f"{best['Test_RMSE']:.3f} |\n")

        # --- Transfer Learning Summary ---
        if transfer_results:
            f.write("\n## 3. Cross-Cohort Transfer Learning\n\n")
            df_t = pd.DataFrame(transfer_results)
            f.write("| Source -> Target | Best Model | Acc | Bal Acc | F1 | AUC |\n")
            f.write("|----------------|------------|-----|---------|------|------|\n")
            for (src, tgt), sub in df_t.groupby(["Source", "Target"]):
                best = sub.loc[sub["Balanced_Accuracy"].idxmax()]
                auc_s = f"{best['AUC_ROC']:.3f}" if best["AUC_ROC"] is not None else "n/a"
                f.write(f"| {src} -> {tgt} | {best['Model']} | "
                        f"{best['Test_Accuracy']*100:.1f}% | "
                        f"{best['Balanced_Accuracy']*100:.1f}% | "
                        f"{best['F1_Score']:.3f} | {auc_s} |\n")

        f.write("\n---\n")
        f.write("\n*Report generated by `train_cognobiome_models.py`*\n")

    print(f"\n  -> Markdown report: {os.path.basename(report_path)}")


# ═══════════════════════════════════════════════════════════════════
# MAIN ENTRY POINT
# ═══════════════════════════════════════════════════════════════════
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    start_time = time.time()

    _banner("CognoBiome AI - Comprehensive Multi-Paradigm Training Pipeline")
    print(f"  Data Directory : {CURRENT_DIR}")
    print(f"  Output Directory: {OUTPUT_DIR}")
    print(f"  Datasets       : {len(DATASETS)}")
    print(f"  XGBoost        : {'available' if HAS_XGB else 'not installed'}")
    print(f"  SHAP           : {'available' if HAS_SHAP else 'not installed'}")
    print(f"  Started at     : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # -- Phase 1: Classification --
    all_clf = []
    for ds in DATASETS:
        try:
            results = run_classification(ds)
            all_clf.extend(results)
        except Exception as e:
            print(f"  [ERROR] {ds} classification: {e}")
            traceback.print_exc()

    if all_clf:
        df_clf = pd.DataFrame(all_clf)
        df_clf.to_csv(os.path.join(OUTPUT_DIR, "classification_results.csv"), index=False)
        print(f"\n  -> Classification results saved ({len(df_clf)} rows)")

    # -- Phase 2: Regression --
    all_reg = []
    for ds in DATASETS:
        try:
            results = run_regression(ds)
            all_reg.extend(results)
        except Exception as e:
            print(f"  [ERROR] {ds} regression: {e}")
            traceback.print_exc()

    if all_reg:
        df_reg = pd.DataFrame(all_reg)
        df_reg.to_csv(os.path.join(OUTPUT_DIR, "regression_results.csv"), index=False)
        print(f"\n  -> Regression results saved ({len(df_reg)} rows)")

    # -- Phase 3: Feature Importance --
    _banner("FEATURE IMPORTANCE ANALYSIS")
    for ds in DATASETS:
        try:
            run_feature_importance(ds)
        except Exception as e:
            print(f"  [ERROR] {ds} feature importance: {e}")

    # -- Phase 4: Cross-Cohort Transfer --
    all_transfer = []
    try:
        all_transfer = run_transfer_learning()
    except Exception as e:
        print(f"  [ERROR] transfer learning: {e}")
        traceback.print_exc()

    if all_transfer:
        df_transfer = pd.DataFrame(all_transfer)
        df_transfer.to_csv(os.path.join(OUTPUT_DIR, "transfer_learning_results.csv"), index=False)
        print(f"\n  -> Transfer learning results saved ({len(df_transfer)} rows)")

    # -- Phase 5: Summary Report --
    _banner("GENERATING SUMMARY REPORT")
    try:
        _generate_summary_report(all_clf, all_reg, all_transfer)
    except Exception as e:
        print(f"  [ERROR] report generation: {e}")

    elapsed = time.time() - start_time
    _banner(f"TRAINING COMPLETE - Total time: {elapsed:.1f}s ({elapsed/60:.1f} min)")

    # Final statistics
    n_clf_models = len(all_clf)
    n_reg_models = len(all_reg)
    n_transfer = len(all_transfer)
    print(f"  Classification: {n_clf_models} model x cohort evaluations")
    print(f"  Regression:     {n_reg_models} model x target evaluations")
    print(f"  Transfer:       {n_transfer} cross-cohort evaluations")
    print(f"  Feature imp:    {len(DATASETS)} cohorts analysed")
    print(f"\n  All results saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
