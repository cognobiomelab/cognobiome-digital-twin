"""
train_all_models.py
-------------------
Self-contained Multi-Model Training & Benchmark Runner for all datasets
located inside the central 'extracted_data/' directory.

Runs 5-fold Stratified Cross-Validation + Holdout Test evaluation on:
1. Random Forest
2. Gradient Boosting
3. Extra Trees
4. Regularized Logistic Regression
5. Support Vector Machine (RBF)
6. K-Nearest Neighbors
7. Multi-Layer Perceptron (MLP) Neural Network
"""

import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

def evaluate_cohort(name, cohort_dir):
    clf_dir = os.path.join(cohort_dir, "classification")
    if not os.path.exists(os.path.join(clf_dir, "X_train.csv")):
        return []
        
    X_tr = pd.read_csv(os.path.join(clf_dir, "X_train.csv"), index_col=0)
    X_te = pd.read_csv(os.path.join(clf_dir, "X_test.csv"), index_col=0)
    
    # Find appropriate target file
    target_candidates = [
        "y_spaceflight_train.csv", "y_ibsd_train.csv", "y_stress_train.csv",
        "y_binary_train.csv", "y_train.csv"
    ]
    found_target = None
    for cand in target_candidates:
        if os.path.exists(os.path.join(clf_dir, cand)):
            found_target = cand
            break
            
    if not found_target:
        # Fallback to any y_*_train.csv
        all_y = [f for f in os.listdir(clf_dir) if f.startswith("y_") and f.endswith("_train.csv")]
        if all_y:
            found_target = all_y[0]
            
    if not found_target:
        return []
        
    te_target = found_target.replace("_train.csv", "_test.csv")
    y_tr = pd.read_csv(os.path.join(clf_dir, found_target), index_col=0).values.ravel()
    y_te = pd.read_csv(os.path.join(clf_dir, te_target), index_col=0).values.ravel()
        
    print(f"\n=======================================================")
    print(f"EVALUATING: {name}")
    print(f"Train samples: {len(X_tr)} | Test samples: {len(X_te)} | Features: {X_tr.shape[1]}")
    print(f"=======================================================")
    
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
        "Extra Trees": ExtraTreesClassifier(n_estimators=100, random_state=42),
        "Logistic Regression": Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))]),
        "Support Vector Machine": Pipeline([("scaler", StandardScaler()), ("clf", SVC(probability=True, random_state=42))]),
        "K-Nearest Neighbors": Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=min(5, len(X_tr)-1)))]),
        "MLP Neural Net": Pipeline([("scaler", StandardScaler()), ("clf", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42))])
    }
    
    results = []
    cv_splits = min(5, min(np.bincount(y_tr.astype(int))))
    cv = StratifiedKFold(n_splits=max(2, cv_splits), shuffle=True, random_state=42)
    
    for m_name, model in models.items():
        try:
            cv_scores = cross_val_score(model, X_tr, y_tr, cv=cv, scoring="accuracy")
            model.fit(X_tr, y_tr)
            preds = model.predict(X_te)
            test_acc = accuracy_score(y_te, preds)
            f1 = f1_score(y_te, preds, average="weighted", zero_division=0)
            
            print(f"  {m_name:<24} | Test Acc: {test_acc*100:5.1f}% | CV Acc: {cv_scores.mean()*100:5.1f}% +/- {cv_scores.std()*100:4.1f}% | F1: {f1:.3f}")
            results.append({
                "Cohort": name,
                "Model": m_name,
                "Test_Accuracy": round(test_acc, 4),
                "CV_Accuracy_Mean": round(cv_scores.mean(), 4),
                "CV_Accuracy_Std": round(cv_scores.std(), 4),
                "F1_Score": round(f1, 4)
            })
        except Exception as e:
            print(f"  {m_name:<24} | Error: {e}")
            
    return results

def main():
    print("===============================================================")
    print("CognoBiome AI: Multi-Cohort Central Training Suite")
    print(f"Base Directory: {CURRENT_DIR}")
    print("===============================================================")
    
    cohorts = [d for d in os.listdir(CURRENT_DIR) if os.path.isdir(os.path.join(CURRENT_DIR, d))]
    cohorts.sort()
    
    all_res = []
    for c in cohorts:
        c_dir = os.path.join(CURRENT_DIR, c)
        res = evaluate_cohort(c, c_dir)
        all_res.extend(res)
        
    if all_res:
        df = pd.DataFrame(all_res)
        out_csv = os.path.join(CURRENT_DIR, "central_benchmark_results.csv")
        df.to_csv(out_csv, index=False)
        print(f"\n[+] Saved consolidated benchmark results to: {out_csv}")

if __name__ == "__main__":
    main()