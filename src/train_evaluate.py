import json
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src.config import CLASS_ORDER, MODELS_DIR, RANDOM_SEED, RESULTS_DIR


def _evaluate_model(name, model, X_tr, y_tr, X_te, y_te, cv, mixed_idx):
    t0 = time.perf_counter()
    cv_scores = cross_val_score(model, X_tr, y_tr, cv=cv, scoring="accuracy", n_jobs=-1)
    model.fit(X_tr, y_tr)
    train_s = time.perf_counter() - t0

    t_inf0 = time.perf_counter()
    y_pred = model.predict(X_te)
    y_prob = model.predict_proba(X_te)
    inf_ms = ((time.perf_counter() - t_inf0) / len(X_te)) * 1000.0

    per_class_f1 = f1_score(y_te, y_pred, average=None)
    metrics = {
        "Model": name,
        "Features": int(X_tr.shape[1]),
        "Train_Time_s": round(train_s, 3),
        "Train_Acc": round(accuracy_score(y_tr, model.predict(X_tr)) * 100, 2),
        "CV_Acc_Mean": round(cv_scores.mean() * 100, 2),
        "CV_Acc_Std": round(cv_scores.std() * 100, 2),
        "Test_Acc": round(accuracy_score(y_te, y_pred) * 100, 2),
        "Log_Loss": round(log_loss(y_te, y_prob), 4),
        "Macro_F1": round(f1_score(y_te, y_pred, average="macro"), 4),
        "Mixed_F1": round(float(per_class_f1[mixed_idx]), 4),
        "Latency_ms": round(inf_ms, 4),
    }
    cm = confusion_matrix(y_te, y_pred)
    return metrics, cm, model


def run_training_pipeline(
    features_csv: str | Path,
    results_dir: str | Path = RESULTS_DIR,
    models_dir: str | Path = MODELS_DIR,
    n_rfe_features: int = 8,
    n_perm_repeats: int = 30,
) -> dict:
    res_path = Path(results_dir)
    mod_path = Path(models_dir)
    res_path.mkdir(parents=True, exist_ok=True)
    mod_path.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(features_csv)
    drop_cols = [c for c in ["Fault_Class", "Bearing_ID"] if c in df.columns]
    X = pd.get_dummies(df.drop(columns=drop_cols), columns=["Operating_Condition"], drop_first=False)
    X = X.astype(float)

    le = LabelEncoder()
    le.fit([c for c in CLASS_ORDER if c in df["Fault_Class"].unique()])
    y = le.transform(df["Fault_Class"])
    class_names = list(le.classes_)
    mixed_idx = class_names.index("Mixed Fault") if "Mixed Fault" in class_names else len(class_names) - 1

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_SEED
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    svm_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=RANDOM_SEED)),
    ])
    rf_model = RandomForestClassifier(
        n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=RANDOM_SEED
    )
    xgb_full = XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        eval_metric="mlogloss", n_jobs=-1, random_state=RANDOM_SEED
    )

    max_k = X_train.shape[1]
    k_target = min(n_rfe_features, max_k)
    rfe_curve = []
    selected_cols = list(X_train.columns)

    for k in range(3, max_k + 1):
        rfe_k = RFE(
            estimator=XGBClassifier(
                n_estimators=80, max_depth=5, learning_rate=0.1,
                eval_metric="mlogloss", n_jobs=-1, random_state=RANDOM_SEED
            ),
            n_features_to_select=k,
        )
        rfe_k.fit(X_train, y_train)
        cols_k = list(X_train.columns[rfe_k.support_])
        if k == k_target:
            selected_cols = cols_k

        m_k = XGBClassifier(
            n_estimators=150, max_depth=6, learning_rate=0.1,
            eval_metric="mlogloss", n_jobs=-1, random_state=RANDOM_SEED
        )
        m_k.fit(X_train[cols_k], y_train)
        t0 = time.perf_counter()
        preds_k = m_k.predict(X_test[cols_k])
        lat_k = ((time.perf_counter() - t0) / len(X_test)) * 1000.0
        rfe_curve.append({
            "k": k,
            "Macro_F1": round(f1_score(y_test, preds_k, average="macro"), 4),
            "Mixed_F1": round(float(f1_score(y_test, preds_k, average=None)[mixed_idx]), 4),
            "Latency_ms": round(lat_k, 4),
        })

    xgb_rfe = XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        eval_metric="mlogloss", n_jobs=-1, random_state=RANDOM_SEED
    )

    specs = [
        ("Baseline SVM (RBF)", svm_pipe, X_train, X_test),
        ("Random Forest (200)", rf_model, X_train, X_test),
        ("Full XGBoost", xgb_full, X_train, X_test),
        (f"XGBoost + RFE (Top {k_target})", xgb_rfe, X_train[selected_cols], X_test[selected_cols]),
    ]

    metrics_list, cm_dict = [], {}
    trained_models = {}
    for name, mdl, X_tr_sub, X_te_sub in specs:
        m_dict, cm, fitted = _evaluate_model(name, mdl, X_tr_sub, y_train, X_te_sub, y_test, cv, mixed_idx)
        metrics_list.append(m_dict)
        cm_dict[name] = cm.tolist()
        trained_models[name] = fitted
        safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("+", "plus")
        joblib.dump(fitted, mod_path / f"{safe_name}.joblib")

    proposed_model = trained_models[f"XGBoost + RFE (Top {k_target})"]
    perm = permutation_importance(
        proposed_model,
        X_test[selected_cols],
        y_test,
        scoring="f1_macro",
        n_repeats=n_perm_repeats,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    gain_vals = proposed_model.feature_importances_
    gain_pct = (gain_vals / gain_vals.sum()) * 100.0

    importance_df = pd.DataFrame({
        "Feature": selected_cols,
        "Gain_Importance_Pct": np.round(gain_pct, 2),
        "Perm_Importance_Mean": np.round(perm.importances_mean, 4),
        "Perm_Importance_Std": np.round(perm.importances_std, 4),
    }).sort_values("Perm_Importance_Mean", ascending=False)

    metrics_df = pd.DataFrame(metrics_list)
    rfe_df = pd.DataFrame(rfe_curve)

    metrics_df.to_csv(res_path / "model_metrics.csv", index=False)
    importance_df.to_csv(res_path / "feature_importance.csv", index=False)
    rfe_df.to_csv(res_path / "rfe_tradeoff.csv", index=False)

    artifacts = {
        "class_names": class_names,
        "selected_features": selected_cols,
        "confusion_matrices": cm_dict,
    }
    with open(res_path / "evaluation_artifacts.json", "w") as f:
        json.dump(artifacts, f, indent=2)

    return {
        "metrics_df": metrics_df,
        "importance_df": importance_df,
        "rfe_df": rfe_df,
        "artifacts": artifacts,
    }
