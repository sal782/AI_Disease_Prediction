from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "dataset.csv"
MODEL_PATH = ROOT / "models" / "disease_model.joblib"
TARGET_COL = "target"


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    pipeline = joblib.load(MODEL_PATH)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    acc_scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy")
    auc_scores = cross_val_score(pipeline, X, y, cv=cv, scoring="roc_auc")

    print(f"5-Fold CV Accuracy: {acc_scores.mean():.4f} +/- {acc_scores.std():.4f}")
    print(f"5-Fold CV ROC-AUC:  {auc_scores.mean():.4f} +/- {auc_scores.std():.4f}")

    # Out-of-fold predictions for honest confusion matrix & report
    oof_preds = np.empty(len(y), dtype=y.dtype)
    for train_idx, val_idx in cv.split(X, y):
        fold_model = joblib.load(MODEL_PATH)
        fold_model.fit(X.iloc[train_idx], y.iloc[train_idx])
        oof_preds[val_idx] = fold_model.predict(X.iloc[val_idx])

    print("\nConfusion Matrix (rows=actual, cols=predicted):")
    print(confusion_matrix(y, oof_preds))
    print("\nClassification Report:")
    print(classification_report(y, oof_preds, target_names=["malignant (0)", "benign (1)"]))

    # Extract feature importances if the final estimator is tree-based
    estimator = pipeline.named_steps.get("model", pipeline) if hasattr(pipeline, "named_steps") else pipeline
    if hasattr(estimator, "feature_importances_"):
        importances = pd.Series(estimator.feature_importances_, index=X.columns)
        print("Top 10 Features:")
        print(importances.sort_values(ascending=False).head(10).to_string())


if __name__ == "__main__":
    main()
