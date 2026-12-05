"""Model training, evaluation and the quality gate."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class QualityGateError(Exception):
    """Raised when a trained model is not good enough to publish."""


def train_model(X_train, y_train, seed: int = 42) -> Pipeline:
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)),
        ]
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    # Malignant (label 0) is the class that matters clinically, so report its recall too.
    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "f1": round(float(f1_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "malignant_recall": round(float(recall_score(y_test, y_pred, pos_label=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "n_test": int(len(y_test)),
    }


def check_quality_gate(metrics: dict, min_accuracy: float, min_roc_auc: float) -> None:
    failures = []
    if metrics["accuracy"] < min_accuracy:
        failures.append(f"accuracy {metrics['accuracy']} < {min_accuracy}")
    if metrics["roc_auc"] < min_roc_auc:
        failures.append(f"roc_auc {metrics['roc_auc']} < {min_roc_auc}")
    if failures:
        raise QualityGateError("Quality gate failed: " + "; ".join(failures))
