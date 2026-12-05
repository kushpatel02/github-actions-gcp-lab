import pandas as pd
import pytest

from src.data import download_data, feature_names, preprocess_data
from src.model import QualityGateError, check_quality_gate, evaluate_model, train_model


def test_download_data_shape():
    X, y = download_data()
    assert isinstance(X, pd.DataFrame) and isinstance(y, pd.Series)
    assert X.shape == (569, 30)
    assert set(y.unique()) == {0, 1}
    assert list(X.columns) == feature_names()


def test_split_is_stratified():
    X, y = download_data()
    X_train, X_test, y_train, y_test = preprocess_data(X, y)
    assert len(X_train) + len(X_test) == len(X)
    assert abs(y_train.mean() - y_test.mean()) < 0.02  # same class balance in both sets


def test_train_and_evaluate():
    X, y = download_data()
    X_train, X_test, y_train, y_test = preprocess_data(X, y)
    metrics = evaluate_model(train_model(X_train, y_train), X_test, y_test)
    assert set(metrics) >= {"accuracy", "f1", "roc_auc", "malignant_recall"}
    assert metrics["accuracy"] > 0.9 and metrics["roc_auc"] > 0.95


def test_quality_gate_passes():
    check_quality_gate({"accuracy": 0.95, "roc_auc": 0.99}, min_accuracy=0.93, min_roc_auc=0.97)


@pytest.mark.parametrize("metrics", [{"accuracy": 0.80, "roc_auc": 0.99}, {"accuracy": 0.99, "roc_auc": 0.90}])
def test_quality_gate_blocks_bad_model(metrics):
    with pytest.raises(QualityGateError):
        check_quality_gate(metrics, min_accuracy=0.93, min_roc_auc=0.97)
