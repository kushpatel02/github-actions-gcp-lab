"""Data loading and splitting for the Wisconsin Breast Cancer dataset."""
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

# In sklearn's encoding 0 = malignant, 1 = benign.
CLASS_NAMES = ["malignant", "benign"]


def download_data() -> tuple[pd.DataFrame, pd.Series]:
    """Return the 30 features and the target as a DataFrame and a Series."""
    dataset = load_breast_cancer(as_frame=True)
    return dataset.data, dataset.target.rename("target")


def feature_names() -> list[str]:
    return list(load_breast_cancer().feature_names)


def preprocess_data(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, seed: int = 42):
    """Stratified train/test split so both sets keep the same class balance."""
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)
