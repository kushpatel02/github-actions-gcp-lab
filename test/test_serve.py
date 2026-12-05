import pytest
from fastapi.testclient import TestClient
from sklearn.datasets import load_breast_cancer

from src import serve
from src import train_and_save_model as pipeline


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    model_dir = tmp_path_factory.mktemp("model")
    mp = pytest.MonkeyPatch()
    mp.setenv("LOCAL_MODEL_DIR", str(model_dir))
    mp.delenv("GITHUB_OUTPUT", raising=False)
    pipeline.run(local_only=True)
    mp.setattr(serve, "MODEL_DIR", model_dir)
    serve.load_artifacts.cache_clear()
    yield TestClient(serve.app)
    serve.load_artifacts.cache_clear()
    mp.undo()


def rows(n):
    return load_breast_cancer(as_frame=True).data.head(n).to_dict(orient="records")


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_version": 1}


def test_model_info(client):
    info = client.get("/model-info").json()
    assert info["n_features"] == 30 and "metrics" in info


def test_predict(client):
    resp = client.post("/predict", json={"instances": rows(3)})
    assert resp.status_code == 200
    preds = resp.json()["predictions"]
    assert len(preds) == 3
    assert preds[0]["diagnosis"] == "malignant"  # first row of the dataset is malignant
    assert 0 <= preds[0]["probability_malignant"] <= 1


def test_predict_missing_feature(client):
    row = rows(1)[0]
    row.pop("mean radius")
    assert client.post("/predict", json={"instances": [row]}).status_code == 422


def test_predict_empty(client):
    assert client.post("/predict", json={"instances": []}).status_code == 422
