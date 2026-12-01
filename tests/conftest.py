import pytest
from fastapi.testclient import TestClient
from sklearn.model_selection import train_test_split

from app import config
from app.data import generate_data
from app.modeling import build_reference, evaluate, save_model, save_reference, train_model


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    """Train a small model once and serialize it to a temp folder."""
    folder = tmp_path_factory.mktemp("artifacts")
    df = generate_data(3000, seed=1)
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=1, stratify=df[config.TARGET])
    model = train_model(train_df)
    metrics = evaluate(model, test_df)
    save_model(model, folder / "model.joblib")
    save_reference(build_reference(train_df, metrics), folder / "reference.json")
    return folder, model, metrics


@pytest.fixture()
def client(trained, monkeypatch):
    folder, _, _ = trained
    monkeypatch.setenv("MODEL_PATH", str(folder / "model.joblib"))
    monkeypatch.delenv("REFERENCE_PATH", raising=False)
    from app.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture()
def empty_client(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing" / "model.joblib"))
    monkeypatch.delenv("REFERENCE_PATH", raising=False)
    from app.main import app

    with TestClient(app) as c:
        yield c
