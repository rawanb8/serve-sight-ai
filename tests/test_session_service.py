import numpy as np
import pytest

from services.session_service import _validated_router_artifact


class RouterFixture:
    feature_names_in_ = np.array(["mean", "std"])
    classes_ = np.array(["gamma_065", "median_3", "none"])

    def predict_proba(self, features):
        return np.array([[0.2, 0.3, 0.5]])


def _policy():
    return {
        "feature_columns": ["mean", "std"],
        "gate": 0.5,
        "actions": ["none", "median_3", "gamma_065"],
    }


def _artifact():
    return {
        "model": RouterFixture(),
        "feature_columns": ["mean", "std"],
        "gate": 0.5,
        "actions": ["none", "median_3", "gamma_065"],
    }


def test_unwraps_phase4c_router_artifact_and_validates_frozen_policy():
    model, features, gate = _validated_router_artifact(_artifact(), _policy())

    assert isinstance(model, RouterFixture)
    assert features == ["mean", "std"]
    assert gate == 0.5


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("feature_columns", ["mean"], "feature columns"),
        ("gate", 0.75, "gate"),
        ("actions", ["none"], "actions"),
    ],
)
def test_rejects_router_artifact_that_differs_from_frozen_policy(field, value, message):
    artifact = _artifact()
    artifact[field] = value

    with pytest.raises(ValueError, match=message):
        _validated_router_artifact(artifact, _policy())
