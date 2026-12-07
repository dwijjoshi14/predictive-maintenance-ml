"""Tests for the demo service.

These run the real app through FastAPI's test client, with the model loaded from the
artifacts the training run wrote. A demo that cannot be tested is not a deliverable.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from pm.persist import InferenceBundle, load, save
from pm.serve import Observation, app, predict_one

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture(scope="module")
def loaded() -> InferenceBundle:
    return load(ROOT / "artifacts")


def test_artifacts_exist_after_training(loaded: InferenceBundle) -> None:
    assert loaded.threshold == pytest.approx(0.03)
    assert loaded.model_name == "gradient_boosting"
    assert "wear_torque" in loaded.features


def test_health_reports_the_model(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model"] == "gradient_boosting"
    assert body["test_average_precision"] > 0.70


def test_page_serves_html(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "Machine failure prediction" in response.text
    assert "/predict" in response.text


def test_a_healthy_observation_does_not_alarm(client: TestClient) -> None:
    body = client.post(
        "/predict",
        json={
            "air_temperature_k": 298.1,
            "process_temperature_k": 308.6,
            "rotational_speed_rpm": 1500,
            "torque_nm": 40.0,
            "tool_wear_min": 0,
            "product_type": "L",
        },
    ).json()
    assert 0.0 <= body["probability"] < 0.03
    assert body["alarm"] is False


def test_a_worn_tool_under_load_raises_the_alarm(client: TestClient) -> None:
    body = client.post(
        "/predict",
        json={
            "air_temperature_k": 298.1,
            "process_temperature_k": 308.6,
            "rotational_speed_rpm": 1500,
            "torque_nm": 65.0,
            "tool_wear_min": 230,
            "product_type": "L",
        },
    ).json()
    assert body["probability"] > 0.5
    assert body["alarm"] is True
    # the overstrain rule is wear x torque, so this should be well past the threshold
    assert body["wear_torque"] > 11000


def test_a_low_power_condition_is_flagged(client: TestClient) -> None:
    # power failure sits outside 3500 to 9000 W, so a slow, low torque state is a fault
    body = client.post(
        "/predict",
        json={
            "air_temperature_k": 298.1,
            "process_temperature_k": 308.6,
            "rotational_speed_rpm": 1200,
            "torque_nm": 20.0,
            "tool_wear_min": 10,
            "product_type": "M",
        },
    ).json()
    assert body["shaft_power_w"] < 3500
    assert body["probability"] > 0.03


def test_out_of_range_input_is_rejected(client: TestClient) -> None:
    response = client.post(
        "/predict",
        json={
            "air_temperature_k": 298.1,
            "process_temperature_k": 308.6,
            "rotational_speed_rpm": 1500,
            "torque_nm": 5000.0,
            "tool_wear_min": 0,
            "product_type": "L",
        },
    )
    assert response.status_code == 422


def test_bad_product_type_is_rejected(client: TestClient) -> None:
    response = client.post(
        "/predict",
        json={
            "air_temperature_k": 298.1,
            "process_temperature_k": 308.6,
            "rotational_speed_rpm": 1500,
            "torque_nm": 40.0,
            "tool_wear_min": 0,
            "product_type": "X",
        },
    )
    assert response.status_code == 422


def _score(client: TestClient, **overrides: object) -> dict:
    payload = {
        "air_temperature_k": 298.1,
        "process_temperature_k": 308.6,
        "rotational_speed_rpm": 1500,
        "torque_nm": 40.0,
        "tool_wear_min": 0,
        "product_type": "L",
    }
    payload.update(overrides)
    return client.post("/predict", json=payload).json()


def test_a_quiet_machine_pays_only_for_the_failures_that_slip_through(
    client: TestClient,
) -> None:
    body = _score(client)
    assert body["alarm"] is False
    # no inspection is bought here, so the whole bill is the expected failures
    assert body["expected_cost_per_1000"] == pytest.approx(
        body["probability"] * 2500 * 1000, rel=0.01
    )
    assert body["expected_cost_per_1000"] < body["cost_if_alarm_everywhere"] / 100


def test_an_alarm_pays_for_one_inspection_and_nothing_else(client: TestClient) -> None:
    body = _score(client, torque_nm=65.0, tool_wear_min=230)
    assert body["alarm"] is True
    assert body["expected_cost_per_1000"] == pytest.approx(50_000)


def test_following_the_alarm_never_costs_more_than_inspecting_everything(
    client: TestClient,
) -> None:
    # the invariant the earlier arithmetic broke: a decision cannot be worse than the
    # blanket policy it is meant to beat
    observations = [
        {},
        {"torque_nm": 65.0, "tool_wear_min": 230},
        {"torque_nm": 20.0, "rotational_speed_rpm": 1200},
        {"torque_nm": 50.0, "tool_wear_min": 120},
    ]
    for overrides in observations:
        body = _score(client, **overrides)
        assert body["expected_cost_per_1000"] <= body["cost_if_alarm_everywhere"] + 1e-6, overrides


def test_break_even_is_the_cost_ratio(client: TestClient) -> None:
    body = _score(client)
    assert body["break_even_probability"] == pytest.approx(50 / 2500)
    # the released threshold sits just above the pure cost break-even, which is where the
    # validation sweep put it
    assert body["threshold"] >= body["break_even_probability"]


def test_predict_is_deterministic(client: TestClient) -> None:
    payload = {
        "air_temperature_k": 301.0,
        "process_temperature_k": 311.0,
        "rotational_speed_rpm": 1600,
        "torque_nm": 45.0,
        "tool_wear_min": 90,
        "product_type": "H",
    }
    first = client.post("/predict", json=payload).json()
    second = client.post("/predict", json=payload).json()
    assert first["probability"] == second["probability"]


def test_a_saved_model_round_trips(tmp_path: Path, loaded: InferenceBundle) -> None:
    metadata = dict(loaded.metrics)
    save(loaded.model, metadata, tmp_path)
    again = load(tmp_path)
    assert again.threshold == pytest.approx(loaded.threshold)
    assert again.features == loaded.features

    observation = Observation()
    assert predict_one(observation, again).probability == pytest.approx(
        predict_one(observation, loaded).probability
    )


def test_missing_artifacts_produce_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="pm.train"):
        load(tmp_path)


def test_the_deploy_entrypoint_exposes_the_same_app() -> None:
    # Vercel serves index.py. A shim that imports something else would only surface as a
    # broken deploy, so it is checked here instead.
    import importlib.util

    spec = importlib.util.spec_from_file_location("deploy_entrypoint", ROOT / "index.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.app is app
