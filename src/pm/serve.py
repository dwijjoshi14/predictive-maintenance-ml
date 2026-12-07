"""The demo web service.

One page, one endpoint. The point is to make the decision visible: you move torque,
speed and tool wear, and the page shows the probability, whether that crosses the cost
based alarm, and what each choice would cost per thousand observations.

The model and its threshold are loaded from `artifacts/`, written by `pm.train`. The
service refuses to start without them rather than inventing a default, because a demo
that quietly scores with an untrained or stale model is worse than no demo.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from pm import __version__
from pm.features import build_features
from pm.persist import InferenceBundle, load

# Paths are resolved from this file rather than the working directory. A serverless
# runtime does not promise what its cwd is, and "artifacts not found" is a miserable way
# to discover that. An env var still wins, so a container can mount them anywhere.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = Path(os.environ.get("PM_ARTIFACTS_DIR", PROJECT_ROOT / "artifacts"))
CONFIG_PATH = Path(os.environ.get("PM_CONFIG", PROJECT_ROOT / "configs" / "default.json"))

app = FastAPI(
    title="Machine failure prediction",
    version=__version__,
    description="Scores one process observation and applies the maintenance cost threshold.",
)


@lru_cache(maxsize=1)
def bundle() -> InferenceBundle:
    return load(ARTIFACTS)


class Observation(BaseModel):
    """One process observation, with ranges taken from the published dataset."""

    air_temperature_k: float = Field(298.1, ge=250.0, le=350.0, description="Air temperature, K")
    process_temperature_k: float = Field(
        308.6, ge=250.0, le=400.0, description="Process temperature, K"
    )
    rotational_speed_rpm: int = Field(1500, ge=0, le=6000, description="Spindle speed")
    torque_nm: float = Field(40.0, ge=0.0, le=120.0, description="Torque, Nm")
    tool_wear_min: int = Field(0, ge=0, le=300, description="Tool wear, minutes")
    product_type: str = Field("L", pattern="^[LMH]$", description="Quality variant L, M or H")


class Prediction(BaseModel):
    probability: float
    alarm: bool
    threshold: float
    break_even_probability: float
    expected_cost_per_1000: float
    cost_if_alarm_everywhere: float
    wear_torque: float
    shaft_power_w: float
    temperature_rise_k: float
    model: str
    note: str


def predict_one(observation: Observation, bundle_: InferenceBundle) -> Prediction:
    """Score one row through the same feature path the model was trained on."""
    frame = pd.DataFrame(
        [
            {
                "Air temperature [K]": observation.air_temperature_k,
                "Process temperature [K]": observation.process_temperature_k,
                "Rotational speed [rpm]": observation.rotational_speed_rpm,
                "Torque [Nm]": observation.torque_nm,
                "Tool wear [min]": observation.tool_wear_min,
                "Type": observation.product_type,
            }
        ]
    )
    matrix = build_features(frame, _config())
    if list(matrix.columns) != list(bundle_.features):
        raise HTTPException(
            status_code=500,
            detail="feature layout does not match the saved model, retrain before serving",
        )

    # Round once, here, and use that same number for the decision and the costs. Rounding
    # only at the edge let the page display a probability that did not multiply out to
    # the cost beside it. Six places is far finer than the 0.03 threshold, so no decision
    # can turn on the rounding.
    probability = round(float(bundle_.model.predict_proba(matrix)[0, 1]), 6)
    alarm = probability >= bundle_.threshold
    # Costs are charged against the decision, not against the probability. If the alarm
    # fires you pay one inspection and nothing else; if it does not, you pay for the
    # failures that slip through, at the rate the probability predicts. Charging an
    # inspection in the no-alarm branch made a healthy machine look more expensive than
    # inspecting every single time, which is the wrong answer by construction.
    if alarm:
        expected = bundle_.inspection_cost
    else:
        expected = probability * bundle_.missed_failure_cost
    # The probability at which inspecting and not inspecting cost the same. Below it a
    # quiet machine is cheaper to leave running; above it an inspection pays for itself.
    break_even = bundle_.inspection_cost / bundle_.missed_failure_cost
    return Prediction(
        probability=probability,
        alarm=alarm,
        threshold=bundle_.threshold,
        break_even_probability=round(break_even, 4),
        expected_cost_per_1000=round(expected * 1000, 2),
        cost_if_alarm_everywhere=round(bundle_.inspection_cost * 1000, 2),
        wear_torque=round(float(matrix["wear_torque"].iloc[0]), 1),
        shaft_power_w=round(float(matrix["shaft_power_w"].iloc[0]), 1),
        temperature_rise_k=round(float(matrix["temp_rise_k"].iloc[0]), 2),
        model=bundle_.model_name,
        note=(
            "alarm: inspect this machine"
            if alarm
            else "no alarm: let it run, keep collecting data"
        ),
    )


@lru_cache(maxsize=1)
def _config():
    from pm.config import Config

    return Config.from_json(CONFIG_PATH)


@app.get("/health")
def health() -> dict[str, object]:
    """Readiness, including the numbers the model was released with."""
    try:
        loaded = bundle()
    except FileNotFoundError as exc:
        return {"status": "not ready", "detail": str(exc)}
    return {
        "status": "ok",
        "version": __version__,
        "model": loaded.model_name,
        "threshold": loaded.threshold,
        "test_average_precision": loaded.metrics["test"]["average_precision"],
        "test_roc_auc": loaded.metrics["test"]["roc_auc"],
    }


@app.post("/predict", response_model=Prediction)
def predict(observation: Observation) -> Prediction:
    try:
        loaded = bundle()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return predict_one(observation, loaded)


@app.get("/", response_class=HTMLResponse)
def page() -> str:
    return PAGE


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Machine failure prediction</title>
<style>
  :root {
    --ink: #14171c;
    --muted: #5c6572;
    --line: #d9dee6;
    --panel: #ffffff;
    --bg: #f4f6f9;
    --accent: #1f4e79;
    --alarm: #b03a2e;
    --ok: #1e7a4d;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 32px 20px 56px;
    background: var(--bg); color: var(--ink);
    font: 15px/1.55 "Segoe UI", system-ui, -apple-system, sans-serif;
  }
  main { max-width: 880px; margin: 0 auto; }
  header { margin-bottom: 24px; }
  h1 { font-size: 26px; margin: 0 0 6px; letter-spacing: -0.01em; }
  header p { margin: 0; color: var(--muted); max-width: 62ch; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
  @media (max-width: 760px) { .grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel); border: 1px solid var(--line); border-radius: 10px;
    padding: 20px;
  }
  .card h2 { font-size: 14px; text-transform: uppercase; letter-spacing: .08em;
    color: var(--muted); margin: 0 0 16px; font-weight: 600; }
  label { display: block; font-size: 13px; color: var(--muted); margin-bottom: 6px; }
  .field { margin-bottom: 14px; }
  input, select {
    width: 100%; padding: 9px 11px; border: 1px solid var(--line); border-radius: 7px;
    font: inherit; color: var(--ink); background: #fff;
  }
  input:focus, select:focus { outline: 2px solid #b9cbe0; outline-offset: 1px; }
  .row { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  button {
    width: 100%; padding: 11px; border: 0; border-radius: 8px; cursor: pointer;
    background: var(--accent); color: #fff; font: inherit; font-weight: 600;
  }
  button:hover { background: #17395a; }
  .result { margin-top: 18px; }
  .verdict {
    display: flex; align-items: baseline; gap: 12px;
    padding: 16px; border-radius: 9px; background: #f7f9fc; border: 1px solid var(--line);
  }
  .verdict.alarm { background: #fdf1ef; border-color: #e8c3bd; }
  .verdict .big { font-size: 30px; font-weight: 650; letter-spacing: -0.02em; }
  .verdict.alarm .big { color: var(--alarm); }
  .verdict .label { color: var(--muted); font-size: 13px; }
  table { width: 100%; border-collapse: collapse; margin-top: 16px; font-size: 13.5px; }
  th, td { text-align: left; padding: 7px 0; border-bottom: 1px solid var(--line); }
  th { color: var(--muted); font-weight: 500; }
  td.num { text-align: right; font-variant-numeric: tabular-nums; }
  .hint { color: var(--muted); font-size: 12.5px; margin-top: 14px; }
  .bar { height: 8px; border-radius: 4px; background: #e6ebf2; overflow: hidden; margin-top: 12px; }
  .bar span { display: block; height: 100%; background: var(--ok); }
  .verdict.alarm .bar span { background: var(--alarm); }
  footer { margin-top: 26px; color: var(--muted); font-size: 12.5px; }
  code { background: #eef1f6; padding: 1px 5px; border-radius: 4px; font-size: 12.5px; }
</style>
</head>
<body>
<main>
  <header>
    <h1>Machine failure prediction</h1>
    <p>A gradient boosted model trained on 10,000 process observations. It returns a
    failure probability and applies the alarm threshold that a maintenance cost model
    recommends, not a default of 0.5.</p>
  </header>

  <div class="grid">
    <section class="card">
      <h2>Process observation</h2>
      <form id="form">
        <div class="field row">
          <div>
            <label for="air">Air temperature, K</label>
            <input id="air" type="number" step="0.1" value="298.1">
          </div>
          <div>
            <label for="process">Process temperature, K</label>
            <input id="process" type="number" step="0.1" value="308.6">
          </div>
        </div>
        <div class="field row">
          <div>
            <label for="rpm">Spindle speed, rpm</label>
            <input id="rpm" type="number" step="1" value="1500">
          </div>
          <div>
            <label for="torque">Torque, Nm</label>
            <input id="torque" type="number" step="0.1" value="40">
          </div>
        </div>
        <div class="field row">
          <div>
            <label for="wear">Tool wear, min</label>
            <input id="wear" type="number" step="1" value="0">
          </div>
          <div>
            <label for="type">Product quality</label>
            <select id="type">
              <option value="L">L, low</option>
              <option value="M">M, medium</option>
              <option value="H">H, high</option>
            </select>
          </div>
        </div>
        <button type="submit">Score this observation</button>
      </form>
      <p class="hint">Try a worn tool under load: tool wear 220 with torque 60. The
      overstrain rule is what those two numbers feed.</p>
    </section>

    <section class="card">
      <h2>Decision</h2>
      <div id="out" class="result">
        <p class="hint">Submit an observation to see the probability and the alarm.</p>
      </div>
    </section>
  </div>

  <footer id="foot">Loading model information...</footer>
</main>

<script>
const form = document.getElementById("form");
const out = document.getElementById("out");
const foot = document.getElementById("foot");

function num(id) { return parseFloat(document.getElementById(id).value); }

async function score(event) {
  event.preventDefault();
  const body = {
    air_temperature_k: num("air"),
    process_temperature_k: num("process"),
    rotational_speed_rpm: Math.round(num("rpm")),
    torque_nm: num("torque"),
    tool_wear_min: Math.round(num("wear")),
    product_type: document.getElementById("type").value
  };
  out.innerHTML = '<p class="hint">Scoring...</p>';
  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body)
    });
    if (!response.ok) {
      const detail = await response.json().catch(() => ({}));
      throw new Error(detail.detail || ("HTTP " + response.status));
    }
    render(await response.json());
  } catch (error) {
    out.innerHTML = '<p class="hint">Could not score: ' + error.message + '</p>';
  }
}

function money(value) {
  return "$" + value.toLocaleString(undefined, { maximumFractionDigits: 0 });
}

function render(result) {
  // One decimal turns a real probability into 0.0%, which then contradicts the cost
  // beside it. Anything under one percent keeps three places.
  const raw = result.probability * 100;
  const percent = raw < 1 ? raw.toFixed(3) : raw.toFixed(1);
  const width = Math.max(1.5, Math.min(100, result.probability * 100));
  out.innerHTML = `
    <div class="verdict ${result.alarm ? "alarm" : ""}">
      <div>
        <div class="big">${percent}%</div>
        <div class="label">failure probability</div>
      </div>
      <div>
        <div class="big" style="font-size:19px">${result.alarm ? "INSPECT" : "RUN"}</div>
        <div class="label">${result.note}</div>
      </div>
    </div>
    <div class="bar"><span style="width:${width}%"></span></div>
    <table>
      <tr><th>Alarm threshold</th><td class="num">${result.threshold}</td></tr>
      <tr><th>Break-even probability</th><td class="num">${result.break_even_probability}</td></tr>
      <tr><th>Wear x torque</th><td class="num">${result.wear_torque.toFixed(0)} minNm</td></tr>
      <tr><th>Shaft power</th><td class="num">${result.shaft_power_w.toFixed(0)} W</td></tr>
      <tr><th>Temperature rise</th><td class="num">${result.temperature_rise_k.toFixed(1)} K</td></tr>
      <tr><th>Expected cost, per 1000</th><td class="num">${money(result.expected_cost_per_1000)}</td></tr>
      <tr><th>Inspecting every time</th><td class="num">${money(result.cost_if_alarm_everywhere)}</td></tr>
    </table>
    <p class="hint">Model ${result.model}. An inspection costs $50, a missed failure
    costs $2,500, so inspecting and not inspecting cost the same at a failure probability
    of ${result.break_even_probability}. Below that, running on is cheaper.</p>
  `;
}

form.addEventListener("submit", score);

fetch("/health").then(r => r.json()).then(info => {
  if (info.status !== "ok") {
    foot.textContent = "Model not loaded: " + info.detail;
    return;
  }
  foot.innerHTML = `Model <code>${info.model}</code>, threshold <code>${info.threshold}</code>,
    test average precision <code>${info.test_average_precision}</code>,
    ROC AUC <code>${info.test_roc_auc}</code>.
    The dataset is synthetic with published failure rules, so this is a demonstration of
    the pipeline, not a validated plant predictor.`;
}).catch(() => { foot.textContent = "Model information unavailable."; });
</script>
</body>
</html>
"""
