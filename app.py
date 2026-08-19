"""
AirWatch — Prevision de la qualite de l'air PM2.5 a 24h
M1 MBA IA Data Intelligence - ISM Dakar - Sujet 5 - Perceptron Multicouche

Application Flask servant l'interface AirWatch (static/index.html),
connectee au vrai modele MLP entraine (Keras + calibration isotonique).

Lancer avec :  python app.py
Puis ouvrir : http://127.0.0.1:5000
"""

import json
import pickle
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

BASE_DIR = Path(__file__).parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
STATIC_DIR = BASE_DIR / "static"

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="")

SEASON_MAP = {12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3}
VALID_WINDS = {"NE", "NW", "SE", "cv"}

# ---------------------------------------------------------------------------
# Chargement paresseux des artefacts du modele
# ---------------------------------------------------------------------------
_model = None
_scaler = None
_iso = None
_feature_cols = None
_clim = None
_metrics = None


def load_artifacts():
    global _model, _scaler, _iso, _feature_cols, _clim, _metrics
    if _model is not None:
        return
    import tensorflow as tf
    _model = tf.keras.models.load_model(ARTIFACTS_DIR / "mlp_pm25.keras")
    _scaler = pickle.load(open(ARTIFACTS_DIR / "scaler.pkl", "rb"))
    _iso = pickle.load(open(ARTIFACTS_DIR / "calibrateur_iso.pkl", "rb"))
    _feature_cols = pickle.load(open(ARTIFACTS_DIR / "feature_cols.pkl", "rb"))
    _clim = pd.DataFrame(
        json.load(open(ARTIFACTS_DIR / "hourly_climatology.json"))
    ).set_index("hour")
    _metrics = json.load(open(ARTIFACTS_DIR / "metrics.json"))


def build_feature_row(hour, month, wind_dir, lags, meteo):
    season = SEASON_MAP[month]
    dewp, temp, pres, iws, is_snow, ir_rain = meteo
    values = {
        "DEWP": dewp, "TEMP": temp, "PRES": pres, "Iws": iws, "Is": is_snow, "Ir": ir_rain,
        "hour_sin": np.sin(2 * np.pi * hour / 24), "hour_cos": np.cos(2 * np.pi * hour / 24),
        "month_sin": np.sin(2 * np.pi * month / 12), "month_cos": np.cos(2 * np.pi * month / 12),
        "season": season, "temp_dewp_diff": temp - dewp, "log_iws": np.log1p(max(iws, 0)),
        "precip": 1 if (is_snow > 0 or ir_rain > 0) else 0,
        "pm25_lag1": lags[-1], "pm25_lag2": lags[-2], "pm25_lag3": lags[-3],
        "wind_NE": 1.0 if wind_dir == "NE" else 0.0, "wind_NW": 1.0 if wind_dir == "NW" else 0.0,
        "wind_SE": 1.0 if wind_dir == "SE" else 0.0, "wind_cv": 1.0 if wind_dir == "cv" else 0.0,
    }
    return np.array([[values[c] for c in _feature_cols]], dtype=float)


def predict_point(hour, month, wind_dir, lag1, lag2, lag3, meteo):
    X_raw = build_feature_row(hour, month, wind_dir, [lag3, lag2, lag1], meteo)
    X_s = _scaler.transform(X_raw)
    y_log = _model.predict(X_s, verbose=0)[0][0]
    y_raw = float(np.expm1(y_log))
    y_cal = max(0.0, float(_iso.predict([y_raw])[0]))
    return y_cal


def predict_24h(start_hour, month, wind_dir, lag1, lag2, current_meteo):
    rows = []
    lags = [lag2, lag1, lag1]
    for step in range(24):
        h = (start_hour + step) % 24
        if step == 0:
            meteo = current_meteo
        else:
            row = _clim.loc[h]
            meteo = (row["DEWP"], row["TEMP"], row["PRES"], row["Iws"], row["Is"], row["Ir"])
        pm = predict_point(h, month, wind_dir, lags[-1], lags[-2], lags[-3], meteo)
        lags = [lags[1], lags[2], pm]
        rows.append(pm)
    return rows


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.route("/api/metrics")
def api_metrics():
    load_artifacts()
    return jsonify(_metrics)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    load_artifacts()
    data = request.get_json(force=True, silent=True) or {}

    try:
        temp = float(data["temp"])
        dewp = float(data["dewp"])
        pres = float(data["pres"])
        iws = float(data["iws"])
        wind_dir = str(data["cbwd"])
        is_snow = float(data.get("is", 0) or 0)
        hour = int(data["hour"])
        lag1 = float(data["lag1"])
        lag2 = float(data["lag2"])
    except (KeyError, ValueError, TypeError) as e:
        return jsonify({"error": f"Parametres invalides : {e}"}), 400

    if wind_dir not in VALID_WINDS:
        return jsonify({"error": "Direction du vent invalide"}), 400
    if not (0 <= hour <= 23):
        return jsonify({"error": "Heure invalide (0-23)"}), 400

    month = datetime.now().month
    meteo_now = (dewp, temp, pres, iws, is_snow, 0.0)

    pm_now = predict_point(hour, month, wind_dir, lag1, lag2, lag2, meteo_now)
    series24 = predict_24h(hour, month, wind_dir, lag1, lag2, meteo_now)

    return jsonify({"pm": pm_now, "series24": series24, "metrics": _metrics})


if __name__ == "__main__":
    load_artifacts()
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=False, host="0.0.0.0", port=port)
