"""
AirWatch — Prévision de la qualité de l'air PM2.5 à 24h
M1 IA DATA · ISM Dakar — Amy Diop & Penda Dime

Application Streamlit reprenant le design du tableau de bord AirWatch
(thème sombre, onglets, jauges, bulletin horaire), connectée au vrai
modèle MLP entraîné (Keras + calibration isotonique).

Lancer avec :  streamlit run app.py
"""

import json
import pickle
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

ARTIFACTS_DIR = Path(__file__).parent / "artifacts"

st.set_page_config(page_title="AirWatch — PM2.5", page_icon="🌫️", layout="wide", initial_sidebar_state="expanded")

# ---------------------------------------------------------------------------
# THÈME — CSS injecté pour reproduire le design AirWatch (dark theme)
# ---------------------------------------------------------------------------
CSS = """
<style>
:root{
  --bg:#0B0F1A;--bg2:#111827;--bg3:#1A2235;--bg4:#1E2D42;
  --border:rgba(255,255,255,0.08);--border2:rgba(255,255,255,0.16);
  --t1:#F0F4FF;--t2:#8B96B0;--t3:#4E5A72;
  --acc:#4F8EF7;--acc-bg:rgba(79,142,247,0.12);
  --bon:#22C55E;--bon-bg:rgba(34,197,94,0.15);
  --mod:#EAB308;--mod-bg:rgba(234,179,8,0.15);
  --deg:#F97316;--deg-bg:rgba(249,115,22,0.15);
  --mau:#EF4444;--mau-bg:rgba(239,68,68,0.15);
  --dan:#A855F7;--dan-bg:rgba(168,85,247,0.15);
}
.stApp{background:var(--bg);}
section[data-testid="stSidebar"]{background:var(--bg2);border-right:1px solid var(--border);}
h1,h2,h3,h4,p,span,div,label{color:var(--t1);}
.stTabs [data-baseweb="tab-list"]{gap:4px;background:var(--bg2);border-bottom:1px solid var(--border);padding:4px 4px 0;}
.stTabs [data-baseweb="tab"]{color:var(--t2);background:transparent;border-radius:8px 8px 0 0;padding:10px 18px;}
.stTabs [aria-selected="true"]{color:var(--acc) !important;background:var(--bg3) !important;font-weight:600;}
div[data-testid="stMetric"]{background:var(--bg2);border:1px solid var(--border);border-radius:12px;padding:14px 16px;}
div[data-testid="stMetric"] label{color:var(--t2) !important;}
.stButton>button{background:var(--acc);color:white;border:none;border-radius:10px;font-weight:600;padding:10px 18px;}
.stButton>button:hover{background:#3a7ae8;color:white;}
.aw-card{background:var(--bg2);border:1px solid var(--border);border-radius:14px;padding:20px 22px;margin-bottom:16px;}
.aw-title{font-size:15px;font-weight:700;color:var(--t1);margin-bottom:10px;}
.aw-badge{display:inline-flex;align-items:center;gap:6px;font-size:12px;padding:5px 12px;border-radius:20px;border:1px solid;}
.aw-pop-card{background:var(--bg3);border-radius:10px;padding:12px 14px;display:flex;gap:10px;margin-bottom:8px;}
.aw-seuil-row{display:flex;align-items:flex-start;gap:10px;padding:9px 0;border-bottom:1px solid var(--border);}
.aw-dot{width:9px;height:9px;border-radius:50%;flex-shrink:0;margin-top:4px;}
.aw-disclaimer{font-size:12px;color:var(--t3);line-height:1.6;padding:12px 16px;background:var(--bg3);border-radius:8px;border-left:3px solid var(--t3);margin-top:10px;}
.aw-gauge-track{height:12px;border-radius:6px;background:linear-gradient(90deg,#22C55E 0%,#EAB308 25%,#F97316 45%,#EF4444 65%,#A855F7 100%);position:relative;margin:14px 0 6px;}
[data-testid="stSidebarNav"]{display:none;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Niveaux / seuils sanitaires
# ---------------------------------------------------------------------------
LEVELS = [
    {"lo": 0, "hi": 25, "label": "Bon", "color": "#22C55E", "bg": "var(--bon-bg)",
     "rec": "Qualité de l'air excellente. Toutes les activités en plein air sont recommandées.",
     "pops": {"Personne saine": "Aucune restriction.", "Asthmatique": "Aucune restriction particulière.",
              "Enfants": "Activités extérieures normales.", "Personnes âgées": "Aucune restriction."}},
    {"lo": 25, "hi": 50, "label": "Modéré", "color": "#EAB308", "bg": "var(--mod-bg)",
     "rec": "Qualité acceptable. Les personnes très sensibles peuvent ressentir des effets mineurs.",
     "pops": {"Personne saine": "Réduire les efforts très intenses prolongés.",
              "Asthmatique": "Réduire l'exposition extérieure.", "Enfants": "Réduire le sport en extérieur.",
              "Personnes âgées": "Limiter les sorties longues."}},
    {"lo": 50, "hi": 75, "label": "Dégradé", "color": "#F97316", "bg": "var(--deg-bg)",
     "rec": "Qualité dégradée. Éviter les activités physiques prolongées en extérieur.",
     "pops": {"Personne saine": "Éviter le sport en extérieur.", "Asthmatique": "Rester en intérieur, avoir son inhalateur.",
              "Enfants": "Récréations en intérieur recommandées.", "Personnes âgées": "Éviter les sorties non nécessaires."}},
    {"lo": 75, "hi": 150, "label": "Mauvais", "color": "#EF4444", "bg": "var(--mau-bg)",
     "rec": "Mauvaise qualité. Personnes vulnérables : rester à l'intérieur. Aérer brièvement.",
     "pops": {"Personne saine": "Limiter le temps en extérieur, masque FFP2 conseillé.",
              "Asthmatique": "Rester à l'intérieur, masque FFP2 obligatoire dehors.",
              "Enfants": "Interdire les sorties.", "Personnes âgées": "Rester à l'intérieur, contacter un médecin si gêne."}},
    {"lo": 150, "hi": 9999, "label": "Dangereux", "color": "#A855F7", "bg": "var(--dan-bg)",
     "rec": "ALERTE : niveau dangereux. Confinement recommandé. Masque FFP2 obligatoire en extérieur.",
     "pops": {"Personne saine": "Confinement, masque FFP2 obligatoire dehors.",
              "Asthmatique": "Confinement strict, appeler le médecin.",
              "Enfants": "Confinement strict, aucune sortie.", "Personnes âgées": "Confinement strict, surveillance médicale."}},
]
SEASON_MAP = {12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3}
WIND_LABELS = {"NE": "Nord-Est", "NW": "Nord-Ouest", "SE": "Sud-Est", "cv": "Calme / Variable"}


def get_level(v):
    for lv in LEVELS:
        if lv["lo"] <= v < lv["hi"]:
            return lv
    return LEVELS[-1]


# ---------------------------------------------------------------------------
# Chargement du modèle
# ---------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    import tensorflow as tf
    model = tf.keras.models.load_model(ARTIFACTS_DIR / "mlp_pm25.keras")
    scaler = pickle.load(open(ARTIFACTS_DIR / "scaler.pkl", "rb"))
    iso = pickle.load(open(ARTIFACTS_DIR / "calibrateur_iso.pkl", "rb"))
    feature_cols = pickle.load(open(ARTIFACTS_DIR / "feature_cols.pkl", "rb"))
    clim = pd.DataFrame(json.load(open(ARTIFACTS_DIR / "hourly_climatology.json"))).set_index("hour")
    metrics = json.load(open(ARTIFACTS_DIR / "metrics.json")) if (ARTIFACTS_DIR / "metrics.json").exists() else None
    return model, scaler, iso, feature_cols, clim, metrics


def build_feature_row(feature_cols, hour, month, wind_dir, lags, meteo):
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
    return np.array([[values[c] for c in feature_cols]], dtype=float)


def predict_point(model, scaler, iso, feature_cols, hour, month, wind_dir, lag1, lag2, lag3, meteo):
    X_raw = build_feature_row(feature_cols, hour, month, wind_dir, [lag3, lag2, lag1], meteo)
    X_s = scaler.transform(X_raw)
    y_log = model.predict(X_s, verbose=0)[0][0]
    y_raw = float(np.expm1(y_log))
    y_cal = max(0.0, float(iso.predict([y_raw])[0]))
    return y_cal


def predict_24h(model, scaler, iso, feature_cols, clim, start_hour, month, wind_dir, lag1, lag2, current_meteo):
    rows = []
    lags = [lag2, lag1, lag1]
    for step in range(24):
        h = (start_hour + step) % 24
        if step == 0:
            meteo = current_meteo
        else:
            row = clim.loc[h]
            meteo = (row["DEWP"], row["TEMP"], row["PRES"], row["Iws"], row["Is"], row["Ir"])
        pm = predict_point(model, scaler, iso, feature_cols, h, month, wind_dir, lags[-1], lags[-2], lags[-3], meteo)
        lags = [lags[1], lags[2], pm]
        lv = get_level(pm)
        rows.append({"hour": h, "pm25": pm, "level": lv["label"], "color": lv["color"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div style="display:flex;align-items:center;gap:9px;font-size:22px;font-weight:700;margin-bottom:24px;">'
        '<span style="width:10px;height:10px;border-radius:50%;background:#4F8EF7;display:inline-block;"></span>'
        'AirWatch</div>', unsafe_allow_html=True
    )

    try:
        model, scaler, iso, feature_cols, clim, metrics = load_artifacts()
        model_ok = True
    except Exception as e:
        st.error(f"Erreur de chargement du modèle : {e}")
        model_ok = False
        st.stop()

    st.markdown('<div style="font-size:11px;color:var(--t3);text-transform:uppercase;letter-spacing:.08em;margin-bottom:8px;">Modèle actif</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div style="background:var(--bg3);border:1px solid var(--border2);border-radius:10px;padding:12px 14px;margin-bottom:20px;">'
        f'<div style="font-size:12px;font-weight:500;margin-bottom:8px;">MLP Beijing v2</div>'
        f'<div style="display:flex;gap:6px;">'
        f'<span style="background:var(--bg);border-radius:4px;padding:2px 7px;font-size:10px;color:var(--bon);">R² {metrics["r2_apres_calibration"]:.4f}</span>'
        f'<span style="background:var(--bg);border-radius:4px;padding:2px 7px;font-size:10px;color:var(--mod);">MAE {metrics["mae_apres_calibration"]:.1f}</span>'
        f'</div></div>', unsafe_allow_html=True
    )

    st.markdown("---")
    st.caption("M1 IA DATA · ISM Dakar")
    st.caption("Amy Diop & Penda Dime")

# ---------------------------------------------------------------------------
# Top bar
# ---------------------------------------------------------------------------
col_title, col_status = st.columns([3, 1])
with col_title:
    st.markdown('<h2 style="margin-bottom:0;">AirWatch — Prévision qualité de l\'air PM2.5</h2>', unsafe_allow_html=True)
    st.markdown('<div style="color:var(--t2);font-size:13px;margin-top:-8px;">M1 IA DATA · ISM Dakar · Sujet 5 — Perceptron Multicouche</div>', unsafe_allow_html=True)
with col_status:
    now = datetime.now()
    st.markdown(
        f'<div style="text-align:right;padding-top:8px;">'
        f'<span class="aw-badge" style="color:var(--bon);background:var(--bon-bg);border-color:rgba(34,197,94,.3);">● Opérationnel</span> '
        f'<span class="aw-badge" style="color:var(--t2);background:var(--bg3);border-color:var(--border);">{now.strftime("%Hh%M · %d %b")}</span>'
        f'</div>', unsafe_allow_html=True
    )

st.markdown("<br>", unsafe_allow_html=True)

tab_saisie, tab_prevision, tab_pop, tab_seuils, tab_modele = st.tabs(
    ["📋 Saisie & Prédiction", "📈 Prévision 24h", "👥 Groupes à risque", "🏥 Seuils OMS", "⊡ Modèle"]
)

# ---------------------------------------------------------------------------
# TAB 1 — Saisie & Prédiction
# ---------------------------------------------------------------------------
with tab_saisie:
    st.markdown('<div class="aw-card">', unsafe_allow_html=True)
    st.markdown('<div class="aw-title">📋 Saisie des données météorologiques</div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        temp = st.number_input("🌡 Température (°C)", value=-2.0, min_value=-40.0, max_value=50.0, step=0.5)
        dewp = st.number_input("💧 Point de rosée — DEWP (°C)", value=-18.0, min_value=-50.0, max_value=30.0, step=0.5)
    with c2:
        pres = st.number_input("🔵 Pression atmosphérique (hPa)", value=1018.0, min_value=950.0, max_value=1060.0, step=1.0)
        iws = st.number_input("🌬 Vitesse cumulée du vent — Iws (m/s)", value=3.5, min_value=0.0, max_value=200.0, step=0.5)
    with c3:
        wind_dir = st.selectbox("🧭 Direction du vent", ["SE", "NW", "NE", "cv"], format_func=lambda w: f"{WIND_LABELS[w]} ({w})")
        is_snow = st.number_input("❄ Neige cumulée — Is (heures)", value=0.0, min_value=0.0, max_value=24.0, step=1.0)

    c4, c5, c6 = st.columns(3)
    with c4:
        hour = st.slider("🕐 Heure de la prédiction", 0, 23, 22)
    with c5:
        lag1 = st.number_input("📊 PM2.5 il y a 1h (µg/m³)", value=69.0, min_value=0.0, max_value=1000.0, step=1.0)
    with c6:
        lag2 = st.number_input("📊 PM2.5 il y a 2h (µg/m³)", value=62.0, min_value=0.0, max_value=1000.0, step=1.0)

    run = st.button("🔮 Prédire la qualité de l'air", type="primary")
    st.markdown('</div>', unsafe_allow_html=True)

    month = datetime.now().month
    meteo_now = (dewp, temp, pres, iws, is_snow, 0.0)

    if run:
        st.session_state["pm_now"] = predict_point(model, scaler, iso, feature_cols, hour, month, wind_dir, lag1, lag2, lag2, meteo_now)
        st.session_state["df24"] = predict_24h(model, scaler, iso, feature_cols, clim, hour, month, wind_dir, lag1, lag2, meteo_now)
        st.session_state["hour_ref"] = hour

    if "pm_now" in st.session_state:
        pm = st.session_state["pm_now"]
        lv = get_level(pm)
        conf_lo, conf_hi = max(0, pm - metrics["mae_apres_calibration"]), pm + metrics["mae_apres_calibration"]

        st.markdown(
            f'<div class="aw-card" style="border-color:{lv["color"]}66;background:{lv["color"]}14;">'
            f'<div style="display:flex;align-items:center;gap:24px;">'
            f'<div style="width:100px;height:100px;border-radius:50%;border:3px solid {lv["color"]};'
            f'display:flex;flex-direction:column;align-items:center;justify-content:center;flex-shrink:0;">'
            f'<div style="font-size:24px;font-weight:700;color:{lv["color"]};">{pm:.1f}</div>'
            f'<div style="font-size:11px;color:var(--t2);">µg/m³</div></div>'
            f'<div>'
            f'<div style="font-size:22px;font-weight:700;color:{lv["color"]};">{lv["label"]}</div>'
            f'<div style="font-size:13px;color:var(--t2);margin-top:2px;">Seuil : {lv["lo"]}–{lv["hi"] if lv["hi"]<9999 else "∞"} µg/m³ · Intervalle : [{conf_lo:.1f} – {conf_hi:.1f}]</div>'
            f'<div style="margin-top:12px;font-size:13px;color:var(--t1);line-height:1.6;border-top:1px solid rgba(255,255,255,.1);padding-top:10px;">{lv["rec"]}</div>'
            f'</div></div></div>', unsafe_allow_html=True
        )

        # Jauge
        pct = min(pm / 300 * 100, 98)
        st.markdown('<div class="aw-card">', unsafe_allow_html=True)
        st.markdown('<div class="aw-title">📏 Position sur l\'échelle sanitaire</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="aw-gauge-track"></div>'
            f'<div style="position:relative;height:0;">'
            f'<div style="position:absolute;top:-24px;left:{pct}%;transform:translateX(-50%);'
            f'width:16px;height:16px;border-radius:50%;background:{lv["color"]};border:3px solid var(--bg2);"></div></div>'
            f'<div style="display:flex;justify-content:space-between;font-size:10px;color:var(--t3);margin-top:6px;">'
            f'<span>0</span><span>25</span><span>50</span><span>75</span><span>150</span><span>300+</span></div>',
            unsafe_allow_html=True
        )
        st.markdown('</div>', unsafe_allow_html=True)

        # Groupes à risque pour ce niveau
        st.markdown('<div class="aw-card">', unsafe_allow_html=True)
        st.markdown(f'<div class="aw-title">👥 Recommandations par profil — niveau {lv["label"]}</div>', unsafe_allow_html=True)
        pcols = st.columns(4)
        icons = {"Personne saine": "🏃", "Asthmatique": "🫁", "Enfants": "👶", "Personnes âgées": "👴"}
        for i, (name, rec) in enumerate(lv["pops"].items()):
            with pcols[i]:
                st.markdown(
                    f'<div class="aw-pop-card" style="flex-direction:column;">'
                    f'<div style="font-size:22px;">{icons[name]}</div>'
                    f'<div style="font-size:12px;font-weight:600;margin-top:4px;">{name}</div>'
                    f'<div style="font-size:11px;color:var(--t2);margin-top:4px;">{rec}</div></div>',
                    unsafe_allow_html=True
                )
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown(
            '<div class="aw-disclaimer">⚠ Prédiction générée par le modèle MLP entraîné '
            f'(MAE ±{metrics["mae_apres_calibration"]:.1f} µg/m³ · R² {metrics["r2_apres_calibration"]:.4f}). '
            'Rappel : le modèle estime la PM2.5 de l\'heure courante (nowcasting) à partir de la météo et de '
            'l\'historique récent ; la prévision 24h (onglet suivant) est obtenue par simulation récursive, donc '
            'l\'incertitude réelle croît avec l\'horizon. Ne constitue pas un dispositif médical certifié. '
            'Données d\'entraînement : Beijing PM2.5 Dataset — UCI Machine Learning Repository.</div>',
            unsafe_allow_html=True
        )
    else:
        st.info("Renseignez les données météo ci-dessus puis cliquez sur **Prédire** pour voir le résultat.")

# ---------------------------------------------------------------------------
# TAB 2 — Prévision 24h
# ---------------------------------------------------------------------------
with tab_prevision:
    if "df24" not in st.session_state:
        st.markdown(
            '<div class="aw-card" style="text-align:center;padding:50px;color:var(--t3);">'
            '<div style="font-size:36px;margin-bottom:10px;">📋</div>'
            'Effectuez d\'abord une prédiction dans l\'onglet <strong style="color:var(--acc);">Saisie & Prédiction</strong>.'
            '</div>', unsafe_allow_html=True
        )
    else:
        df24 = st.session_state["df24"]
        hour_ref = st.session_state["hour_ref"]

        st.markdown('<div class="aw-card">', unsafe_allow_html=True)
        st.markdown(f'<div class="aw-title">📈 Prévision PM2.5 sur 24 heures — Heure de référence : {hour_ref:02d}h00</div>', unsafe_allow_html=True)

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(12, 3.2))
        fig.patch.set_facecolor("#111827")
        ax.set_facecolor("#111827")
        bars = ax.bar(range(24), df24["pm25"], color=df24["color"], edgecolor="#0B0F1A", linewidth=0.5)
        ax.set_xticks(range(24))
        ax.set_xticklabels([f"{h:02d}" for h in df24["hour"]], fontsize=8, color="#8B96B0")
        ax.tick_params(axis='y', colors="#8B96B0", labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#1A2235")
        ax.set_ylabel("PM2.5 (µg/m³)", color="#8B96B0", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig)

        legend_html = "".join(
            f'<span style="display:inline-flex;align-items:center;gap:4px;font-size:11px;color:var(--t2);margin-right:14px;">'
            f'<span style="width:8px;height:8px;border-radius:50%;background:{lv["color"]};display:inline-block;"></span>'
            f'{lv["label"]} ({lv["lo"]}–{lv["hi"] if lv["hi"]<9999 else "∞"})</span>'
            for lv in LEVELS
        )
        st.markdown(f'<div style="margin-top:8px;">{legend_html}</div>', unsafe_allow_html=True)

        if (df24["pm25"] >= 75).any():
            first_bad = df24[df24["pm25"] >= 75].iloc[0]
            maxrow = df24.loc[df24["pm25"].idxmax()]
            st.markdown(
                f'<div class="aw-disclaimer" style="border-left-color:var(--mau);background:var(--mau-bg);color:#fca5a5;">'
                f'⚠ Seuil <strong>Mauvais</strong> dépassé à partir de <strong>{int(first_bad["hour"]):02d}h00</strong>. '
                f'Pic prévu : <strong>{maxrow["pm25"]:.1f} µg/m³</strong> à {int(maxrow["hour"]):02d}h00. '
                f'Personnes vulnérables : restez à l\'intérieur.</div>', unsafe_allow_html=True
            )
        st.markdown('</div>', unsafe_allow_html=True)

        # Bulletin heure par heure
        st.markdown('<div class="aw-card">', unsafe_allow_html=True)
        st.markdown('<div class="aw-title">🕐 Bulletin heure par heure</div>', unsafe_allow_html=True)
        cols = st.columns(6)
        for i, row in df24.iterrows():
            with cols[i % 6]:
                st.markdown(
                    f'<div style="background:{row["color"]}22;border-radius:6px;padding:8px 4px;text-align:center;margin-bottom:6px;">'
                    f'<div style="font-size:9px;color:var(--t3);">{int(row["hour"]):02d}h</div>'
                    f'<div style="font-size:13px;font-weight:600;color:{row["color"]};">{row["pm25"]:.1f}</div>'
                    f'<div style="font-size:8px;color:{row["color"]};">{row["level"]}</div></div>',
                    unsafe_allow_html=True
                )

        avg, mx, mn = df24["pm25"].mean(), df24["pm25"].max(), df24["pm25"].min()
        max_h = int(df24.loc[df24["pm25"].idxmax(), "hour"])
        bad_hours = int((df24["pm25"] >= 75).sum())
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Moyenne", f"{avg:.1f} µg/m³", get_level(avg)["label"])
        s2.metric("Maximum", f"{mx:.1f} µg/m³", f"à {max_h:02d}h")
        s3.metric("Minimum", f"{mn:.1f} µg/m³", get_level(mn)["label"])
        s4.metric("Heures Mauvais+", f"{bad_hours}h", f"{round(bad_hours/24*100)}% de la journée")
        st.markdown('</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# TAB 3 — Groupes à risque
# ---------------------------------------------------------------------------
with tab_pop:
    st.markdown('<div class="aw-card">', unsafe_allow_html=True)
    st.markdown('<div class="aw-title">👥 Recommandations par groupe de population</div>', unsafe_allow_html=True)
    pop_names = ["Personne saine", "Asthmatique", "Enfants", "Personnes âgées"]
    table_rows = []
    for lv in LEVELS:
        row = {"Niveau": lv["label"]}
        for name in pop_names:
            row[name] = lv["pops"][name]
        table_rows.append(row)
    st.dataframe(pd.DataFrame(table_rows).set_index("Niveau"), use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    if "pm_now" in st.session_state:
        lv = get_level(st.session_state["pm_now"])
        st.markdown('<div class="aw-card">', unsafe_allow_html=True)
        st.markdown(f'<div class="aw-title">📌 Niveau actuel : {lv["label"]} ({st.session_state["pm_now"]:.1f} µg/m³)</div>', unsafe_allow_html=True)
        pcols = st.columns(4)
        icons = {"Personne saine": "🏃", "Asthmatique": "🫁", "Enfants": "👶", "Personnes âgées": "👴"}
        for i, (name, rec) in enumerate(lv["pops"].items()):
            with pcols[i]:
                st.markdown(
                    f'<div class="aw-pop-card" style="flex-direction:column;">'
                    f'<div style="font-size:22px;">{icons[name]}</div>'
                    f'<div style="font-size:12px;font-weight:600;margin-top:4px;">{name}</div>'
                    f'<div style="font-size:11px;color:var(--t2);margin-top:4px;">{rec}</div></div>',
                    unsafe_allow_html=True
                )
        st.markdown('</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# TAB 4 — Seuils OMS
# ---------------------------------------------------------------------------
with tab_seuils:
    st.markdown('<div class="aw-card">', unsafe_allow_html=True)
    st.markdown('<div class="aw-title">🏥 Seuils sanitaires PM2.5</div>', unsafe_allow_html=True)
    for lv in LEVELS:
        st.markdown(
            f'<div class="aw-seuil-row">'
            f'<div class="aw-dot" style="background:{lv["color"]};"></div>'
            f'<div style="min-width:90px;font-size:12px;font-weight:600;color:{lv["color"]};">{lv["label"]}</div>'
            f'<div style="min-width:80px;font-size:11px;color:var(--t2);font-family:monospace;">{lv["lo"]}–{lv["hi"] if lv["hi"]<9999 else "∞"} µg/m³</div>'
            f'<div style="font-size:11px;color:var(--t3);flex:1;">{lv["rec"]}</div></div>',
            unsafe_allow_html=True
        )
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="aw-card">', unsafe_allow_html=True)
    st.markdown('<div class="aw-title">📊 Indice de qualité de l\'air (IQA) — référentiel</div>', unsafe_allow_html=True)
    iqa_cols = st.columns(3)
    iqa_data = [
        ("0–50", "Bon", "#22C55E", "Qualité satisfaisante, risque faible."),
        ("51–100", "Modéré", "#EAB308", "Personnes très sensibles affectées."),
        ("101–150", "Dégradé", "#F97316", "Groupes sensibles : effets possibles."),
        ("151–200", "Malsain", "#EF4444", "Toute personne peut être affectée."),
        ("201–300", "Très malsain", "#A855F7", "Alerte sanitaire généralisée."),
        ("301–500", "Dangereux", "#7C3AED", "Urgence sanitaire. Confinement."),
    ]
    for i, (rng, label, color, desc) in enumerate(iqa_data):
        with iqa_cols[i % 3]:
            st.markdown(
                f'<div style="background:var(--bg3);border-radius:8px;padding:10px 12px;border-top:3px solid {color};margin-bottom:10px;">'
                f'<div style="font-size:12px;font-weight:600;color:{color};">{label}</div>'
                f'<div style="font-size:11px;font-family:monospace;color:var(--t2);margin:3px 0;">{rng}</div>'
                f'<div style="font-size:10px;color:var(--t3);">{desc}</div></div>',
                unsafe_allow_html=True
            )
    st.markdown('</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# TAB 5 — Modèle
# ---------------------------------------------------------------------------
with tab_modele:
    m1, m2, m3 = st.columns(3)
    m1.metric("MAE (après calibration)", f"{metrics['mae_apres_calibration']:.2f} µg/m³")
    m2.metric("RMSE (après calibration)", f"{metrics['rmse_apres_calibration']:.2f} µg/m³")
    m3.metric("R² (après calibration)", f"{metrics['r2_apres_calibration']:.4f}")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="aw-card">', unsafe_allow_html=True)
        st.markdown('<div class="aw-title">🏗 Architecture MLP</div>', unsafe_allow_html=True)
        st.markdown(
            "Entrée (21) → Dense 256 (BN+Drop) → Dense 128 (BN+Drop) → "
            "[Dense 64 (BN+Drop) + projection résiduelle] → Dense 32 → Sortie (1)"
        )
        st.markdown(
            '<div style="font-size:12px;color:var(--t2);line-height:1.8;margin-top:10px;">'
            '<strong style="color:var(--t1);">Régularisation :</strong> BatchNorm + Dropout(0,30) + L2(5e-4)<br>'
            '<strong style="color:var(--t1);">Skip-connection :</strong> couche Dense 64 (résiduelle)<br>'
            '<strong style="color:var(--t1);">Loss :</strong> Huber (δ=1,0) — robuste aux outliers PM2.5<br>'
            '<strong style="color:var(--t1);">Optimiseur :</strong> Adam (lr=8e-4)<br>'
            '<strong style="color:var(--t1);">Calibration :</strong> Isotonic Regression (post-entraînement)</div>',
            unsafe_allow_html=True
        )
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="aw-card">', unsafe_allow_html=True)
        st.markdown('<div class="aw-title">📚 Source & informations</div>', unsafe_allow_html=True)
        st.markdown(
            '<div style="font-size:12px;color:var(--t2);line-height:1.8;">'
            '<strong style="color:var(--t1);">Données :</strong> Beijing PM2.5 Dataset — UCI (2010-2014, 43 824 obs.)<br>'
            '<strong style="color:var(--t1);">Cadre :</strong> M1 IA DATA · ISM Dakar · Sujet 5<br>'
            '<strong style="color:var(--t1);">Paramètres :</strong> 58 049 (entraînables) · 21 features d\'entrée<br>'
            '<strong style="color:var(--t1);">Best epoch :</strong> 124 / 300 (EarlyStopping patience=20)</div>',
            unsafe_allow_html=True
        )
        st.markdown('</div>', unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="aw-card">', unsafe_allow_html=True)
        st.markdown('<div class="aw-title">📉 Courbe d\'apprentissage</div>', unsafe_allow_html=True)
        st.image(str(ARTIFACTS_DIR / "loss_curve.png"), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="aw-card">', unsafe_allow_html=True)
        st.markdown('<div class="aw-title">🎯 Prédit vs Réel (test set)</div>', unsafe_allow_html=True)
        st.image(str(ARTIFACTS_DIR / "pred_vs_true.png"), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    if (ARTIFACTS_DIR / "ablation.json").exists():
        ablation = json.load(open(ARTIFACTS_DIR / "ablation.json"))
        st.markdown('<div class="aw-card">', unsafe_allow_html=True)
        st.markdown('<div class="aw-title">🔬 Étude d\'ablation — météo seule vs historique seul</div>', unsafe_allow_html=True)
        ab_df = pd.DataFrame(ablation).T.rename(columns={"n_features": "Nb features", "MAE": "MAE", "RMSE": "RMSE", "R2": "R²"})
        ab_df.index = ["Météo seule", "Historique PM2.5 seul", "Modèle complet"]
        st.dataframe(ab_df, use_container_width=True)
        st.caption(
            "L'historique PM2.5 (lags courts) porte l'essentiel de la performance (R²=0,94) — "
            "la météo seule reste un signal réel (R²=0,54) mais bien plus modeste. Voir le mémoire "
            "pour la discussion complète (nowcasting vs prévision à horizon fixe)."
        )
        st.markdown('</div>', unsafe_allow_html=True)
