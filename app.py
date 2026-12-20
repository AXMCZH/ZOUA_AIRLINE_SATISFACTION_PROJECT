"""
Airline Passenger Satisfaction Predictor
Application Streamlit professionnelle basée sur un réseau de neurones TensorFlow.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# =============================================================================
# CONFIG
# =============================================================================
ARTEFACTS_DIR = Path(__file__).resolve().parent / "artefacts"
MODEL_PATH = ARTEFACTS_DIR / "poids_modele.npz"  # poids extraits du .keras (sans TensorFlow)
PREPROC_PATH = ARTEFACTS_DIR / "preprocesseur.joblib"
META_PATH = ARTEFACTS_DIR / "metadata.json"

st.set_page_config(
    page_title="Airline Satisfaction Predictor",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Styles CSS
st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.1rem;
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        color: #64748b;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }
    div[data-testid="stMetric"] {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 12px 16px;
    }
    .result-box {
        border-radius: 16px;
        padding: 1.5rem 1.75rem;
        margin: 1rem 0 1.5rem 0;
        border: 1px solid transparent;
    }
    .result-satisfied {
        background: linear-gradient(135deg, #ecfdf5 0%, #d1fae5 100%);
        border-color: #6ee7b7;
    }
    .result-dissatisfied {
        background: linear-gradient(135deg, #fef2f2 0%, #fee2e2 100%);
        border-color: #fca5a5;
    }
    .result-title {
        font-size: 1.35rem;
        font-weight: 700;
        margin-bottom: 0.35rem;
    }
    .result-proba {
        font-size: 0.95rem;
        color: #475569;
    }
    .section-header {
        font-size: 1.05rem;
        font-weight: 600;
        color: #1e293b;
        margin: 0.8rem 0 0.4rem 0;
    }
    .footer {
        color: #94a3b8;
        font-size: 0.85rem;
        text-align: center;
        margin-top: 2rem;
        padding-top: 1rem;
        border-top: 1px solid #e2e8f0;
    }
    div.stButton > button[kind="primary"] {
        border-radius: 10px;
        font-weight: 600;
        height: 3rem;
    }
    section[data-testid="stSidebar"] {
        background: #f8fafc;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# FEATURE ENGINEERING (identique à l'entraînement)
# =============================================================================
SERVICE_COLS = [
    "Inflight wifi service",
    "Departure/Arrival time convenient",
    "Ease of Online booking",
    "Gate location",
    "Food and drink",
    "Online boarding",
    "Seat comfort",
    "Inflight entertainment",
    "On-board service",
    "Leg room service",
    "Baggage handling",
    "Checkin service",
    "Inflight service",
    "Cleanliness",
]

SERVICE_LABELS_FR = {
    "Inflight wifi service": "Wi-Fi à bord",
    "Departure/Arrival time convenient": "Horaires pratiques",
    "Ease of Online booking": "Facilité réservation en ligne",
    "Gate location": "Emplacement de la porte",
    "Food and drink": "Nourriture & boissons",
    "Online boarding": "Embarquement en ligne",
    "Seat comfort": "Confort du siège",
    "Inflight entertainment": "Divertissement à bord",
    "On-board service": "Service à bord",
    "Leg room service": "Espace pour les jambes",
    "Baggage handling": "Gestion des bagages",
    "Checkin service": "Service d'enregistrement",
    "Inflight service": "Service en vol",
    "Cleanliness": "Propreté",
}


def ajouter_variables(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "Arrival Delay in Minutes" in df.columns:
        med = df["Arrival Delay in Minutes"].median()
        if pd.isna(med):
            med = 0.0
        df["Arrival Delay in Minutes"] = df["Arrival Delay in Minutes"].fillna(med)

    df["Total_Delay"] = (
        df["Departure Delay in Minutes"] + df["Arrival Delay in Minutes"]
    )
    df["Delay_Diff"] = (
        df["Arrival Delay in Minutes"] - df["Departure Delay in Minutes"]
    )
    df["Has_Departure_Delay"] = (df["Departure Delay in Minutes"] > 0).astype(int)
    df["Has_Arrival_Delay"] = (df["Arrival Delay in Minutes"] > 0).astype(int)
    df["Severe_Delay"] = (df["Total_Delay"] > 60).astype(int)

    present = [c for c in SERVICE_COLS if c in df.columns]
    df["Service_Score_Mean"] = df[present].mean(axis=1)
    df["Service_Score_Min"] = df[present].min(axis=1)
    df["Service_Score_Std"] = df[present].std(axis=1).fillna(0)
    df["Distance_per_Age"] = df["Flight Distance"] / (df["Age"] + 1)
    return df


# =============================================================================
# CHARGEMENT DES ARTEFACTS
# =============================================================================
@st.cache_resource(show_spinner="Chargement du modèle…")
def load_artefacts():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Modèle introuvable : {MODEL_PATH}\n"
            "Vérifiez que poids_modele.npz est dans le dossier artefacts/."
        )
    model = dict(np.load(MODEL_PATH))
    preprocesseur = joblib.load(PREPROC_PATH)
    with open(META_PATH, encoding="utf-8") as f:
        metadata = json.load(f)
    return model, preprocesseur, metadata


def forward(w: dict, x: np.ndarray) -> np.ndarray:
    """Propagation avant de l'ANN (inférence) :
    Dense(relu) -> BatchNorm -> Dense(relu) -> BatchNorm -> Dense(sigmoïde).
    Les Dropout sont inactifs à l'inférence."""
    eps = 1e-3  # epsilon de BatchNormalization dans Keras
    h = np.maximum(x @ w["W0"] + w["b0"], 0)
    h = (h - w["mean0"]) / np.sqrt(w["var0"] + eps) * w["gamma0"] + w["beta0"]
    h = np.maximum(h @ w["W1"] + w["b1"], 0)
    h = (h - w["mean1"]) / np.sqrt(w["var1"] + eps) * w["gamma1"] + w["beta1"]
    z = h @ w["W2"] + w["b2"]
    return 1.0 / (1.0 + np.exp(-z))


def predict_passenger(model, preprocesseur, metadata: dict, passenger: dict):
    features = metadata["variables_finales"]
    classes = metadata["classes"]

    row = ajouter_variables(pd.DataFrame([passenger]))
    for col in features:
        if col not in row.columns:
            row[col] = 0

    x = preprocesseur.transform(row[features]).astype("float32")
    proba = float(forward(model, x)[0, 0])
    label = classes[int(proba >= 0.5)]
    return label, proba


# =============================================================================
# UI HELPERS
# =============================================================================
def render_result(label: str, proba: float):
    is_satisfied = label == "satisfied"
    css_class = "result-satisfied" if is_satisfied else "result-dissatisfied"
    emoji = "✅" if is_satisfied else "⚠️"
    title = (
        "Passager satisfait"
        if is_satisfied
        else "Passager neutre ou insatisfait"
    )
    proba_satisfied = proba
    proba_other = 1.0 - proba

    st.markdown(
        f"""
        <div class="result-box {css_class}">
            <div class="result-title">{emoji} {title}</div>
            <div class="result-proba">
                Probabilité « satisfied » : <b>{proba_satisfied:.1%}</b>
                &nbsp;·&nbsp;
                Probabilité « neutral or dissatisfied » : <b>{proba_other:.1%}</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(proba_satisfied, text=f"Confiance « satisfied » : {proba_satisfied:.1%}")


def build_passenger_dict(
    gender,
    customer_type,
    age,
    type_of_travel,
    travel_class,
    flight_distance,
    dep_delay,
    arr_delay,
    notes: dict,
) -> dict:
    return {
        "Gender": gender,
        "Customer Type": customer_type,
        "Age": int(age),
        "Type of Travel": type_of_travel,
        "Class": travel_class,
        "Flight Distance": int(flight_distance),
        "Departure Delay in Minutes": int(dep_delay),
        "Arrival Delay in Minutes": float(arr_delay),
        **notes,
    }


# =============================================================================
# APPLICATION
# =============================================================================
def main():
    # ---- Header ----
    st.markdown(
        '<p class="main-title">✈️ Airline Satisfaction Predictor</p>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="subtitle">'
        "Prédiction de la satisfaction passager à partir d’un réseau de neurones "
        "(TensorFlow / Keras). Saisissez le profil et les notes de service pour "
        "obtenir une estimation en temps réel."
        "</p>",
        unsafe_allow_html=True,
    )

    # ---- Load model ----
    try:
        model, preprocesseur, metadata = load_artefacts()
    except Exception as exc:
        st.error(f"Impossible de charger les artefacts.\n\n`{exc}`")
        st.info(
            "Placez le dossier `artefacts/` (modèle, préprocesseur, metadata) "
            "à côté de ce script, ou exécutez le notebook d’entraînement."
        )
        st.stop()

    champs = metadata["champs_saisie"]
    metriques = metadata.get("metriques_test", {})
    comparaison = metadata.get("comparaison_modeles", [])

    # ---- KPI bar ----
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Accuracy (test)", f"{metriques.get('accuracy', 0):.1%}")
    k2.metric("Balanced Accuracy", f"{metriques.get('accuracy_equilibree', 0):.1%}")
    k3.metric("F1-score", f"{metriques.get('f1', 0):.1%}")
    k4.metric("AUC-ROC", f"{metriques.get('auc', 0):.3f}")

    st.divider()


    # SIDEBAR — Profil passager
    
    with st.sidebar:
        st.header("👤 Profil du passager")

        st.markdown("**Identité & voyage**")
        gender = st.selectbox(
            "Genre",
            options=champs["Gender"]["valeurs"],
            index=0,
        )
        customer_type = st.selectbox(
            "Type de client",
            options=champs["Customer Type"]["valeurs"],
            index=0,
            help="Loyal Customer = client fidèle",
        )
        type_of_travel = st.selectbox(
            "Motif du voyage",
            options=champs["Type of Travel"]["valeurs"],
            index=0,
        )
        travel_class = st.selectbox(
            "Classe",
            options=champs["Class"]["valeurs"],
            index=champs["Class"]["valeurs"].index("Business")
            if "Business" in champs["Class"]["valeurs"]
            else 0,
        )

        age = st.slider(
            "Âge",
            min_value=int(champs["Age"]["min"]),
            max_value=int(champs["Age"]["max"]),
            value=int(champs["Age"]["defaut"]),
        )
        flight_distance = st.slider(
            "Distance de vol (miles)",
            min_value=int(champs["Flight Distance"]["min"]),
            max_value=min(int(champs["Flight Distance"]["max"]), 5000),
            value=int(champs["Flight Distance"]["defaut"]),
            step=50,
        )

        st.markdown("**Retards**")
        dep_delay = st.number_input(
            "Retard au départ (min)",
            min_value=0,
            max_value=int(champs["Departure Delay in Minutes"]["max"]),
            value=0,
            step=5,
        )
        arr_delay = st.number_input(
            "Retard à l’arrivée (min)",
            min_value=0.0,
            max_value=float(champs["Arrival Delay in Minutes"]["max"]),
            value=0.0,
            step=5.0,
        )

        st.caption(
            "Les variables dérivées (score de service, retards cumulés, etc.) "
            "sont calculées automatiquement."
        )


    # MAIN — Notes de service
   
    st.markdown(
        '<p class="section-header">⭐ Notes de service (0 = non concerné / N/A · 1–5 = note)</p>',
        unsafe_allow_html=True,
    )

    # Presets rapides
    preset_col1, preset_col2, preset_col3, _ = st.columns([1, 1, 1, 2])
    with preset_col1:
        if st.button("Excellent (tout 5)", use_container_width=True):
            st.session_state["preset"] = 5
    with preset_col2:
        if st.button("Moyen (tout 3)", use_container_width=True):
            st.session_state["preset"] = 3
    with preset_col3:
        if st.button("Faible (tout 1)", use_container_width=True):
            st.session_state["preset"] = 1

    default_note = st.session_state.get("preset", 3)

    notes = {}
    cols = st.columns(4)
    for idx, col_name in enumerate(SERVICE_COLS):
        label = SERVICE_LABELS_FR.get(col_name, col_name)
        with cols[idx % 4]:
            notes[col_name] = st.slider(
                label,
                min_value=0,
                max_value=5,
                value=default_note,
                key=f"svc_{col_name}",
            )

    st.divider()

    # ---- Bouton prédiction ----
    predict_clicked = st.button(
        "  Prédire la satisfaction",
        type="primary",
        use_container_width=True,
    )

    if predict_clicked:
        passenger = build_passenger_dict(
            gender=gender,
            customer_type=customer_type,
            age=age,
            type_of_travel=type_of_travel,
            travel_class=travel_class,
            flight_distance=flight_distance,
            dep_delay=dep_delay,
            arr_delay=arr_delay,
            notes=notes,
        )

        with st.spinner("Inférence en cours…"):
            label, proba = predict_passenger(
                model, preprocesseur, metadata, passenger
            )

        render_result(label, proba)

        # Détails
        with st.expander(" Données envoyées au modèle", expanded=False):
            st.json(passenger)

        with st.expander(" Variables dérivées (feature engineering)", expanded=False):
            derived = ajouter_variables(pd.DataFrame([passenger])).iloc[0]
            derived_cols = [
                "Total_Delay",
                "Delay_Diff",
                "Has_Departure_Delay",
                "Has_Arrival_Delay",
                "Severe_Delay",
                "Service_Score_Mean",
                "Service_Score_Min",
                "Service_Score_Std",
                "Distance_per_Age",
            ]
            st.dataframe(
                pd.DataFrame(
                    {
                        "Variable": derived_cols,
                        "Valeur": [round(float(derived[c]), 3) for c in derived_cols],
                    }
                ),
                hide_index=True,
                use_container_width=True,
            )

    # Comparaison des modèles
    
    with st.expander(" Performance des modèles (jeu de test)", expanded=False):
        if comparaison:
            df_comp = pd.DataFrame(comparaison)
            if "AUC" in df_comp.columns:
                df_comp = df_comp.sort_values("AUC", ascending=False)
            st.dataframe(
                df_comp.style.format(
                    {
                        "Accuracy": "{:.4f}",
                        "Balanced Acc": "{:.4f}",
                        "F1": "{:.4f}",
                        "AUC": "{:.4f}",
                    },
                    na_rep="—",
                ),
                use_container_width=True,
                hide_index=True,
            )
            st.caption(
                "Le modèle déployé est l’ANN TensorFlow. "
                "HistGradientBoosting peut être légèrement supérieur sur ce dataset."
            )
        else:
            st.info("Aucune comparaison disponible dans metadata.json.")

    # ---- Footer ----
    st.markdown(
        '<p class="footer">'
        "Airline Satisfaction Predictor · ANN TensorFlow/Keras · "
        "Artefacts générés par le notebook d’entraînement"
        "</p>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
