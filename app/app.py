"""Demo académica de priorización de revisiones de riesgo crediticio.

Ejecutar desde la raíz del repositorio: streamlit run app/app.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.config import FEATURE_LABELS, RAW_FEATURES, TARGET
from src.predict import load_artifacts, score

st.set_page_config(page_title="Riesgo de mora grave | TF1", page_icon="📊", layout="wide")


@st.cache_resource
def get_artifacts():
    return load_artifacts()


try:
    pipe, card = get_artifacts()
except FileNotFoundError:
    st.error("No se encontró el modelo guardado. Ejecuta primero python -m src.train desde la raíz del repositorio.")
    st.stop()

BASE = {
    "RevolvingUtilizationOfUnsecuredLines": 0.30,
    "age": 45,
    "NumberOfTime30-59DaysPastDueNotWorse": 0,
    "DebtRatio": 0.35,
    "MonthlyIncome": 5000.0,
    "NumberOfOpenCreditLinesAndLoans": 7,
    "NumberOfTimes90DaysLate": 0,
    "NumberRealEstateLoansOrLines": 1,
    "NumberOfTime60-89DaysPastDueNotWorse": 0,
    "NumberOfDependents": 0,
}
PRESETS = {
    "Personalizado": BASE,
    "Perfil con baja utilización": {**BASE, "RevolvingUtilizationOfUnsecuredLines": 0.10, "age": 52},
    "Uso alto y atrasos": {**BASE, "RevolvingUtilizationOfUnsecuredLines": 1.05, "age": 38,
                            "NumberOfTime30-59DaysPastDueNotWorse": 2, "NumberOfTimes90DaysLate": 1,
                            "NumberOfTime60-89DaysPastDueNotWorse": 1},
    "Ingreso no informado": {**BASE, "MonthlyIncome": None, "DebtRatio": 1200.0},
    "Código 98 en atrasos": {**BASE, "age": 29, "NumberOfTime30-59DaysPastDueNotWorse": 98,
                             "NumberOfTimes90DaysLate": 98, "NumberOfTime60-89DaysPastDueNotWorse": 98},
}

st.title("Riesgo de mora grave")
individual, batch, about = st.tabs(["Evaluar un cliente", "Priorizar un lote", "Sobre el modelo"])

with individual:
    profile_name = st.selectbox("Perfil", list(PRESETS))
    preset = PRESETS[profile_name]
    key = profile_name
    inputs, result = st.columns([1.8, 1], gap="large")

    with inputs:
        st.subheader("Datos del cliente")
        with st.container(border=True):
            first, second = st.columns(2)
            with first:
                util = st.number_input(FEATURE_LABELS["RevolvingUtilizationOfUnsecuredLines"], 0.0, 50.0,
                                       float(preset["RevolvingUtilizationOfUnsecuredLines"]), 0.05, key=f"util_{key}",
                                       help="1.0 equivale al límite de crédito rotativo utilizado por completo.")
                age = st.number_input("Edad", 18, 110, int(preset["age"]), key=f"age_{key}")
                lines = st.number_input("Líneas de crédito y préstamos abiertos", 0, 60,
                                        int(preset["NumberOfOpenCreditLinesAndLoans"]), key=f"lines_{key}")
                real_estate = st.number_input("Préstamos inmobiliarios", 0, 60,
                                              int(preset["NumberRealEstateLoansOrLines"]), key=f"estate_{key}")
            with second:
                income_missing = st.checkbox("Ingreso no informado", value=preset["MonthlyIncome"] is None,
                                             key=f"missing_{key}")
                if income_missing:
                    st.text_input("Ingreso mensual", value="", placeholder="No informado",
                                  disabled=True, key=f"income_empty_{key}")
                    income = np.nan
                else:
                    income = st.number_input("Ingreso mensual", 0.0, 500000.0,
                                             float(preset["MonthlyIncome"] or 5000.0), 100.0,
                                             key=f"income_{key}")
                debt = st.number_input("DebtRatio", 0.0, 400000.0, float(preset["DebtRatio"]), 0.05,
                                       key=f"debt_{key}",
                                       help="Con ingreso faltante, esta columna puede representar un monto y no una razón.")
                dependents = st.number_input("Dependientes", 0, 20, int(preset["NumberOfDependents"]),
                                             key=f"dependents_{key}")
        with st.expander("Historial de atrasos", expanded=True):
            late30, late60, late90 = st.columns(3)
            with late30:
                n30 = st.number_input("30 a 59 días", 0, 98,
                                      int(preset["NumberOfTime30-59DaysPastDueNotWorse"]), key=f"late30_{key}")
            with late60:
                n60 = st.number_input("60 a 89 días", 0, 98,
                                      int(preset["NumberOfTime60-89DaysPastDueNotWorse"]), key=f"late60_{key}")
            with late90:
                n90 = st.number_input("90 días o más", 0, 98,
                                      int(preset["NumberOfTimes90DaysLate"]), key=f"late90_{key}",
                                      help="96 y 98 son códigos especiales del dataset.")

        row = pd.DataFrame([{
            "RevolvingUtilizationOfUnsecuredLines": util,
            "age": age,
            "NumberOfTime30-59DaysPastDueNotWorse": n30,
            "DebtRatio": debt,
            "MonthlyIncome": np.nan if income_missing else income,
            "NumberOfOpenCreditLinesAndLoans": lines,
            "NumberOfTimes90DaysLate": n90,
            "NumberRealEstateLoansOrLines": real_estate,
            "NumberOfTime60-89DaysPastDueNotWorse": n60,
            "NumberOfDependents": dependents,
        }])[RAW_FEATURES]

    with result:
        st.subheader("Resultado")
        threshold = card["umbrales"]["cobertura"]["umbral"]
        probability = float(pipe.predict_proba(row)[:, 1][0])
        with st.container(border=True):
            st.metric("Probabilidad estimada de mora grave", f"{probability * 100:.1f}%")
            st.caption(f"Corte para la meta del TP: {threshold * 100:.1f}%, ajustado en validation para detectar el 70% de las moras.")
            if probability >= threshold:
                st.error("Se marcaría para revisión con esta regla.")
            else:
                st.success("No se marcaría para revisión con esta regla.")

    st.subheader("Qué influyó en este puntaje")
    try:
        from src.explain import local_contributions
        contributions, _ = local_contributions(pipe, row, top=20)
        if income_missing:
            contributions.loc[contributions["variable"] == "MonthlyIncome", "etiqueta"] = "Ingreso mensual (imputado)"
            contributions.loc[contributions["variable"] == "DebtRatio", "etiqueta"] = "DebtRatio (ingreso faltante)"
        fig, ax = plt.subplots(figsize=(8, 4.6))
        c = contributions.iloc[::-1]
        ax.barh(c["etiqueta"], c["contribucion"],
                color=np.where(c["contribucion"] > 0, "#D55E00", "#0072B2"))
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel("Aporte al puntaje interno (no son puntos porcentuales)")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Naranja aumenta el puntaje; azul lo reduce.")
    except Exception as exc:
        st.info(f"No se pudo generar la explicación SHAP ({type(exc).__name__}).")

with batch:
    uploaded = st.file_uploader("Archivo CSV con las diez variables originales", type="csv")
    sample_path = ROOT / "app" / "sample_clientes.csv"
    load_sample, clear_sample = st.columns([1, 3])
    with load_sample:
        if st.button("Usar 500 perfiles sintéticos", disabled=not sample_path.exists()):
            st.session_state["sample_loaded"] = True
    with clear_sample:
        if st.session_state.get("sample_loaded") and st.button("Quitar ejemplo"):
            st.session_state["sample_loaded"] = False

    try:
        data = (pd.read_csv(uploaded) if uploaded is not None else
                pd.read_csv(sample_path) if st.session_state.get("sample_loaded") else None)
    except Exception as exc:
        data = None
        st.error(f"No se pudo leer el CSV ({type(exc).__name__}).")

    if data is not None:
        missing = [column for column in RAW_FEATURES if column not in data.columns]
        if data.empty:
            st.error("El archivo no contiene clientes.")
        elif missing:
            st.error(f"Faltan columnas: {', '.join(missing)}")
        else:
            st.write(f"Hay {len(data):,} perfiles. Escribe cuántos quieres revisar; la app marcará los de mayor puntaje.")
            capacity = st.number_input("Cupo de revisión", min_value=1,
                                       max_value=len(data), value=None, step=1,
                                       placeholder=f"Número entre 1 y {len(data)}",
                                       help="Para explorar, prueba distintos cupos. En un uso real, el cupo debe venir de la capacidad del equipo.")
            if capacity is not None:
                try:
                    results = score(data, pipe, card, scenario="capacidad", capacity=int(capacity))
                except (ValueError, TypeError) as exc:
                    st.error(f"No se pudo puntuar el lote: {exc}")
                else:
                    results = results.sort_values("prob_mora_grave", ascending=False, kind="stable")
                    first, second, third = st.columns(3)
                    first.metric("Clientes puntuados", f"{len(results):,}")
                    second.metric("Cupo indicado", f"{capacity:,}")
                    third.metric("Parte del lote", f"{100 * capacity / len(results):.1f}%")
                    if TARGET in results.columns:
                        labels = pd.to_numeric(results[TARGET], errors="coerce")
                        if labels.notna().all() and labels.isin([0, 1]).all():
                            priority = results["prioridad_revision"].eq(1)
                            tp = int((priority & labels.eq(1)).sum())
                            fp = int((priority & labels.eq(0)).sum())
                            fn = int((~priority & labels.eq(1)).sum())
                            recall = tp / (tp + fn) if tp + fn else 0.0
                            precision = tp / (tp + fp) if tp + fp else 0.0
                            st.write(f"En este archivo etiquetado: recall {recall:.2f}; precision {precision:.2f}; "
                                     f"{tp} moras detectadas y {fp} falsos positivos.")
                            st.caption("Estas métricas describen solo este archivo; pueden cambiar en otro lote.")
                    columns = ["prioridad_revision", "prob_mora_grave",
                               "RevolvingUtilizationOfUnsecuredLines", "age",
                               "NumberOfTime30-59DaysPastDueNotWorse", "MonthlyIncome"]
                    if TARGET in results.columns:
                        columns.append(TARGET)
                    preview = results[columns].head(200).copy()
                    preview["prob_mora_grave"] = (100 * preview["prob_mora_grave"]).round(1)
                    preview = preview.rename(columns={"prioridad_revision": "Revisar",
                                                      "prob_mora_grave": "Probabilidad estimada (%)",
                                                      TARGET: "Mora observada", **FEATURE_LABELS})
                    st.dataframe(preview, hide_index=True, width="stretch")
                    st.caption("Se muestran los 200 primeros; la descarga contiene todo el lote.")
                    st.download_button("Descargar resultados completos", results.to_csv(index=False).encode("utf-8"),
                                       "resultados_riesgo.csv", "text/csv")

with about:
    st.subheader("Cómo funciona")
    st.write("Datos del cliente → limpieza e imputación dentro del pipeline → LightGBM → puntaje → regla de revisión elegida.")
    architecture = ROOT / "reports" / "figures" / "tf1_arquitectura.png"
    if architecture.exists():
        st.image(str(architecture), caption="Arquitectura de la solución")
    st.subheader("Referencias analizadas en validation")
    table = pd.DataFrame([
        {"Referencia": entry["nombre"], "Umbral": entry["umbral"],
         "Recall": entry["metricas_validation"]["recall"],
         "Precision": entry["metricas_validation"]["precision"],
         "% marcado": entry["metricas_validation"]["marcados_%"]}
        for entry in card["umbrales"].values()
    ])
    st.dataframe(table.round(3), hide_index=True, width="stretch")
    st.caption("El 10% corresponde al primer decil del ranking; sirve para estudiar concentración de moras, no es una capacidad observada. "
               "El costo 5 a 1 también es un supuesto de análisis. "
               "En un lote nuevo, el cupo se introduce como número de expedientes.")
    st.warning("Uso académico: no hay validación externa, costos reales ni evaluación completa de equidad. "
               "Los aportes SHAP describen el modelo, no prueban causas. La edad requiere revisión antes de cualquier uso real.")
