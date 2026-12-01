"""Demo en Streamlit: priorización de clientes con riesgo de mora grave.

Ejecutar desde la raíz del repo:   streamlit run app/app.py
Usa el pipeline guardado (models/credit_risk_pipeline.joblib), el mismo que se evaluó en el notebook 03.
No necesita internet.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.config import FEATURE_LABELS, RAW_FEATURES, SCENARIOS, TARGET
from src.evaluation import threshold_metrics
from src.predict import load_artifacts, score

st.set_page_config(page_title="Riesgo crediticio - TF1", page_icon="📊", layout="wide")


@st.cache_resource
def get_artifacts():
    return load_artifacts()


try:
    pipe, card = get_artifacts()
except FileNotFoundError:
    st.error("No se encontró el modelo guardado. Ejecuta primero `python -m src.train` desde la raíz del repositorio.")
    st.stop()

PRESETS = {
    "Personalizado": None,
    "Cliente típico, bajo riesgo": dict(RevolvingUtilizationOfUnsecuredLines=0.10, age=52, **{"NumberOfTime30-59DaysPastDueNotWorse": 0},
        DebtRatio=0.30, MonthlyIncome=5400.0, NumberOfOpenCreditLinesAndLoans=8, NumberOfTimes90DaysLate=0,
        NumberRealEstateLoansOrLines=1, **{"NumberOfTime60-89DaysPastDueNotWorse": 0}, NumberOfDependents=0),
    "Uso alto del crédito y atrasos": dict(RevolvingUtilizationOfUnsecuredLines=1.05, age=38, **{"NumberOfTime30-59DaysPastDueNotWorse": 2},
        DebtRatio=0.60, MonthlyIncome=3200.0, NumberOfOpenCreditLinesAndLoans=6, NumberOfTimes90DaysLate=1,
        NumberRealEstateLoansOrLines=0, **{"NumberOfTime60-89DaysPastDueNotWorse": 1}, NumberOfDependents=2),
    "Ingreso no informado": dict(RevolvingUtilizationOfUnsecuredLines=0.45, age=44, **{"NumberOfTime30-59DaysPastDueNotWorse": 0},
        DebtRatio=1200.0, MonthlyIncome=None, NumberOfOpenCreditLinesAndLoans=9, NumberOfTimes90DaysLate=0,
        NumberRealEstateLoansOrLines=1, **{"NumberOfTime60-89DaysPastDueNotWorse": 0}, NumberOfDependents=1),
    "Código 98 en atrasos": dict(RevolvingUtilizationOfUnsecuredLines=1.0, age=29, **{"NumberOfTime30-59DaysPastDueNotWorse": 98},
        DebtRatio=0.0, MonthlyIncome=2100.0, NumberOfOpenCreditLinesAndLoans=0, NumberOfTimes90DaysLate=98,
        NumberRealEstateLoansOrLines=0, **{"NumberOfTime60-89DaysPastDueNotWorse": 98}, NumberOfDependents=0),
}

# ------------------------------------------------------------------ barra lateral: umbral
st.sidebar.header("Umbral de decisión")
opciones = {SCENARIOS[k]["nombre"]: k for k in card["umbrales"]}
elegido = st.sidebar.radio("Escenario", list(opciones) + ["Personalizado"], index=0)
if elegido == "Personalizado":
    umbral = st.sidebar.slider("Probabilidad mínima para marcar al cliente", 0.01, 0.90, 0.15, 0.01)
    escenario_desc = "Umbral definido manualmente."
else:
    k = opciones[elegido]
    umbral = card["umbrales"][k]["umbral"]
    escenario_desc = SCENARIOS[k]["descripcion"]
    m = card["umbrales"][k]["metricas_validation"]
    st.sidebar.caption(escenario_desc)
    st.sidebar.markdown(f"**Umbral:** {umbral:.3f}  \n**En validation:** recall {m['recall']:.2f}, precision {m['precision']:.2f}, "
                        f"se marca al {m['marcados_%']:.1f}% de los clientes.")
st.sidebar.warning("Apoyo para **priorizar revisiones**. No aprueba ni rechaza créditos. Los costos de cada error no están en el dataset: "
                   "los escenarios son supuestos.")

st.title("Priorización de clientes por riesgo de mora grave")
st.caption(f"Give Me Some Credit · modelo: {card['modelo']} · ROC-AUC en validation {card['metricas_validation']['roc_auc']:.3f}")
tab1, tab2, tab3 = st.tabs(["Un cliente", "Lote de clientes (CSV)", "Sobre el modelo"])

# ------------------------------------------------------------------ un cliente
with tab1:
    preset = st.selectbox("Cargar un perfil de ejemplo", list(PRESETS))
    p = PRESETS[preset] or dict(RevolvingUtilizationOfUnsecuredLines=0.30, age=45, **{"NumberOfTime30-59DaysPastDueNotWorse": 0},
        DebtRatio=0.35, MonthlyIncome=5000.0, NumberOfOpenCreditLinesAndLoans=7, NumberOfTimes90DaysLate=0,
        NumberRealEstateLoansOrLines=1, **{"NumberOfTime60-89DaysPastDueNotWorse": 0}, NumberOfDependents=0)
    key = preset  # al cambiar de perfil se reinician los widgets
    c1, c2, c3 = st.columns(3)
    with c1:
        util = st.number_input(FEATURE_LABELS["RevolvingUtilizationOfUnsecuredLines"], 0.0, 50.0, float(p["RevolvingUtilizationOfUnsecuredLines"]), 0.05, key=f"u{key}",
                               help="Proporción del crédito rotativo que está usando. 1.0 = usa todo su límite.")
        edad = st.number_input("Edad", 18, 110, int(p["age"]), key=f"a{key}")
        dep = st.number_input("Dependientes", 0, 20, int(p["NumberOfDependents"]), key=f"d{key}")
    with c2:
        a30 = st.number_input("Atrasos de 30-59 días", 0, 98, int(p["NumberOfTime30-59DaysPastDueNotWorse"]), key=f"a30{key}")
        a60 = st.number_input("Atrasos de 60-89 días", 0, 98, int(p["NumberOfTime60-89DaysPastDueNotWorse"]), key=f"a60{key}")
        a90 = st.number_input("Atrasos de 90+ días", 0, 98, int(p["NumberOfTimes90DaysLate"]), key=f"a90{key}",
                              help="Los valores 96 y 98 son códigos especiales del dataset; el modelo los trata aparte.")
    with c3:
        sin_ing = st.checkbox("Ingreso no informado", value=p["MonthlyIncome"] is None, key=f"si{key}")
        ingreso = st.number_input("Ingreso mensual", 0.0, 500000.0, float(p["MonthlyIncome"] or 5000.0), 100.0, disabled=sin_ing, key=f"i{key}")
        deuda = st.number_input("DebtRatio", 0.0, 400000.0, float(p["DebtRatio"]), 0.05, key=f"dr{key}",
                                help="Cuando el ingreso no está informado, el dataset suele traer aquí un monto y no una razón.")
        lineas = st.number_input("Líneas de crédito y préstamos abiertos", 0, 60, int(p["NumberOfOpenCreditLinesAndLoans"]), key=f"l{key}")
        inmob = st.number_input("Préstamos inmobiliarios", 0, 60, int(p["NumberRealEstateLoansOrLines"]), key=f"r{key}")

    fila = pd.DataFrame([{
        "RevolvingUtilizationOfUnsecuredLines": util, "age": edad, "NumberOfTime30-59DaysPastDueNotWorse": a30,
        "DebtRatio": deuda, "MonthlyIncome": np.nan if sin_ing else ingreso, "NumberOfOpenCreditLinesAndLoans": lineas,
        "NumberOfTimes90DaysLate": a90, "NumberRealEstateLoansOrLines": inmob,
        "NumberOfTime60-89DaysPastDueNotWorse": a60, "NumberOfDependents": dep}])[RAW_FEATURES]
    res = score(fila, pipe, card, threshold=umbral)
    prob = float(res["prob_mora_grave"].iloc[0]); marcado = bool(res["prioridad_revision"].iloc[0])

    st.divider()
    r1, r2, r3 = st.columns(3)
    r1.metric("Probabilidad estimada de mora grave", f"{prob*100:.1f}%")
    r2.metric("Umbral del escenario", f"{umbral*100:.1f}%")
    r3.metric("Riesgo frente al promedio (6.7%)", f"{prob/0.0668:.1f} x")
    if marcado:
        st.error("**Priorizar para revisión.** La probabilidad supera el umbral del escenario.")
    else:
        st.success("**Sin prioridad de revisión** en este escenario.")
    st.caption("Es una probabilidad estimada por el modelo con las 10 variables del dataset, no una certeza ni un juicio sobre la persona.")

    try:
        from src.explain import local_contributions
        contrib, base = local_contributions(pipe, fila)
        fig, ax = plt.subplots(figsize=(7, 3.4))
        c = contrib.iloc[::-1]
        ax.barh(c["etiqueta"], c["contribucion"], color=np.where(c["contribucion"] > 0, "#D55E00", "#0072B2"))
        ax.axvline(0, color="k", lw=.8); ax.set_xlabel("Contribución al riesgo (log-odds, SHAP)  ← baja | sube →")
        ax.set_title("¿Qué variables empujan esta predicción?")
        plt.tight_layout(); st.pyplot(fig)
        st.caption("Rojo: aumenta el riesgo estimado; azul: lo reduce. Es una explicación de cómo razona el modelo, no de causas reales.")
    except Exception as e:  # la demo debe seguir funcionando aunque shap falle
        st.info(f"No se pudo generar la explicación SHAP ({type(e).__name__}).")

# ------------------------------------------------------------------ lote
with tab2:
    st.write("Sube un CSV con las columnas del dataset original (con o sin `SeriousDlqin2yrs` y `Unnamed: 0`).")
    sample = ROOT / "app" / "sample_clientes.csv"
    up = st.file_uploader("Archivo CSV", type="csv")
    usar = st.button("Usar el archivo de ejemplo (500 clientes de validation)", disabled=not sample.exists())
    data = pd.read_csv(up) if up is not None else (pd.read_csv(sample) if usar and sample.exists() else None)
    if data is not None:
        faltan = [c for c in RAW_FEATURES if c not in data.columns]
        if faltan:
            st.error(f"Faltan columnas: {faltan}")
        else:
            out = score(data, pipe, card, threshold=umbral).sort_values("prob_mora_grave", ascending=False)
            a, b = st.columns(2)
            a.metric("Clientes puntuados", f"{len(out):,}")
            b.metric("Marcados para revisión", f"{int(out['prioridad_revision'].sum()):,} ({out['prioridad_revision'].mean()*100:.1f}%)")
            if TARGET in out.columns and out[TARGET].notna().all():
                m = threshold_metrics(out[TARGET], out["prob_mora_grave"], umbral)
                st.write(f"Con la etiqueta real del archivo: **recall {m['recall']:.2f}**, **precision {m['precision']:.2f}** "
                         f"(detecta {m['TP']} de {m['TP']+m['FN']} moras; {m['FP']} falsos positivos).")
            st.dataframe(out.head(200), use_container_width=True)
            st.download_button("Descargar resultados (CSV)", out.to_csv(index=False).encode("utf-8"), "resultados_riesgo.csv", "text/csv")

# ------------------------------------------------------------------ modelo
with tab3:
    st.subheader("Cómo funciona")
    st.markdown("""
**Flujo:** cliente (10 variables) → limpieza (códigos 96/98, edad 0, recorte de extremos) → imputación → modelo → probabilidad → comparación con el umbral del escenario.
Todas las transformaciones se ajustaron **solo con train** y viajan dentro del mismo archivo del modelo, así la app y el notebook procesan igual.
""")
    st.subheader("Umbrales por escenario (calculados en validation)")
    filas = [{"Escenario": v["nombre"], "Umbral": v["umbral"], **{k: v["metricas_validation"][k] for k in ("recall", "precision", "marcados_%")}}
             for v in card["umbrales"].values()]
    st.dataframe(pd.DataFrame(filas).round(3), hide_index=True)
    st.subheader("Límites")
    st.markdown("""
- Los datos no traen fechas ni documentación de origen: no se sabe si el modelo sirve en otra población o época.
- No hay costos reales de cada error; los escenarios son supuestos para decidir cuánto revisar.
- Los códigos 96/98 no están confirmados; se tratan como una señal aparte.
- Las explicaciones SHAP describen al modelo, no causas.
""")
