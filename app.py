"""Group 20 - Steel Plate Fault Classifier (Streamlit app).

Run locally:  streamlit run app.py
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

import steel_features  # noqa: F401  (needed to load the pickled pipeline)
from steel_features import FEATURES, display_values, pretty

st.set_page_config(page_title = "Steel Plate Fault Classifier", page_icon = "🔩", layout = "wide")

FAULT_INFO = {
    "Bumps": "raised areas on the surface",
    "Dirtiness": "dull streak of dirt, usually elongated along the rolling direction",
    "K_Scratch": "scratch on thin A400 plates, often long in the x direction",
    "Other_Faults": "fault that does not belong to the six named types",
    "Pastry": "small flaky patch",
    "Stains": "small spot, almost always on thin A400 plates",
    "Z_Scratch": "scratch along the plate, tied to particular conveyers",
}
LOW_CONFIDENCE = 0.6


@st.cache_resource
def load_model():
    bundle = joblib.load("model.joblib")
    pipeline = bundle["pipeline"]
    explainer = shap.TreeExplainer(pipeline["model"])
    names = [pretty(n) for n in pipeline[:-1].get_feature_names_out()]
    return bundle, pipeline, explainer, names


@st.cache_data
def load_examples():
    return pd.read_csv("examples.csv")


bundle, pipeline, explainer, feature_names = load_model()
classes = bundle["classes"]
examples = load_examples()


def predict(frame):
    proba = pipeline.predict_proba(frame[FEATURES])
    return proba, proba.argmax(axis = 1)


def explain(frame):
    X_model = pd.DataFrame(pipeline[:-1].transform(frame[FEATURES]), columns = feature_names)
    explanation = explainer(X_model)
    explanation.data = display_values(pipeline, frame[FEATURES])
    explanation.feature_names = feature_names
    return explanation


def plain_reading(single, class_name, top = 3):
    values = single.values
    order = np.argsort(values)
    up = [i for i in order[::-1] if values[i] > 0][:top]
    down = [i for i in order if values[i] < 0][:top]
    fmt = lambda i: f"**{feature_names[i]}** = {single.data[i]:,.3g} ({values[i]:+.2f})"
    text = f"Evidence **for {class_name}**: " + (", ".join(fmt(i) for i in up) if up else "none") + ". "
    text += f"Evidence **against**: " + (", ".join(fmt(i) for i in down) if down else "none") + "."
    return text


# ---------------------------------------------------------------- layout
st.title("Steel Plate Fault Classifier")
st.caption("Group 20 · MSc Machine Learning · tuned XGBoost inside the Week 2 feature-engineering pipeline · "
           "predicts one of 7 fault types and explains the prediction with SHAP")

tab_single, tab_batch, tab_about = st.tabs(["Classify one defect", "Batch (CSV upload)", "About the model"])

with tab_single:
    st.subheader("1. Describe the defect")
    labels = ["Enter my own values"] + [f"Example {i + 1}: test-set defect, true fault = {t}" for i, t in enumerate(examples["true_fault"])]
    choice = st.selectbox("Start from an example defect from the held-out test set, or enter your own values", labels, key = "example")
    defaults = examples.iloc[labels.index(choice) - 1] if choice != labels[0] else examples.iloc[2]

    with st.form("defect"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Plate**")
            steel = st.radio("Steel type", ["A300", "A400"], index = 0 if defaults["TypeOfSteel_A300"] == 1 else 1, horizontal = True)
            thickness = st.number_input("Steel_Plate_Thickness (mm)", 40, 300, int(defaults["Steel_Plate_Thickness"]))
            conveyer = st.number_input("Length_of_Conveyer", 1200, 1800, int(defaults["Length_of_Conveyer"]))
            st.markdown("**Luminosity**")
            lum_min = st.number_input("Minimum_of_Luminosity", 0, 255, int(defaults["Minimum_of_Luminosity"]))
            lum_max = st.number_input("Maximum_of_Luminosity", 0, 255, int(defaults["Maximum_of_Luminosity"]))
            lum_sum = st.number_input("Sum_of_Luminosity", 1, 20_000_000, int(defaults["Sum_of_Luminosity"]))
        with c2:
            st.markdown("**Bounding box and size (pixels)**")
            x_min = st.number_input("X_Minimum", 0, 2000, int(defaults["X_Minimum"]))
            x_max = st.number_input("X_Maximum", 1, 2000, int(defaults["X_Maximum"]))
            y_min = st.number_input("Y_Minimum", 0, 13_000_000, int(defaults["Y_Minimum"]))
            y_max = st.number_input("Y_Maximum", 1, 13_000_000, int(defaults["Y_Maximum"]))
            area = st.number_input("Pixels_Areas", 1, 200_000, int(defaults["Pixels_Areas"]))
            x_per = st.number_input("X_Perimeter", 1, 20_000, int(defaults["X_Perimeter"]))
            y_per = st.number_input("Y_Perimeter", 1, 20_000, int(defaults["Y_Perimeter"]))
        with c3:
            st.markdown("**Shape indices (from the inspection system)**")
            idx = {}
            for name in ["Edges_Index", "Empty_Index", "Square_Index", "Outside_X_Index", "Edges_X_Index", "Edges_Y_Index",
                         "Outside_Global_Index", "Orientation_Index", "SigmoidOfAreas"]:
                low = -1.0 if name == "Orientation_Index" else 0.0
                idx[name] = st.number_input(name, low, 1.0, float(defaults[name]), step = 0.001, format = "%.4f")
            with st.expander("Indices not used by the model (duplicates of engineered features)"):
                for name in ["LogOfAreas", "Log_X_Index", "Log_Y_Index", "Luminosity_Index"]:
                    idx[name] = st.number_input(name, -1.0, 6.0, float(defaults[name]), step = 0.001, format = "%.4f")
        submitted = st.form_submit_button("Classify defect", type = "primary")

    if x_max <= x_min or y_max <= y_min:
        st.error("X_Maximum must be larger than X_Minimum and Y_Maximum larger than Y_Minimum.")
    elif submitted or "last" in st.session_state:
        row = {"X_Minimum": x_min, "X_Maximum": x_max, "Y_Minimum": y_min, "Y_Maximum": y_max, "Pixels_Areas": area,
               "X_Perimeter": x_per, "Y_Perimeter": y_per, "Sum_of_Luminosity": lum_sum, "Minimum_of_Luminosity": lum_min,
               "Maximum_of_Luminosity": lum_max, "Length_of_Conveyer": conveyer, "TypeOfSteel_A300": int(steel == "A300"),
               "TypeOfSteel_A400": int(steel == "A400"), "Steel_Plate_Thickness": thickness, **idx}
        frame = pd.DataFrame([row])[FEATURES]
        st.session_state["last"] = True
        proba, pred = predict(frame)
        p, k = proba[0], pred[0]
        name = classes[k]

        st.subheader("2. Prediction")
        m1, m2, m3 = st.columns([1.2, 1, 2])
        m1.metric("Predicted fault", name.replace("_", " "))
        m2.metric("Probability", f"{p[k]:.1%}")
        m3.markdown(f"*{FAULT_INFO[name]}*")
        if p[k] < LOW_CONFIDENCE:
            st.warning(f"Low confidence (below {LOW_CONFIDENCE:.0%}). In our error analysis most mistakes had low confidence: "
                       "please re-check this defect manually.")
        probs = pd.DataFrame({"fault": [c.replace("_", " ") for c in classes], "probability": p}).sort_values("probability", ascending = False)
        st.bar_chart(probs, x = "fault", y = "probability", horizontal = True, height = 260)

        st.subheader("3. Why? SHAP explanation for the predicted class")
        explanation = explain(frame)
        single = explanation[0, :, k]
        fig = plt.figure()
        shap.plots.waterfall(single, max_display = 12, show = False)
        plt.title(f"SHAP waterfall: score of {name} (log-odds)")
        fig = plt.gcf(); fig.set_size_inches(9, 5.5)
        st.pyplot(fig, clear_figure = True)
        st.markdown(plain_reading(single, name.replace("_", " ")))
        st.caption("Each bar shows how much one feature moved the model's score for this class away from the average defect "
                   "(E[f(x)]). Red pushes towards the class, blue pushes away. Values are in original units: pixels, mm, raw indices.")
        with st.expander("Engineered features computed by the pipeline"):
            st.dataframe(pd.DataFrame({"feature": feature_names, "value": explanation.data[0]}).set_index("feature").T,
                         width = "stretch")

with tab_batch:
    st.subheader("Classify many defects at once")
    st.markdown("Upload a CSV with the 27 input columns of the UCI Steel Plates Faults dataset (extra columns are ignored).")
    st.download_button("Download a template with 14 example defects", examples.to_csv(index = False), "example_defects.csv", "text/csv")
    upload = st.file_uploader("CSV file", type = "csv")
    if upload is not None:
        data = pd.read_csv(upload)
        missing = [c for c in FEATURES if c not in data.columns]
        if missing:
            st.error(f"Missing columns: {', '.join(missing)}")
        else:
            proba, pred = predict(data)
            out = data.copy()
            out.insert(0, "predicted_fault", [classes[i] for i in pred])
            out.insert(1, "probability", proba.max(axis = 1).round(3))
            out.insert(2, "check_manually", proba.max(axis = 1) < LOW_CONFIDENCE)
            st.success(f"{len(out)} defects classified, {int(out['check_manually'].sum())} flagged for manual check.")
            st.dataframe(out, width = "stretch")
            st.download_button("Download predictions", out.to_csv(index = False), "predictions.csv", "text/csv")

with tab_about:
    st.subheader("Model")
    st.markdown(f"""
- **Data:** UCI Steel Plates Faults, 1,941 defects, 7 fault types; trained on the stratified 80% training split (1,552 defects).
- **Pipeline:** median imputation → engineered features (width, height, brightness per pixel, aspect ratio, compactness, contrast) →
  log of heavy-tailed columns → standard scaling → SelectKBest (mutual information, k = 25) → XGBoost.
- **XGBoost:** learning rate 0.05, 182 rounds chosen by early stopping, max_depth 6, colsample_bytree 0.8, reg_lambda 0.5,
  balanced sample weights for the 12:1 class imbalance.
- **Held-out test macro-F1 of this model file:** {bundle['test_macro_f1']:.3f}.
- **Known limitation:** Bumps, Pastry and Other_Faults are often confused with each other, and the model partly relies on
  the defect's position on the plate (X_Minimum, Y_Minimum). Predictions below {LOW_CONFIDENCE:.0%} confidence are flagged.
""")
    st.caption("Group 20: Timur Baltabayev, Azamat Ayapbergenov, Madina Amangeldi")
