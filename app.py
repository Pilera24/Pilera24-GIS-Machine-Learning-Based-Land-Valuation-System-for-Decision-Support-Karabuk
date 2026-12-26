import os
import joblib
from xgboost import XGBRegressor
import numpy as np
import pandas as pd
import folium
import streamlit as st
from streamlit_folium import st_folium

st.set_page_config(page_title="BSM419 - Karabük Land Valuation", layout="wide")

TITLE = "GIS & Machine Learning-Based Land Valuation System for Decision Support (Karabük)"
STUDENTS = "Pilera YONDEİ"
ADVISOR = "Advisor: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab"

st.title(TITLE)
st.caption(f"{STUDENTS} | {ADVISOR}")
st.info(
    "Disclaimer: Predictions in this system are for indicative decision-support purposes only "
    "and do not replace an official appraisal by a licensed valuation expert."
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "regression_dataset_347_enriched.csv")
MODEL_PATH = os.path.join(BASE_DIR, "best_model.joblib")
SHAP_PATH = os.path.join(BASE_DIR, "shap_summary_best_model.png")


@st.cache_data
def load_data(path):
    return pd.read_csv(path, dtype={"Listing_ID": str})


class _SplitPipeline:
    def __init__(self, preprocessor, model):
        self.preprocessor = preprocessor
        self.model = model

    def predict(self, X):
        X_proc = self.preprocessor.transform(X)
        return self.model.predict(X_proc)


@st.cache_resource
def load_model(path):
    prep_path = os.path.join(BASE_DIR, "preprocessor.joblib")
    ubj_path = os.path.join(BASE_DIR, "xgb_model.ubj")
    meta_path = os.path.join(BASE_DIR, "model_meta.joblib")
    if os.path.exists(prep_path) and os.path.exists(ubj_path) and os.path.exists(meta_path):
        prep = joblib.load(prep_path)
        meta = joblib.load(meta_path)
        model = XGBRegressor()
        model.load_model(ubj_path)
        return {
            "pipeline": _SplitPipeline(prep, model),
            "num_cols": meta["num_cols"],
            "cat_cols": meta["cat_cols"],
        }
    return joblib.load(path)


has_split = all(os.path.exists(os.path.join(BASE_DIR, n)) for n in ("preprocessor.joblib", "xgb_model.ubj", "model_meta.joblib"))
if not (os.path.exists(DATA_PATH) and (has_split or os.path.exists(MODEL_PATH))):
    st.error(
        "Required files not found. Make sure regression_dataset_34.csv and "
        "best_model.joblib are in the same folder as app.py."
    )
    st.stop()

df = load_data(DATA_PATH)
bundle = load_model(MODEL_PATH)
pipe = bundle["pipeline"]
num_cols = bundle["num_cols"]
cat_cols = bundle["cat_cols"]

# Predictions and Price Index (median = 100)
X_all = df[num_cols + cat_cols].copy()
preds_all = pipe.predict(X_all)
df["pred_tl_m2"] = preds_all
median_price = float(np.median(preds_all)) if len(preds_all) else 1.0
df["price_index"] = (df["pred_tl_m2"] / median_price) * 100.0

tab1, tab2, tab3, tab4 = st.tabs([
    "Map & Price Index",
    "Price Check (±15%)",
    "Scenario & Export",
    "Data Update / Model",
])

with tab1:
    col_f1, col_f2 = st.columns(2)
    land_col = next((c for c in ("Land_Use_Clean", "Land_Use_Status", "land_use_status", "Zoning_Status") if c in df.columns), None)
    land_types = ["All"] + (sorted(df[land_col].dropna().astype(str).unique().tolist()) if land_col else [])
    sel_land = col_f1.selectbox("Land Use / Zoning Status", land_types)
    max_budget = col_f2.number_input("Max Budget (TL, optional)", min_value=0, value=0, step=500000)

    view_df = df.copy()
    if sel_land != "All":
        view_df = view_df[view_df["Land_Use_Clean"] == sel_land]
    if max_budget > 0 and "Price_TL" in view_df.columns:
        view_df = view_df[view_df["Price_TL"].fillna(0) <= max_budget]

    m = folium.Map(location=[41.2061, 32.6204], zoom_start=10, tiles=None)
    folium.TileLayer("OpenStreetMap", name="Basemap (optional)", overlay=False).add_to(m)

    for _, r in view_df.dropna(subset=["Latitude", "Longitude"]).iterrows():
        popup_txt = (
            f"<b>{r.get('Mahalle', '')}</b><br>"
            f"Zoning: {r.get('Land_Use_Status', '')}<br>"
            f"Predicted: {r['pred_tl_m2']:,.0f} TL/m²<br>"
            f"Index: {r['price_index']:.1f}"
        )
        folium.CircleMarker(
            location=[r["Latitude"], r["Longitude"]],
            radius=6,
            color="#2C3E50",
            fill=True,
            fill_opacity=0.8,
            popup=folium.Popup(popup_txt, max_width=250),
        ).add_to(m)

    st_folium(m, width=1100, height=480)
    show_cols = [
        c
        for c in ["Mahalle", "Land_Use_Status", "Area_m2", "Price_per_m2", "pred_tl_m2", "price_index"]
        if c in view_df.columns
    ]
    st.dataframe(view_df[show_cols], use_container_width=True)

with tab2:
    st.subheader("Fair Price Check (±15% Threshold)")
    idx_row = st.selectbox("Select a reference parcel", df.index)
    base = df.loc[idx_row].copy()

    c1, c2, c3 = st.columns(3)
    area_in = c1.number_input("Area (m²)", min_value=1.0, value=float(base.get("Area_m2") or 500.0))
    emsal_in = c2.number_input("FAR / Emsal", min_value=0.0, value=float(base.get("Emsal") or 0.0), step=0.1)
    asked_price = c3.number_input("Asking Price (TL)", min_value=1.0, value=float(base.get("Price_TL") or 2000000.0))

    row_df = pd.DataFrame([base[num_cols + cat_cols]])
    row_df["Area_m2"] = area_in
    if "Emsal" in row_df.columns:
        row_df["Emsal"] = emsal_in

    est_m2 = float(pipe.predict(row_df)[0])
    est_total = est_m2 * area_in
    ratio = (asked_price - est_total) / est_total if est_total > 0 else 0.0

    if ratio < -0.15:
        verdict = "Underpriced (>15% below estimated value)"
    elif ratio > 0.15:
        verdict = "Overpriced (>15% above estimated value)"
    else:
        verdict = "Fair Price (within ±15% range)"

    st.metric("Estimated Total Value", f"{est_total:,.0f} TL", f"{est_m2:,.0f} TL/m²")
    st.write(f"**Verdict:** {verdict} (difference: {ratio*100:+.1f}%)")

with tab3:
    st.subheader("Scenario Simulation & Export")
    if "Emsal" in df.columns:
        delta_emsal = st.slider("Change in FAR / Emsal (scenario)", -1.0, 2.0, 0.0, 0.1)
        sim_X = X_all.copy()
        sim_X["Emsal"] = (sim_X["Emsal"].fillna(0) + delta_emsal).clip(lower=0)
        sim_preds = pipe.predict(sim_X)
        st.write(
            f"Mean predicted price before: **{preds_all.mean():,.0f} TL/m²** → "
            f"after scenario: **{sim_preds.mean():,.0f} TL/m²**"
        )

    csv_dl = (
        df.drop(columns=[c for c in ["Listing_ID", "Listing_URL"] if c in df.columns])
        .to_csv(index=False)
        .encode("utf-8-sig")
    )
    st.download_button(
        "Download Valuation Results (CSV)",
        csv_dl,
        "karabuk_valuation_results.csv",
        "text/csv",
    )

with tab4:
    st.subheader("SHAP Interpretability & Data Update")
    if os.path.exists(SHAP_PATH):
        st.image(SHAP_PATH, caption="SHAP Summary - Best Model (RandomForest)", use_container_width=True)

    uploaded = st.file_uploader("Upload a new CSV (column & coordinate validation)", type=["csv"])
    if uploaded is not None:
        new_df = pd.read_csv(uploaded)
        missing_cols = [c for c in (num_cols + cat_cols + ["Price_per_m2"]) if c not in new_df.columns]
        if missing_cols:
            st.error(f"Missing columns: {missing_cols}")
        else:
            valid_coords = (
                new_df["Latitude"].between(40.5, 42.2) & new_df["Longitude"].between(31.8, 33.5)
                if {"Latitude", "Longitude"}.issubset(new_df.columns)
                else True
            )
            if isinstance(valid_coords, pd.Series) and not valid_coords.all():
                st.warning("Some coordinates fall outside the Karabük bounding box.")
            st.success(f"Valid file ({len(new_df)} rows). Ready for offline retraining.")