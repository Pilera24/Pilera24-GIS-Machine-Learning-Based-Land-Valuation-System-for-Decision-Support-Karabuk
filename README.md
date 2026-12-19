# GIS & Machine Learning-Based Land Valuation System for Decision Support (Karabük)

**Live Demo:** [Streamlit Community Cloud App](https://6l7x9c4d8gub9ntqtquaf8.streamlit.app/)  
**Course:** BSM419 — Geographical Information Systems  
**Study Area:** Karabük, Türkiye  
**Repository:** [Pilera24 / GIS & ML Land Valuation System](https://github.com/Pilera24/Pilera24-GIS-Machine-Learning-Based-Land-Valuation-System-for-Decision-Support-Karabuk)

---

## Overview

This project delivers an end-to-end **spatial decision-support prototype** for estimating land unit prices (`TL/m²`) in Karabük by combining:
- **OpenStreetMap (OSM)** proximity features,
- **Google Earth Engine (GEE)** remote-sensing and topographic indices,
- **Exploratory Spatial Data Analysis (ESDA)** using Global and Local Moran's I,
- **Spatial Block Cross-Validation** machine learning models, and
- **SHAP** model interpretability embedded in an interactive **Streamlit** web application.

> **Privacy Note:** To protect third-party listing metadata, sensitive identifiers (`Listing_ID` and `Listing_URL`) have been removed from the public dataset (`regression_dataset_34.csv`). The full record is retained strictly in a private offline backup for academic verification.

---

## Dataset & Feature Engineering

- **Active Prototype Dataset:** `regression_dataset_34.csv` (33 valid parcels, 31 public features after sanitization)
- **Geospatial & Remote Sensing Inputs (GEE):**
  - Vegetation & built-up indices: `NDVI`, `NDBI`, `MNDWI`
  - Topography: Elevation and slope
  - Nighttime lights & land cover: VIIRS radiance and ESA WorldCover
- **Accessibility Features (OSM):** Standardized distance-based spatial variables

---

## Spatial Autocorrelation Analysis

Spatial clustering of land unit prices (`TL/m²`) was evaluated prior to regression modeling:

- **Global Moran's I:** `0.2609` (`p = 0.0050`)
- **Interpretation:** Statistically significant positive spatial autocorrelation, confirming that nearby parcels share similar price patterns and justifying **Spatial Block Cross-Validation** over random train/test splits to reduce spatial leakage.

---

## Model Comparison (Spatial Block CV)

Three tree-based ensemble models were evaluated using **Spatial Block Cross-Validation**:

| Model | Spatial CV RMSE (`TL/m²`) | Spatial CV R² | Status |
| :--- | :---: | :---: | :--- |
| **RandomForest** | **7815.86** | **0.0834** | **Selected (`best_model.joblib`)** |
| **XGBoost** | — | — | Evaluated (outperformed by RandomForest) |
| **LightGBM** | — | — | Evaluated (outperformed by RandomForest) |

*(Replace the `—` cells if you want to include the exact XGBoost and LightGBM RMSE/R² values from your Colab notebook.)*

- **Explainability:** Feature contributions for the selected **RandomForest** pipeline are visualized via `shap_summary_best_model.png` inside the application.

---

## Web Application Features

The English-language **Streamlit** interface (`app.py`) provides:
1. **Interactive Map & Spatial View:** Folium map displaying the analyzed Karabük parcels.
2. **Valuation & ±15% Tolerance Check:** Model-driven `TL/m²` estimation and price-range comparison.
3. **Scenario Testing & Export:** Interactive parameter adjustments with CSV export of valuation outputs.
4. **Model Interpretability (SHAP):** Integrated SHAP summary plot explaining feature impact.

---

## Repository Structure

```text
├── app.py                        # Streamlit web application
├── best_model.joblib             # Serialized RandomForest pipeline (scikit-learn 1.6.1)
├── regression_dataset_34.csv     # Sanitized public dataset (33 rows, 31 columns)
├── shap_summary_best_model.png   # SHAP feature-importance summary plot
├── requirements.txt              # Pinned Python dependencies
├── .gitignore                    # Excludes .venv/, private_backup/, and caches
└── README.md