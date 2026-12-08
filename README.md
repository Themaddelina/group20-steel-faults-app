# Steel Plates Faults — Group 20 (MSc Machine Learning, final project)

**Research question:** do the 13 pre-computed shape indices of the UCI Steel Plates Faults dataset add
information beyond the 14 raw defect measurements, and is the effect larger for logistic regression
than for XGBoost?

**Team (Group 20)**

| Name | Student ID | Role |
|---|---|---|
| Timur Baltabayev | 26MD0359 | Report Lead |
| Azamat Ayapbergenov | 26MD0356 | Feature Engineer |
| Madina Amangeldi | 26MD0354 | Modelling Lead + Deployment Lead |

**Deployed app:** https://group20-steel-faults.streamlit.app

## What is in this folder

| File | What it is |
|---|---|
| `Group20_Week2_FeatureEngineering.ipynb` | Week 2: EDA, feature engineering, feature selection, pipeline (as submitted) |
| `Group20_Week3_Modelling.ipynb` | Week 3: baseline, RF, SVM, XGBoost tuning, research question, SHAP (as submitted) |
| `Group20_Week4_Ablation_ErrorAnalysis.ipynb` | Week 4: ablation study and error analysis (report Sections 6 and 8) |
| `app.py` | Streamlit app: form input, prediction, SHAP explanation, CSV batch upload |
| `steel_features.py` | The Week 2 feature-engineering functions as a module (needed to load the model) |
| `train_model.py` | Retrains the final pipeline and writes `model.joblib` and `examples.csv` |
| `model.joblib` | Saved final pipeline: preprocessing → SelectKBest (k = 25) → tuned XGBoost |
| `examples.csv` | 14 held-out test defects used as demo inputs in the app |
| `steel_plates_faults.csv` | UCI Steel Plates Faults data, 1,941 rows (CC BY 4.0) |
| `requirements.txt` | Library versions used for training (needed by Streamlit Cloud) |

## Run locally (Anaconda)

Open **Anaconda Prompt** and run, one line at a time:

```
conda create -n group20 python=3.13 -y
conda activate group20
cd C:\path\to\group20-steel-faults-app
pip install -r requirements.txt jupyter
```

Notebooks: `jupyter notebook`, open a notebook, then Kernel → Restart & Run All.

App: `streamlit run app.py` (opens http://localhost:8501). Optional: `python train_model.py`
retrains `model.joblib` on your own computer before starting the app.

## Deploy on Streamlit Community Cloud

1. Create a **public** GitHub repository and upload every file of this folder to its root.
2. Go to https://share.streamlit.io, sign in with GitHub, click **Create app** → **Yup, I have an app**.
3. Repository = your repo, Branch = `main`, Main file path = `app.py`,
   App URL = `group20-steel-faults`.
4. **Advanced settings** → Python version **3.13** → Save → **Deploy**. The first build takes a few minutes.
5. Open the URL on another device and network, choose Example 3, press **Classify defect** and check
   that the prediction and the SHAP plot appear.

Apps on the free tier go to sleep after 12 hours without visitors: open the URL shortly before the
presentation and click "Yes, get this app back up!" if asked.
