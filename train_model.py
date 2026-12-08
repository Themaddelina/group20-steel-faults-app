"""Train and save the final Group 20 model (tuned XGBoost inside the Week 2 pipeline).

Run once:  python train_model.py   (needs steel_plates_faults.csv in this folder)
Creates:   model.joblib and examples.csv used by app.py
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from steel_features import FEATURES, model_pipeline

df = pd.read_csv("steel_plates_faults.csv")
fault_cols = ["Pastry", "Z_Scratch", "K_Scatch", "Stains", "Dirtiness", "Bumps", "Other_Faults"]
df["Fault"] = df[fault_cols].idxmax(axis = 1).replace({"K_Scatch": "K_Scratch"})
X, y = df[FEATURES], df["Fault"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, stratify = y, random_state = 42)

encoder = LabelEncoder().fit(y)
y_train_enc, y_test_enc = encoder.transform(y_train), encoder.transform(y_test)

# final configuration from the Week 3 notebook (RandomizedSearchCV + early stopping)
params = dict(objective = "multi:softprob", tree_method = "hist", eval_metric = "mlogloss", random_state = 42,
              learning_rate = 0.05, n_estimators = 182, max_depth = 6, min_child_weight = 1,
              subsample = 1.0, colsample_bytree = 0.8, reg_lambda = 0.5, n_jobs = -1)
pipeline = model_pipeline(XGBClassifier(**params), k = 25)
pipeline.fit(X_train, y_train_enc, model__sample_weight = compute_sample_weight("balanced", y_train_enc))

test_f1 = f1_score(y_test_enc, pipeline.predict(X_test), average = "macro")
print(f"test macro-F1: {test_f1:.4f}")

joblib.dump({"pipeline": pipeline, "classes": list(encoder.classes_), "features": FEATURES,
             "test_macro_f1": round(test_f1, 3)}, "model.joblib", compress = 3)

# example defects for the demo: test-set rows, two per class (one easy, one hard where possible)
proba = pipeline.predict_proba(X_test)
pred = proba.argmax(axis = 1)
examples = []
for c, name in enumerate(encoder.classes_):
    idx = np.where(y_test_enc == c)[0]
    right = idx[pred[idx] == c]
    wrong = idx[pred[idx] != c]
    if len(right):
        examples.append(right[np.argmax(proba[right, c])])
    if len(wrong):
        examples.append(wrong[np.argmax(proba[wrong, pred[wrong]])])
ex = X_test.iloc[examples].copy()
ex.insert(0, "true_fault", y_test.iloc[examples].values)
ex.to_csv("examples.csv", index = False)
print("saved model.joblib and examples.csv with", len(ex), "examples")
