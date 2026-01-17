from fastapi import FastAPI, HTTPException
import joblib
import numpy as np
import pandas as pd

from schemas import StudentInput, PredictionInput, PredictionOutput

from schemas import UnsupervisedInput, UnsupervisedOutput
app = FastAPI(
    title="Final Exam – Data Science API",
    description="API de prédiction basée sur des modèles supervisés et non supervisés",
    version="1.0"
)


models = {}

@app.on_event("startup")
def load_models():
    models["lin_reg"] = joblib.load("sup_lin_reg_model.pkl", mmap_mode=None)
    models["rand"] = joblib.load("sup_rand_for_model_1.pkl", mmap_mode=None)
    models["kmeans"] = joblib.load("non_sup_kmeans_model.pkl", mmap_mode=None)
    models["kproto"] = joblib.load("non_sup_kproto_model.pkl", mmap_mode=None )


@app.get("/")
def root():
    return {"message": "API Data Science opérationnelle 🚀"}


@app.post("/predict/supervised")
def predict_supervised(data: StudentInput, model_type: str = "linear"):
    df = pd.DataFrame([data.dict()])

    if model_type == "linear":
        prediction = models["lin_reg"].predict(df)[0]
        model_used = "Régression Linéaire"

    elif model_type == "random_forest":
        prediction = models["rand"].predict(df)[0]
        model_used = "Random Forest"

    else:
        raise HTTPException(status_code=400, detail="Modèle inconnu")

    return {
        "model_used": model_used,
        "prediction": float(prediction)
    }

FEATURES_ORDER = [
    "student_id", "age", "gender", "course", "study_hours", "class_attendance",
    "internet_access", "sleep_hours", "sleep_quality", "study_method",
    "facility_rating", "exam_difficulty"
]

CATEGORICAL_COLS = [
    "gender", "course", "internet_access", "sleep_quality",
    "study_method", "facility_rating", "exam_difficulty"
]

NUMERIC_COLS = [c for c in FEATURES_ORDER if c not in CATEGORICAL_COLS]

@app.post("/predict/unsupervised", response_model=UnsupervisedOutput)
def predict_unsupervised(data: UnsupervisedInput, model_type: str = "kmeans"):
    df = pd.DataFrame([data.dict()])[FEATURES_ORDER]

    if model_type == "kmeans":
        df_full = df[FEATURES_ORDER] 
        cluster = int(models["kmeans"].predict(df_full)[0])
        return {"model_used": "KMeans", "cluster": cluster}


    elif model_type == "kprototypes":
        X_mix = df.to_numpy(dtype=object)
        cat_idx = [FEATURES_ORDER.index(c) for c in CATEGORICAL_COLS]
        cluster = int(models["kproto"].predict(X_mix, categorical=cat_idx)[0])
        return {"model_used": "KPrototypes", "cluster": cluster}

    else:
        raise HTTPException(
            status_code=400,
            detail="Modèle non supervisé inconnu. Utilise 'kmeans' ou 'kprototypes'."
        )