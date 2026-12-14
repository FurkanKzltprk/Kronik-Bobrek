"""Nihai modeli tüm veriyle eğitip models/ klasörüne kaydeder.

Kullanım (proje klasöründe):  python -m src.train
"""
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier

from src.data_loader import load_ckd
from src.models import SEED
from src.preprocessing import FEATURE_NAMES_TR, LAB_COLS, make_pipeline, prepare_xy

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "chronic_kidney_disease_full.arff"
MODEL_PATH = ROOT / "models" / "ckd_model.joblib"

# Nihai model: sadece laboratuvar özellikleri + medyanla doldurma + Random Forest
FEATURES = LAB_COLS


def train_final_model():
    df = load_ckd(DATA_PATH)
    X, y = prepare_xy(df, FEATURES)
    pipe = make_pipeline(RandomForestClassifier(n_estimators=300, random_state=SEED),
                         FEATURES, imputer="median")
    pipe.fit(X, y)

    # Arayüzün kullanacağı ek bilgiler: değer aralıkları ve sağlıklıların medyanı
    healthy = X[y == 0]
    meta = {
        "features": FEATURES,
        "names_tr": {f: FEATURE_NAMES_TR[f] for f in FEATURES},
        "min": X.min().to_dict(),
        "max": X.max().to_dict(),
        "healthy_median": healthy.median().to_dict(),
    }
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"pipeline": pipe, "meta": meta}, MODEL_PATH)
    return pipe, meta


if __name__ == "__main__":
    train_final_model()
    print(f"Model kaydedildi: {MODEL_PATH}")
