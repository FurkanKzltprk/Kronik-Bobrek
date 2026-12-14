"""Karşılaştırılacak sınıflandırma modelleri ve değerlendirme yardımcıları."""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.preprocessing import make_pipeline

SEED = 42  # aynı sonuçların tekrar elde edilebilmesi için sabit rastgelelik tohumu

SCORING = {
    "Doğruluk": "accuracy",
    "Kesinlik": "precision",
    "Duyarlılık": "recall",
    "F1": "f1",
    "ROC-AUC": "roc_auc",
}


def get_models():
    """Karşılaştırılacak 6 modeli döndürür."""
    return {
        "Lojistik Regresyon": LogisticRegression(max_iter=1000, random_state=SEED),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "SVM": SVC(kernel="rbf", probability=True, random_state=SEED),
        "Karar Ağacı": DecisionTreeClassifier(random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=SEED),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.1,
                                 eval_metric="logloss", random_state=SEED),
    }


def get_cv():
    """10 katlı tabakalı çapraz doğrulama (her katta hasta/sağlıklı oranı korunur)."""
    return StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)


def evaluate_models(X, y, features=None, imputer="median"):
    """Her modeli 10 katlı çapraz doğrulama ile değerlendirir; ortalama ve std tablosu döndürür."""
    rows = []
    for name, model in get_models().items():
        pipe = make_pipeline(model, features, imputer)
        res = cross_validate(pipe, X, y, cv=get_cv(), scoring=SCORING)
        row = {"Model": name}
        for metric in SCORING:
            scores = res[f"test_{metric}"]
            row[metric] = scores.mean()
            row[f"{metric}_std"] = scores.std()
        rows.append(row)
    return pd.DataFrame(rows).set_index("Model")
