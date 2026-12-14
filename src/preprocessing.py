"""Veri ön işleme: kategorik değerleri sayıya çevirme, eksik değer doldurma ve ölçekleme.

Önemli: Eksik değer doldurma ve ölçekleme bir scikit-learn Pipeline'ının içinde yapılır.
Böylece çapraz doğrulamada her katta medyan/ölçek değerleri sadece eğitim verisinden
öğrenilir; test verisinin bilgisi eğitime sızmaz (veri sızıntısı / data leakage önlenir).
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Sayısal sütunlar (sg, al, su sıralı değerler olduğu için sayısal kabul edilir)
NUMERIC_COLS = ["age", "bp", "sg", "al", "su", "bgr", "bu", "sc",
                "sod", "pot", "hemo", "pcv", "wbcc", "rbcc"]

# İki değerli (evet/hayır gibi) kategorik sütunlar ve 1'e karşılık gelen değer
BINARY_MAP = {
    "rbc": "abnormal",   # idrarda kırmızı kan hücresi
    "pc": "abnormal",    # idrarda iltihap hücresi
    "pcc": "present",    # iltihap hücresi kümeleri
    "ba": "present",     # bakteri
    "htn": "yes",        # hipertansiyon
    "dm": "yes",         # diyabet
    "cad": "yes",        # koroner arter hastalığı
    "appet": "poor",     # iştahsızlık
    "pe": "yes",         # ödem
    "ane": "yes",        # anemi
}
BINARY_COLS = list(BINARY_MAP)

# Sadece laboratuvar (kan + idrar tahlili) sonucu olan özellikler
LAB_COLS = ["sg", "al", "su", "rbc", "pc", "pcc", "ba",
            "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wbcc", "rbcc"]

ALL_COLS = NUMERIC_COLS + BINARY_COLS

# Arayüzde ve grafiklerde kullanılacak Türkçe adlar
FEATURE_NAMES_TR = {
    "age": "Yaş", "bp": "Kan basıncı", "sg": "İdrar dansitesi", "al": "İdrarda albümin",
    "su": "İdrarda şeker", "bgr": "Kan şekeri", "bu": "Kan üresi", "sc": "Serum kreatinin",
    "sod": "Sodyum", "pot": "Potasyum", "hemo": "Hemoglobin", "pcv": "Hematokrit",
    "wbcc": "Beyaz kan hücresi sayısı", "rbcc": "Kırmızı kan hücresi sayısı",
    "rbc": "İdrarda kırmızı kan hücresi", "pc": "İdrarda iltihap hücresi",
    "pcc": "İltihap hücresi kümeleri", "ba": "İdrarda bakteri", "htn": "Hipertansiyon",
    "dm": "Diyabet", "cad": "Koroner arter hastalığı", "appet": "İştahsızlık",
    "pe": "Ödem", "ane": "Anemi",
}


def prepare_xy(df, features=None):
    """Ham tablodan model girdisi X ve hedef y'yi hazırlar.

    - Kategorik değerler 0/1'e çevrilir (eksikler NaN olarak kalır, pipeline doldurur).
    - Hedef: ckd -> 1 (hasta), notckd -> 0 (sağlıklı)
    """
    features = features or ALL_COLS
    X = df.copy()
    for col, positive in BINARY_MAP.items():
        X[col] = X[col].map(lambda v: pd.NA if pd.isna(v) else int(v == positive))
        X[col] = pd.to_numeric(X[col], errors="coerce")
    y = (df["class"] == "ckd").astype(int)
    return X[features].astype(float), y


def build_preprocessor(features=None, imputer="median"):
    """Eksik değer doldurma + ölçekleme adımlarını içeren dönüştürücüyü kurar.

    imputer="median": sayısal eksikler medyanla doldurulur
    imputer="knn":    sayısal eksikler en benzer 5 hastanın değerleriyle doldurulur
    İki değerli sütunlardaki eksikler her zaman en sık görülen değerle doldurulur.
    """
    features = features or ALL_COLS
    num = [c for c in features if c in NUMERIC_COLS]
    binary = [c for c in features if c in BINARY_COLS]

    if imputer == "knn":
        num_steps = [("scale", StandardScaler()), ("impute", KNNImputer(n_neighbors=5))]
    else:
        num_steps = [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]

    return ColumnTransformer([
        ("num", Pipeline(num_steps), num),
        ("bin", SimpleImputer(strategy="most_frequent"), binary),
    ])


def make_pipeline(model, features=None, imputer="median"):
    """Ön işleme + model'i tek bir Pipeline'da birleştirir."""
    return Pipeline([
        ("prep", build_preprocessor(features, imputer)),
        ("model", model),
    ])
