"""Kronik Böbrek Hastalığı tahmin arayüzü.

Çalıştırma (proje klasöründe, sanal ortam aktifken):
    streamlit run app/app.py
"""
import sys
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.preprocessing import BINARY_COLS, BINARY_MAP, NUMERIC_COLS  # noqa: E402

MODEL_PATH = ROOT / "models" / "ckd_model.joblib"

st.set_page_config(page_title="KBH Tahmin", page_icon="🩺", layout="wide")

# ------------------------------------------------------------------ model
if not MODEL_PATH.exists():
    st.error("Model dosyası bulunamadı. Önce proje klasöründe `python -m src.train` komutunu çalıştırın.")
    st.stop()


@st.cache_resource
def load_model():
    bundle = joblib.load(MODEL_PATH)
    pipe = bundle["pipeline"]
    explainer = shap.TreeExplainer(pipe.named_steps["model"])
    return pipe, bundle["meta"], explainer


pipe, meta, explainer = load_model()
FEATURES = meta["features"]
NAMES = meta["names_tr"]

# ------------------------------------------------------------------ giriş alanları
# Tahmin için zorunlu temel değerler: SHAP analizinde toplam etkinin yaklaşık %79'unu oluşturuyor
CORE = ["hemo", "sc", "sg", "pcv", "al"]

# sütun: (birim, adım, yetişkin için yaklaşık referans aralığı)
NUMERIC_FIELDS = {
    "hemo": ("g/dl", 0.1, "12 – 17"),
    "sc": ("mg/dl", 0.1, "0,6 – 1,2"),
    "pcv": ("%", 1.0, "36 – 50"),
    "bu": ("mg/dl", 1.0, "15 – 40"),
    "bgr": ("mg/dl", 1.0, "70 – 140"),
    "sod": ("mEq/L", 1.0, "135 – 145"),
    "pot": ("mEq/L", 0.1, "3,5 – 5,0"),
    "wbcc": ("hücre/mm³", 100.0, "4.000 – 11.000"),
    "rbcc": ("milyon/mm³", 0.1, "4,2 – 5,9"),
}
SELECT_FIELDS = {  # sıralı / iki değerli alanlar, seçenekleri ve referans
    "sg": ([1.005, 1.010, 1.015, 1.020, 1.025], "1,010 – 1,025"),
    "al": ([0, 1, 2, 3, 4, 5], "0 (negatif)"),
    "su": ([0, 1, 2, 3, 4, 5], "0 (negatif)"),
    "rbc": (["normal", "abnormal"], "Normal"),
    "pc": (["normal", "abnormal"], "Normal"),
    "pcc": (["notpresent", "present"], "Yok"),
    "ba": (["notpresent", "present"], "Yok"),
}
LABELS_TR = {"normal": "Normal", "abnormal": "Anormal", "notpresent": "Yok", "present": "Var"}
UNKNOWN = "Bilinmiyor"
GRAY_ZONE = (0.3, 0.7)        # bu aralıktaki olasılıklar "belirsiz" kabul edilir
MANY_MISSING = 6              # bu sayıda ve üzerinde boş alan varsa düşük güven uyarısı

EXAMPLES = {
    "ckd": {"sg": 1.010, "al": 3, "su": 0, "rbc": "abnormal", "pc": "abnormal", "pcc": "present",
            "ba": "notpresent", "bgr": 380.0, "bu": 60.0, "sc": 2.7, "sod": 131.0, "pot": 4.2,
            "hemo": 10.8, "pcv": 32.0, "wbcc": 4500.0, "rbcc": 3.8},
    "healthy": {"sg": 1.025, "al": 0, "su": 0, "rbc": "normal", "pc": "normal", "pcc": "notpresent",
                "ba": "notpresent", "bgr": 70.0, "bu": 36.0, "sc": 1.0, "sod": 150.0, "pot": 4.6,
                "hemo": 17.0, "pcv": 52.0, "wbcc": 9800.0, "rbcc": 5.0},
}


def label(col, unit=None, ref=None):
    star = " *" if col in CORE else ""
    unit_txt = f" ({unit})" if unit else ""
    return f"{NAMES[col]}{unit_txt}{star} · ref. {ref}"


def fill_example(kind):
    for k, v in EXAMPLES[kind].items():
        st.session_state[k] = v


def clear_all():
    for k in FEATURES:
        st.session_state[k] = UNKNOWN if k in SELECT_FIELDS else None


# ------------------------------------------------------------------ sayfa
st.title("🩺 Kronik Böbrek Hastalığı Tahmini")
st.caption("Laboratuvar değerlerinden KBH olasılığını tahmin eden karar destek aracı · "
           "Fırat Üniversitesi Bilgisayar Mühendisliği Tasarım Projesi")

b1, b2, b3, _ = st.columns([1, 1, 1, 3])
b1.button("Örnek: KBH hastası", on_click=fill_example, args=("ckd",), width="stretch")
b2.button("Örnek: sağlıklı", on_click=fill_example, args=("healthy",), width="stretch")
b3.button("Temizle", on_click=clear_all, width="stretch")

st.info("**\\*** ile işaretli 5 temel değer (hemoglobin, serum kreatinin, hematokrit, idrar dansitesi, "
        "idrarda albümin) zorunludur. Diğer değerleri bilmiyorsanız boş bırakabilirsiniz; boş alanlar "
        "eğitim verisinin medyanıyla doldurulur. Referans aralıkları yetişkinler için yaklaşık değerlerdir.")

# Alanların başlangıç değerleri (boş)
for col in FEATURES:
    st.session_state.setdefault(col, UNKNOWN if col in SELECT_FIELDS else None)

left, right = st.columns(2)
values = {}

with left:
    st.subheader("Kan tahlili")
    for col, (unit, step, ref) in NUMERIC_FIELDS.items():
        values[col] = st.number_input(label(col, unit, ref), min_value=0.0, step=step,
                                      placeholder="Zorunlu" if col in CORE else "Boş bırakılabilir", key=col)

with right:
    st.subheader("İdrar tahlili")
    for col, (options, ref) in SELECT_FIELDS.items():
        values[col] = st.selectbox(label(col, ref=ref), [UNKNOWN] + options, key=col,
                                   format_func=lambda o: f"{o:.3f}" if isinstance(o, float) else LABELS_TR.get(o, str(o)))

st.divider()

if st.button("Tahmin et", type="primary", width="stretch"):
    row = {}
    for col in FEATURES:
        v = values.get(col)
        if v is None or v == UNKNOWN:
            row[col] = np.nan
        elif col in BINARY_COLS:
            row[col] = float(v == BINARY_MAP[col])
        else:
            row[col] = float(v)
    X = pd.DataFrame([row], columns=FEATURES)

    # 1) Zorunlu temel değerler girilmiş mi?
    missing_core = [NAMES[c] for c in CORE if np.isnan(row[c])]
    if missing_core:
        st.error("Tahmin için 5 temel değerin hepsi gereklidir. Eksik olanlar: " + ", ".join(missing_core) + ".")
        st.caption("Neden? Bu değerler boşken medyanla doldurulur. Verinin çoğunluğu hasta olduğu için medyan "
                   "hasta tarafına yakındır ve sonuç yanıltıcı biçimde 'KBH var' yönüne kayar.")
        st.stop()

    # 2) Fizyolojik aralık dışında (eğitim verisinde hiç görülmemiş) değer var mı?
    out_of_range = []
    for col in NUMERIC_FIELDS:
        v = row[col]
        if not np.isnan(v) and (v < meta["min"][col] or v > meta["max"][col]):
            out_of_range.append(f"{NAMES[col]} = {v:g} (fizyolojik aralık {meta['min'][col]:g} – {meta['max'][col]:g})")
    if out_of_range:
        st.error("Aşağıdaki değer(ler) fizyolojik aralığın dışında, muhtemelen yazım hatası var. "
                 "Değeri kontrol edip tekrar deneyin; tahmin yapılmadı.\n\n- " + "\n- ".join(out_of_range))
        st.stop()

    prob = float(pipe.predict_proba(X)[0, 1])
    prob_txt = f"%{prob * 100:.1f}".replace(".", ",")
    n_missing = int(X.isna().sum().sum())

    c1, c2 = st.columns([1, 2])
    with c1:
        if prob >= 0.5:
            st.error(f"### KBH var\nTahmin edilen olasılık: **{prob_txt}**")
        else:
            st.success(f"### KBH yok\nKBH olasılığı: **{prob_txt}**")
        st.progress(prob)

        if GRAY_ZONE[0] <= prob < GRAY_ZONE[1]:
            st.warning("Sonuç belirsiz bölgede (%30 – %70). Ek tetkik önerilir; sonuç tek başına yorumlanmamalıdır.")
        if n_missing >= MANY_MISSING:
            st.warning(f"{n_missing} alan boş bırakıldı ve eğitim verisinin medyanıyla tamamlandı. "
                       "Sonucu düşük güvenle yorumlayın; mümkünse eksik değerleri de girin.")
        elif n_missing:
            st.caption(f"{n_missing} alan boş bırakıldı ve eğitim verisinin medyanıyla tamamlandı.")

    with c2:
        st.markdown("**Bu tahminde en etkili değerler**")
        Xt = pipe.named_steps["prep"].transform(X)
        sv = explainer.shap_values(Xt)
        sv = sv[0, :, 1] if np.ndim(sv) == 3 else sv[1][0]
        order = [c for c in FEATURES if c in NUMERIC_COLS] + [c for c in FEATURES if c in BINARY_COLS]
        contrib = pd.Series(sv, index=[NAMES[c] for c in order])
        top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(6)
        chart_df = pd.DataFrame({
            "Değer": top.index,
            "Etki": top.values,
            "Yön": np.where(top.values > 0, "KBH var yönünde", "KBH yok yönünde"),
        })
        chart = alt.Chart(chart_df).mark_bar().encode(
            x=alt.X("Etki:Q", title="Etki (SHAP)"),
            y=alt.Y("Değer:N", sort=list(top.index), title=None,
                    axis=alt.Axis(labelOverlap=False, labelLimit=220, labelFontSize=12)),
            color=alt.Color("Yön:N", scale=alt.Scale(domain=["KBH var yönünde", "KBH yok yönünde"],
                                                     range=["#c0504d", "#4f9a5f"]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Değer", alt.Tooltip("Etki:Q", format=".3f")],
        ).properties(height=260)
        st.altair_chart(chart, width="stretch")
        st.caption("Pozitif değerler tahmini **KBH var** yönüne, negatif değerler **KBH yok** yönüne itiyor (SHAP).")

    st.caption("⚠️ Bu araç tanı koymaz; yalnızca karar desteği amaçlıdır. Nihai karar her zaman hekime aittir. "
               "Girilen değerler hiçbir yere kaydedilmez.")
