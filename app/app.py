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

st.set_page_config(page_title="KBH Risk Tahmini", page_icon="🩺", layout="wide")

# ------------------------------------------------------------------ görünüm
INK, MUTED, LINE = "#E6EBF0", "#9AA8B5", "#2E3D4B"
PANEL, PAGE = "#1D2A36", "#15202B"
CKD, HEALTHY, AMBER, LOW = "#E8778A", "#56C4A4", "#E3AE45", "#7FB3E6"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');
html, body, .stApp, .stMarkdown, button, input, select, textarea {{
    font-family: 'IBM Plex Sans', 'Segoe UI', sans-serif;
}}
.block-container {{ padding-top: 4rem; max-width: 1200px; }}
input {{ font-variant-numeric: tabular-nums; }}

[data-testid='stMarkdownContainer'] p.app-title {{ font-size: 2.2rem; font-weight: 700; line-height: 1.15; margin: 0; color: {INK}; letter-spacing: -0.01em; }}
[data-testid='stMarkdownContainer'] p.app-sub {{ color: {MUTED}; margin: .35rem 0 1.2rem; font-size: 1rem; max-width: 70ch; }}

[data-testid='stMarkdownContainer'] p.panel-title {{ font-size: 1.15rem; font-weight: 600; margin: 0 0 .2rem; color: {INK}; }}
[data-testid='stMarkdownContainer'] p.panel-note {{ color: {MUTED}; font-size: .85rem; margin: 0 0 .6rem; }}

.ref {{ font-size: .8rem; color: {MUTED}; margin: -.55rem 0 .7rem; font-variant-numeric: tabular-nums; }}
.flag {{ font-weight: 600; margin-left: .45rem; padding: .05rem .4rem; border-radius: 4px; }}
.flag.high {{ color: {CKD}; background: rgba(232,119,138,.15); }}
.flag.low  {{ color: {LOW}; background: rgba(127,179,230,.15); }}
.flag.ok   {{ color: {HEALTHY}; background: rgba(86,196,164,.14); }}
.flag.pos  {{ color: {CKD}; background: rgba(232,119,138,.15); }}

.verdict {{ border-left: 6px solid; padding: .9rem 1.1rem; border-radius: 6px; background: {PANEL}; border-top: 1px solid {LINE}; border-right: 1px solid {LINE}; border-bottom: 1px solid {LINE}; }}
.verdict.ckd {{ border-color: {CKD}; }}
.verdict.healthy {{ border-color: {HEALTHY}; }}
.verdict h2 {{ margin: 0; font-size: 1.7rem; font-weight: 700; }}
.verdict.ckd h2 {{ color: {CKD}; }}
.verdict.healthy h2 {{ color: {HEALTHY}; }}
[data-testid='stMarkdownContainer'] .verdict p.prob {{ font-size: 2.6rem; font-weight: 700; line-height: 1.1; margin: .2rem 0 0; color: {INK};
                 font-variant-numeric: tabular-nums; }}
[data-testid='stMarkdownContainer'] .verdict p.prob-note {{ color: {MUTED}; margin: 0; font-size: .9rem; }}

.ruler-wrap {{ margin: 1.1rem 0 .3rem; }}
.ruler {{ position: relative; height: 14px; border-radius: 7px;
          background: linear-gradient(90deg, rgba(86,196,164,.28) 0%, rgba(86,196,164,.28) 30%, rgba(227,174,69,.28) 30%, rgba(227,174,69,.28) 70%, rgba(232,119,138,.28) 70%, rgba(232,119,138,.28) 100%);
          border: 1px solid {LINE}; }}
.ruler .tick {{ position: absolute; top: -4px; width: 2px; height: 22px; background: {MUTED}; }}
.ruler .marker {{ position: absolute; top: -7px; width: 18px; height: 26px; margin-left: -9px; border-radius: 4px;
                  background: {INK}; box-shadow: 0 0 0 3px {PANEL}; }}
.ruler-scale {{ display: flex; justify-content: space-between; font-size: .78rem; color: {MUTED}; margin-top: .45rem; }}
.ruler-scale span:nth-child(2) {{ color: {AMBER}; font-weight: 600; }}
</style>
""", unsafe_allow_html=True)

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

# sütun: (birim, adım, yetişkin için yaklaşık referans aralığı: alt, üst)
NUMERIC_FIELDS = {
    "hemo": ("g/dl", 0.1, (12.0, 17.0)),
    "sc": ("mg/dl", 0.1, (0.6, 1.2)),
    "pcv": ("%", 1.0, (36.0, 50.0)),
    "bu": ("mg/dl", 1.0, (15.0, 40.0)),
    "bgr": ("mg/dl", 1.0, (70.0, 140.0)),
    "sod": ("mEq/L", 1.0, (135.0, 145.0)),
    "pot": ("mEq/L", 0.1, (3.5, 5.0)),
    "wbcc": ("hücre/mm³", 100.0, (4000.0, 11000.0)),
    "rbcc": ("milyon/mm³", 0.1, (4.2, 5.9)),
}
# sıralı / iki değerli alanlar: (seçenekler, referans metni, normal kabul edilen değerler)
SELECT_FIELDS = {
    "sg": ([1.005, 1.010, 1.015, 1.020, 1.025], "1,010 – 1,025", {1.010, 1.015, 1.020, 1.025}),
    "al": ([0, 1, 2, 3, 4, 5], "0 (negatif)", {0}),
    "su": ([0, 1, 2, 3, 4, 5], "0 (negatif)", {0}),
    "rbc": (["normal", "abnormal"], "Normal", {"normal"}),
    "pc": (["normal", "abnormal"], "Normal", {"normal"}),
    "pcc": (["notpresent", "present"], "Yok", {"notpresent"}),
    "ba": (["notpresent", "present"], "Yok", {"notpresent"}),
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
                "ba": "notpresent", "bgr": 70.0, "bu": 36.0, "sc": 1.0, "sod": 140.0, "pot": 4.6,
                "hemo": 15.5, "pcv": 46.0, "wbcc": 9800.0, "rbcc": 5.0},
}


def tr_num(v):
    """Sayıyı Türkçe biçimde yazar (ondalık virgül, binlik nokta)."""
    s = f"{v:,.1f}" if v % 1 else f"{v:,.0f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def ref_line_numeric(col, value):
    unit, _, (low, high) = NUMERIC_FIELDS[col]
    text = f"Referans {tr_num(low)} – {tr_num(high)} {unit}"
    if value is None:
        flag = ""
    elif value < low:
        flag = "<span class='flag low'>Düşük</span>"
    elif value > high:
        flag = "<span class='flag high'>Yüksek</span>"
    else:
        flag = "<span class='flag ok'>Normal</span>"
    return f"<div class='ref'>{text}{flag}</div>"


def ref_line_select(col, value):
    _, ref, normal = SELECT_FIELDS[col]
    if value == UNKNOWN:
        flag = ""
    elif value in normal:
        flag = "<span class='flag ok'>Normal</span>"
    else:
        flag = "<span class='flag pos'>Referans dışı</span>"
    return f"<div class='ref'>Referans {ref}{flag}</div>"


def label(col, unit=None):
    unit_txt = f" ({unit})" if unit else ""
    return f"{NAMES[col]}{unit_txt}" + (" *" if col in CORE else "")


def fill_example(kind):
    for k, v in EXAMPLES[kind].items():
        st.session_state[k] = v


def clear_all():
    for k in FEATURES:
        st.session_state[k] = UNKNOWN if k in SELECT_FIELDS else None


# ------------------------------------------------------------------ sayfa
head, actions = st.columns([3, 2], vertical_alignment="bottom")
with head:
    st.markdown("<p class='app-title'>🩺 Kronik böbrek hastalığı risk tahmini</p>"
                "<p class='app-sub'>Kan ve idrar tahlili sonuçlarını girin; model KBH olasılığını hesaplar ve "
                "bu sonuca en çok hangi değerlerin etki ettiğini gösterir.</p>", unsafe_allow_html=True)
with actions:
    b1, b2, b3 = st.columns(3)
    b1.button("KBH örneği", on_click=fill_example, args=("ckd",), width="stretch")
    b2.button("Sağlıklı örneği", on_click=fill_example, args=("healthy",), width="stretch")
    b3.button("Temizle", on_click=clear_all, width="stretch")

# Alanların başlangıç değerleri (boş)
for col in FEATURES:
    st.session_state.setdefault(col, UNKNOWN if col in SELECT_FIELDS else None)

values = {}
left, right = st.columns(2, gap="large")

with left, st.container(border=True):
    st.markdown("<p class='panel-title'>Kan tahlili</p>"
                "<p class='panel-note'>* ile işaretli alanlar zorunludur.</p>", unsafe_allow_html=True)
    for col, (unit, step, _) in NUMERIC_FIELDS.items():
        values[col] = st.number_input(label(col, unit), min_value=0.0, step=step,
                                      format="%.0f" if step >= 1 else "%.1f",
                                      placeholder="Zorunlu" if col in CORE else "Boş bırakılabilir", key=col)
        st.markdown(ref_line_numeric(col, values[col]), unsafe_allow_html=True)

with right, st.container(border=True):
    st.markdown("<p class='panel-title'>İdrar tahlili</p>"
                "<p class='panel-note'>Bilmediğiniz değerler için “Bilinmiyor” seçebilirsiniz.</p>",
                unsafe_allow_html=True)
    for col, (options, _, _) in SELECT_FIELDS.items():
        values[col] = st.selectbox(label(col), [UNKNOWN] + options, key=col,
                                   format_func=lambda o: f"{o:.3f}".replace(".", ",") if isinstance(o, float)
                                   else LABELS_TR.get(o, str(o)))
        st.markdown(ref_line_select(col, values[col]), unsafe_allow_html=True)

    st.caption("Referans aralıkları yetişkinler için yaklaşık değerlerdir. Boş bırakılan alanlar eğitim "
               "verisinin medyanıyla doldurulur.")

predict = st.button("KBH olasılığını hesapla", type="primary", width="stretch")

if predict:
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
        st.error("Hesaplama için 5 temel değerin hepsi gerekli. Eksik olanlar: " + ", ".join(missing_core) + ".")
        st.caption("Bu değerler boşken medyanla doldurulur. Verinin çoğunluğu hasta olduğu için medyan hasta "
                   "tarafına yakındır ve sonuç yanıltıcı biçimde “KBH var” yönüne kayar.")
        st.stop()

    # 2) Fizyolojik aralık dışında (eğitim verisinde hiç görülmemiş) değer var mı?
    out_of_range = []
    for col in NUMERIC_FIELDS:
        v = row[col]
        if not np.isnan(v) and (v < meta["min"][col] or v > meta["max"][col]):
            out_of_range.append(f"{NAMES[col]} = {tr_num(v)} (fizyolojik aralık "
                                f"{tr_num(meta['min'][col])} – {tr_num(meta['max'][col])})")
    if out_of_range:
        st.error("Bazı değerler fizyolojik aralığın dışında, muhtemelen bir yazım hatası var. "
                 "Değeri düzeltip tekrar hesaplayın.\n\n- " + "\n- ".join(out_of_range))
        st.stop()

    prob = float(pipe.predict_proba(X)[0, 1])
    prob_txt = f"%{prob * 100:.1f}".replace(".", ",")
    n_missing = int(X.isna().sum().sum())
    is_ckd = prob >= 0.5

    st.write("")
    c1, c2 = st.columns([2, 3], gap="large")
    with c1:
        verdict = "KBH var" if is_ckd else "KBH yok"
        note = ("Model bu tahlil sonuçlarını kronik böbrek hastalığıyla uyumlu buldu."
                if is_ckd else "Model bu tahlil sonuçlarında kronik böbrek hastalığı bulgusu görmedi.")
        pos = min(max(prob * 100, 1.5), 98.5)
        st.markdown(f"""
<div class="verdict {'ckd' if is_ckd else 'healthy'}">
  <h2>{verdict}</h2>
  <p class="prob">{prob_txt}</p>
  <p class="prob-note">KBH olasılığı. {note}</p>
  <div class="ruler-wrap">
    <div class="ruler"><div class="tick" style="left:50%"></div><div class="marker" style="left:{pos:.1f}%"></div></div>
    <div class="ruler-scale"><span>%0</span><span>Belirsiz bölge %30 – 70</span><span>%100</span></div>
  </div>
</div>""", unsafe_allow_html=True)

        if GRAY_ZONE[0] <= prob < GRAY_ZONE[1]:
            st.warning("Sonuç belirsiz bölgede. Ek tetkik önerilir; bu sonuç tek başına yorumlanmamalı.")
        if n_missing >= MANY_MISSING:
            st.warning(f"{n_missing} alan boş bırakıldı ve eğitim verisinin medyanıyla tamamlandı. "
                       "Sonucu düşük güvenle yorumlayın; mümkünse eksik değerleri de girin.")
        elif n_missing:
            st.caption(f"{n_missing} alan boş bırakıldı ve eğitim verisinin medyanıyla tamamlandı.")

    with c2, st.container(border=True):
        st.markdown("<p class='panel-title'>Bu sonuca en çok etki eden değerler</p>"
                    "<p class='panel-note'>Sağa uzanan çubuklar tahmini “KBH var”, sola uzananlar "
                    "“KBH yok” yönüne itiyor (SHAP).</p>", unsafe_allow_html=True)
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
        chart = alt.Chart(chart_df).mark_bar(cornerRadiusEnd=4, height=18).encode(
            x=alt.X("Etki:Q", title=None, axis=alt.Axis(grid=True, gridColor="#263442", labelColor=MUTED,
                                                         domainColor=LINE, tickColor=LINE)),
            y=alt.Y("Değer:N", sort=list(top.index), title=None,
                    axis=alt.Axis(labelOverlap=False, labelLimit=240, labelFontSize=13, labelColor=INK,
                                  domainColor=LINE, ticks=False)),
            color=alt.Color("Yön:N", scale=alt.Scale(domain=["KBH var yönünde", "KBH yok yönünde"],
                                                     range=[CKD, HEALTHY]),
                            legend=alt.Legend(orient="bottom", title=None, labelColor=MUTED)),
            tooltip=["Değer", alt.Tooltip("Etki:Q", format=".3f")],
        ).properties(height=250, background="transparent").configure_view(strokeWidth=0).configure(font="IBM Plex Sans, Segoe UI, Helvetica, Arial, sans-serif")
        st.altair_chart(chart, width="stretch")

st.divider()
with st.expander("Model hakkında"):
    st.markdown("""
- **Model:** Random Forest (300 ağaç), 16 laboratuvar değeri ile eğitildi.
- **Veri:** UCI Chronic Kidney Disease veri seti, 400 kayıt (250 KBH, 150 sağlıklı).
- **10 katlı çapraz doğrulama:** doğruluk 0,988, duyarlılık 0,992, F1 0,990, ROC-AUC 1,000.
- **Neden 5 zorunlu değer:** Hemoglobin, serum kreatinin, idrar dansitesi, hematokrit ve idrarda albümin
  modelin kararındaki toplam etkinin yaklaşık %79'unu oluşturuyor; yalnızca bu beş değerle F1 0,986.
""")
st.caption("Bu araç tanı koymaz; yalnızca karar desteği amaçlıdır. Nihai karar her zaman hekime aittir. "
           "Girilen değerler hiçbir yere kaydedilmez.")
