"""Kronik Böbrek Hastalığı veri setini ARFF dosyasından okuyan yardımcı fonksiyonlar."""
from pathlib import Path

import pandas as pd

# Sayısal olarak kullanılacak sütunlar (sg, al, su sıralı kategoriler olduğu için sayıya çevrilir)
NUMERIC_COLS = ["age", "bp", "sg", "al", "su", "bgr", "bu", "sc",
                "sod", "pot", "hemo", "pcv", "wbcc", "rbcc"]

# Fizyolojik olarak mümkün olmayan değerler (veri girişindeki yazım hataları).
# Bu aralığın dışındaki değerler eksik (NaN) kabul edilir ve doldurma adımına bırakılır.
# Not: Hastalığa bağlı gerçek uç değerlere (ör. yüksek kreatinin) dokunulmaz.
IMPOSSIBLE_LIMITS = {
    "pot": (1.5, 10.0),    # veride 39 ve 47 mEq/L (potasyum için imkansız)
    "sod": (90.0, 200.0),  # veride 4,5 mEq/L (sodyum için imkansız)
}


def load_ckd(path, clean=True):
    """ARFF dosyasını okuyup temiz bir DataFrame döndürür.

    Dosyadaki bilinen format hataları burada düzeltilir:
    - bazı satırlardaki fazladan virgüller (boş alanlar atlanır)
    - değerlerin başında/sonunda kalan boşluk ve tab karakterleri
    - '?' ile gösterilen eksik değerler -> NaN

    clean=True ise fizyolojik olarak imkansız değerler de NaN yapılır (bkz. IMPOSSIBLE_LIMITS).
    Keşifsel analizde ham veriyi görmek için clean=False kullanılır.
    """
    lines = Path(path).read_text(encoding="utf-8").splitlines()

    cols = [l.split()[1].strip("'") for l in lines if l.lower().startswith("@attribute")]
    start = next(i for i, l in enumerate(lines) if l.strip().lower() == "@data") + 1

    rows = []
    for line in lines[start:]:
        if not line.strip():
            continue
        values = [v.strip() for v in line.split(",") if v.strip() != ""]
        rows.append(values)

    bad = [i for i, r in enumerate(rows) if len(r) != len(cols)]
    if bad:
        raise ValueError(f"{len(bad)} satır {len(cols)} sütuna uymuyor: {bad[:5]}")

    df = pd.DataFrame(rows, columns=cols).replace("?", pd.NA)
    for c in NUMERIC_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return clean_impossible_values(df) if clean else df


def clean_impossible_values(df):
    """Fizyolojik olarak imkansız değerleri NaN yapar (bkz. IMPOSSIBLE_LIMITS)."""
    df = df.copy()
    for col, (low, high) in IMPOSSIBLE_LIMITS.items():
        df[col] = df[col].mask((df[col] < low) | (df[col] > high))
    return df
