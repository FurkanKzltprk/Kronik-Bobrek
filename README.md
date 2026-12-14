# Laboratuvar Verilerinden Kronik Böbrek Hastalığı Sınıflandırması

Fırat Üniversitesi Bilgisayar Mühendisliği Tasarım Dersi projesi.
Ekip: Furkan Kızıltoprak, Eren Yığmatepe, Yunus Emre Suna

Rutin kan ve idrar tahlili sonuçlarından bir kişide kronik böbrek hastalığı (KBH) olup olmadığını tahmin eden makine öğrenmesi modelleri ve bu modeli kullanan bir tahmin arayüzü.

> Bu çalışma bir karar destek aracıdır; tanı koymaz. Nihai karar her zaman hekime aittir.

## Veri seti
UCI Machine Learning Repository - Chronic Kidney Disease
400 kayıt (250 KBH, 150 sağlıklı), 24 özellik, %10,1 eksik değer
https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease

Veride bulunan format hataları (fazladan virgül, tab karakterleri) ve fizyolojik olarak imkansız 3 değer (potasyum 39 ve 47, sodyum 4,5) okuma sırasında düzeltilir.

## Yöntem (kısaca)
1. Keşifsel veri analizi (sınıf dağılımı, eksik değerler, sınıflara göre laboratuvar değerleri)
2. Ön işleme: kategorik değerleri 0/1'e çevirme, eksik değerleri medyan / KNN ile doldurma, ölçekleme. Hepsi scikit-learn Pipeline içinde yapılır; böylece çapraz doğrulamada veri sızıntısı olmaz.
3. 6 model (Lojistik Regresyon, KNN, SVM, Karar Ağacı, Random Forest, XGBoost) 10 katlı tabakalı çapraz doğrulama ile karşılaştırıldı.
4. En iyi üç model için hiperparametre araması yapıldı (GridSearchCV).
5. Özellik önemi ve SHAP ile modelin hangi değerlere baktığı incelendi; hatalı tahminler tek tek analiz edildi.
6. Güvenilirlik testleri: olasılık kalibrasyonu (Brier skoru), karar eşiği, eksik giriş dayanıklılığı, fonksiyonel olmayan gereksinimler.
7. Nihai model Streamlit arayüzüne aktarıldı.

## Sonuçlar (16 laboratuvar özelliği, 10 katlı tabakalı çapraz doğrulama)

| Model              | Doğruluk | Kesinlik | Duyarlılık |    F1 | ROC-AUC |
|:-------------------|---------:|---------:|-----------:|------:|--------:|
| XGBoost            |    0,992 |    0,996 |      0,992 | 0,994 |   0,999 |
| Random Forest      |    0,988 |    0,989 |      0,992 | 0,990 |   1,000 |
| SVM                |    0,988 |    0,989 |      0,992 | 0,990 |   1,000 |
| Lojistik Regresyon |    0,985 |    0,989 |      0,988 | 0,988 |   1,000 |
| Karar Ağacı        |    0,982 |    0,985 |      0,988 | 0,986 |   0,981 |
| KNN                |    0,977 |    0,985 |      0,980 | 0,982 |   0,998 |

- **Nihai model:** Random Forest (300 ağaç, medyanla doldurma). Hiperparametre araması F1'i en fazla 0,0002 değiştirdiği için varsayılan ayar korundu.
- **En etkili değerler (SHAP):** hemoglobin, serum kreatinin, idrar dansitesi, hematokrit, idrarda albümin. Bu beş değer toplam etkinin yaklaşık %79'unu oluşturuyor.
- **Hatalar:** 400 kişiden 5'inde hata (2 kaçan hasta, 3 yanlış alarm). Yanlış alarmların üçünde de hemoglobin eksik; kaçan hastaların değerleri sağlıklı aralığın sınırında.
- **Kalibrasyon:** Brier skoru 0,0102; olasılıkların çoğu %0–20 veya %80–100 aralığında ve gerçek oranlarla örtüşüyor.
- **Eksik giriş:** Sadece temel 5 değer girildiğinde F1 0,986 (tam girişte 0,990). Temel 5 değer olmadan kesinlik 0,662'ye düşüyor.

## Tahmin arayüzü

- Kan ve idrar tahlili değerleri birimleriyle girilir. Her değerin altında yaklaşık referans aralığı görünür ve değer girildiği anda "Düşük / Normal / Yüksek" olarak işaretlenir.
- Temel 5 değer (hemoglobin, serum kreatinin, hematokrit, idrar dansitesi, idrarda albümin) zorunludur; diğerleri boş bırakılabilir ve medyanla doldurulur.
- Eğitim verisinin fizyolojik aralığı dışındaki değerlerde (ör. potasyum 47) hesaplama yapılmaz, kullanıcı uyarılır.
- Sonuç, KBH olasılığı ve %30–70 belirsiz bölgesini gösteren bir risk cetveliyle verilir; yanında bu sonuca en çok etki eden 6 değer (SHAP) gösterilir.
- Olasılık belirsiz bölgedeyse "ek tetkik önerilir" uyarısı, çok sayıda alan boşsa düşük güven uyarısı çıkar.
- Girilen değerler hiçbir yere kaydedilmez.

| KBH örneği | Sağlıklı örneği |
|:---:|:---:|
| ![KBH sonucu](figures/arayuz_sonuc_kbh.png) | ![Sağlıklı sonucu](figures/arayuz_sonuc_saglikli.png) |

## Klasör yapısı
```
data/        veri seti (ARFF)
src/         ortak Python kodları
  data_loader.py     ARFF okuma, format hatalarını ve imkansız değerleri düzeltme
  preprocessing.py   kodlama, eksik değer doldurma, ölçekleme (Pipeline)
  models.py          6 model ve 10 katlı çapraz doğrulama
  train.py           nihai modeli eğitip models/ klasörüne kaydetme
notebooks/
  01_EDA.ipynb                  keşifsel veri analizi
  02_preprocessing.ipynb        veri ön işleme adımları
  03_modeling.ipynb             model karşılaştırma ve hiperparametre araması
  04_explainability.ipynb       özellik önemi, SHAP, hata analizi, nihai model
  05_reliability_tests.ipynb    kalibrasyon, eşik, eksik giriş ve FNG testleri
app/app.py   Streamlit tahmin arayüzü
figures/     grafikler ve arayüz ekran görüntüleri
results/     sonuç tabloları (CSV)
models/      eğitilmiş model
```

## Kurulum ve çalıştırma

Gerekenler: Python 3.10 veya üstü ve Git.

**1. Repoyu indirin**
```bash
git clone https://github.com/FurkanKzltprk/Kronik-Bobrek.git
cd Kronik-Bobrek
```
Git kullanmıyorsanız GitHub sayfasında **Code → Download ZIP** ile indirip klasörü açabilirsiniz.

**2. Sanal ortamı oluşturup açın**
```bash
python -m venv .venv
```
| Terminal | Sanal ortamı açma komutu |
|:--|:--|
| Windows – Git Bash | `source .venv/Scripts/activate` |
| Windows – PowerShell | `.venv\Scripts\Activate.ps1` |
| Windows – CMD | `.venv\Scripts\activate.bat` |
| macOS / Linux | `source .venv/bin/activate` |

Satırın başında `(.venv)` görünmelidir. PowerShell "script çalıştırma kapalı" hatası verirse bir kez `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` çalıştırın.

**3. Paketleri kurun**
```bash
pip install -r requirements.txt
```

**4. Modeli eğitin** (kendi bilgisayarınızdaki paket sürümleriyle uyumlu olması için)
```bash
python -m src.train
```

**5. Arayüzü başlatın**
```bash
streamlit run app/app.py
```
Tarayıcıda `http://localhost:8501` açılır. Kapatmak için terminalde `Ctrl + C`.

**Notebook'lar:** VS Code'da klasörü açın, bir notebook'ta sağ üstten **Select Kernel → .venv** seçip **Run All** deyin. Sırayla 01'den 05'e kadar çalıştırın; 04 modeli de yeniden kaydeder.

## Kaynaklar
1. Rubini, L., Soundarapandian, P., Eswaran, P. (2015). Chronic Kidney Disease [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5G020
2. Qin, J. et al. (2020). A Machine Learning Methodology for Diagnosing Chronic Kidney Disease. IEEE Access, 8, 20991-21002. https://doi.org/10.1109/ACCESS.2019.2963053
3. Troyanskaya, O. et al. (2001). Missing value estimation methods for DNA microarrays. Bioinformatics, 17(6), 520-525. https://doi.org/10.1093/bioinformatics/17.6.520
4. Kaufman, S. et al. (2012). Leakage in data mining: Formulation, detection, and avoidance. ACM TKDD, 6(4), 1-21. https://doi.org/10.1145/2382577.2382579
5. Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5-32. https://doi.org/10.1023/A:1010933404324
6. Lundberg, S. M., Lee, S.-I. (2017). A unified approach to interpreting model predictions. NeurIPS 30.
7. Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. Monthly Weather Review, 78(1), 1-3.
