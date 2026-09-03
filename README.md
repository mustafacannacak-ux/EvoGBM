# EvoBoost: Evolutionary Oblique Gradient Boosted Decision Trees 🚀

[![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Scikit-Learn](https://img.shields.io/badge/API-Scikit--Learn%20Compatible-orange.svg)](https://scikit-learn.org/)
[![Hardware](https://img.shields.io/badge/Acceleration-CUDA%20GPU%20%7C%20Numba%20CPU-brightgreen.svg)]()
[![Academic](https://img.shields.io/badge/Hacettepe%20University-Master's%20Project-red.svg)]()

> **EvoBoost**, klasik gradyan güçlendirme kütüphanelerinin (XGBoost, LightGBM, CatBoost) en temel kısıtı olan eksene dik (axis-aligned) açgözlü bölünmelerin yerine; **Genetik Algoritmalar ile optimize edilen Eğik (Oblique: $w_1 x_1 + w_2 x_2 \ge \theta$) bölünmeleri**, **2. mertebe Newton-Raphson Taylor analitik yaprak çözücüsünü**, **CatBoost tarzı Sıralı Hedef Kodlamayı (Ordered Target Encoding)** ve **DART (Tree Dropout)** mekanizmasını GPU hızlandırmasıyla birleştiren yeni nesil bir makine öğrenmesi çerçevesidir.

---

## 🌟 Neden EvoBoost? (Öne Çıkan Özellikler)

```
        KLASİK GBDT (XGBoost / LightGBM)                       EVOBOOST OBLIQUE
              x2 ▲                                                  x2 ▲
                 │     ┌───┐                                           │       ╱
                 │  ┌──┘   └──┐                                        │      ╱ (w1*x1 + w2*x2 >= θ)
                 │──┘         └──                                      │     ╱
                 └───────────────► x1                                  └────╱──────────► x1
            (10 basamak, ezberlemeye meyilli)                     (Tek bir zarif doğru, yüksek genelleme)
```

1. **Eğik (Oblique) Karar Ağaçları:**  
   XGBoost ve LightGBM 1D histogram mimarileri nedeniyle yalnızca eksene dik ($x_j \ge \theta$) kesimler yapabilir. EvoBoost, Genetik Algoritma ile düğümlerde serbest açılı hiper-düzlemler ($w_1 x_1 + w_2 x_2 \ge \theta$) oluşturarak veriyi çok daha az derinlikle pürüzsüzce ayırır.
2. **2. Mertebe Taylor Analitik Yaprak Çözümü:**  
   Klasik evrimsel ağaçlar yaprak değerlerini mutasyonla aradığı için aşırı yavaştır. EvoBoost'ta örnekler yapraklara düştüğü anda yaprak ağırlığı XGBoost'un kapalı formülüyle $O(N)$ sürede anında analitik olarak hesaplanır:
   $$w^* = -\frac{\sum g_i}{\sum h_i + \lambda}$$
3. **CatBoost Üstünlükleri (Native Categorical & Ordered Boosting):**  
   - **Doğal Pandas Desteği:** `string`, `category` ve `object` tipindeki sütunları tek satır ön işleme gerektirmeden otomatik tespit eder.
   - **Sıralı Hedef Kodlama (Ordered Target Encoding):** Zaman permütasyonu sayesinde gelecekteki hedef değişkenin geçmişe sızmasını (Target Leakage) engeller.
   - **Düğüm Bazlı Evrimsel Düzeltme:** CatBoost'un aksine, düzeltme katsayısı ($\alpha$) düğüm bazında evrimsel olarak optimize edilir.
4. **DART (Tree Dropout) Mekanizması:**  
   İlk ağaçların aşırı baskın hale gelip sonraki ağaçların gürültüyü ezberlemesini (over-specialization) önlemek için her turda rastgele ağaç alt-kümelerini maskeler ve normalize eder.
5. **GPU Hızlandırması (CUDA SoA):**  
   Tüm popülasyon matrisleri *Structure of Arrays (SoA)* formatında GPU paylaşımlı belleğinde (shared memory) tutulur. CUDA olmayan ortamlarda otomatik çok çekirdekli Numba CPU paralel moduna geçer.
6. **Açıklanabilir Yapay Zeka (XAI - Feature Importance):**  
   Oblique katsayıların kareleri ($w_1^2, w_2^2$) ve yaprak kazançları ile harmanlanan nitelik önemi metrikleri (`model.feature_importances_`).

---

## 📊 Kıyaslama Sonuçları (Benchmark)

Altı popüler veri kümesinde aynı donanım altında yapılan test sonuçları:

| Veri Seti | Görev | Baseline CART | XGBoost | LightGBM | CatBoost | **EvoBoost Oblique** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Rotated Diagonal** | Sınıflandırma | 92.80% | 93.07% | 92.80% | 92.80% | **94.93%** 🏆 |
| **Breast Cancer** | Sınıflandırma | 93.71% | 95.10% | 95.80% | 95.80% | **93.01%** (AUC: 0.984) |
| **Titanic Survival** | Sınıflandırma | 83.23% | 82.93% | 83.23% | 82.62% | **82.93%** 🤝 |
| **Synthetic XOR** | Sınıflandırma | 88.33% | 91.00% | 91.00% | 91.00% | **91.00%** 🤝 |
| **German Credit** | Sınıflandırma | 76.00% | 76.80% | 75.20% | 75.20% | **72.00%** |
| **California Housing**| Regresyon | $R^2$: 0.573 | $R^2$: 0.728 | $R^2$: 0.736 | $R^2$: 0.672 | **$R^2$: 0.612** |

---

## 🚀 Hızlı Başlangıç (Quickstart)

EvoBoost, **Scikit-Learn API** standartlarına `%100` uyumludur:

```python
import pandas as pd
from models import EvoBoostClassifier

# Ham kategorik ve eksik veri içeren DataFrame (Tek satır ön işleme gerektirmez!)
df = pd.DataFrame({
    'age': [25, 42, 18, 33, None, 55],
    'city': ['Istanbul', 'Ankara', 'Izmir', 'Istanbul', 'Bursa', 'Antalya'],
    'income': [7000.0, 18000.0, 4500.0, 9200.0, 11000.0, 24000.0]
})
y = [0, 1, 0, 1, 1, 1]

# Modeli başlat
clf = EvoBoostClassifier(
    n_estimators=40,            # Ağaç sayısı
    learning_rate=0.15,         # Öğrenme oranı
    booster="dart",             # "gbtree" veya "dart" (dropout)
    oblique=True,               # Eğik (Oblique) düğümler aktif
    ordered_boosting=True,      # CatBoost tarzı sıralı boosting
    subsample=0.8,              # Satır örnekleme
    random_state=42
)

# Eğit ve Tahmin Et
clf.fit(df, y)
probs = clf.predict_proba(df)
preds = clf.predict(df)

# Açıklanabilir Nitelik Önemi
print("Nitelik Önem Dereceleri:", clf.feature_importances_)
```

---

## 🏗️ Proje Mimarisi (SOLID ve Modüler Tasarım)

```
evo_boost/
├── core/
│   ├── _encoder.py       # CatBoost Ordered Target Encoding ve Doğal Tip Algılama
│   ├── _metrics.py       # 1. & 2. Mertebe Taylor Gradyanları ve Analitik Yaprak Çözücü
│   ├── _genetics.py      # SoA Kromozom Mimarisi ve Oblique Mutasyon Operatörleri
│   ├── _evolver.py       # Popülasyon Döngüsü, Elitizm, Culling ve Seçilim
│   └── _cuda_engine.py   # 2D Grid CUDA Kernel ve Numba CPU Paralel Motoru
├── models.py             # BaseEvoBoost, EvoBoostClassifier, EvoBoostRegressor (Scikit-Learn API)
├── benchmarks/           # Karşılaştırmalı Deneyler ve Görselleştirme Kodları
├── thesis/               # Akademik Tez Metinleri (6 Bölüm + BibTeX Kaynakça)
└── README.md             # Proje Tanıtım ve Kullanım Kılavuzu
```

---

## 📚 Akademik Atıf (Citation)

Bu çalışmayı araştırmalarınızda veya akademik projelerinizde kullanırsanız lütfen aşağıdaki şekilde atıfta bulununuz:

```bibtex
@mastersthesis{evoboost2026,
  author  = {Nacak, Mustafa Can},
  title   = {EvoBoost: Genetik Algoritma ve Gradyan Güçlendirme Tabanlı Eğik Karar Ağacı Hibrit Mimarisi},
  school  = {Hacettepe Üniversitesi Fen Bilimleri Enstitüsü},
  year    = {2026},
  note    = {Tezsiz Yüksek Lisans Bitirme Projesi}
}
```

---

## 📄 Lisans

Bu proje [MIT Lisansı](LICENSE) altında açık kaynak olarak lisanslanmıştır.
