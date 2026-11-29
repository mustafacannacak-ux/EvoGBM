# EvoBoost: Evrimsel Eğik Karar Ağaçları ile Gradyan Artırma

[English](README.md) | **Türkçe** | [Dokümantasyon Sitesi](https://mustafacannacak-ux.github.io/evo_boost/?lang=tr)

[![Python](https://img.shields.io/badge/Python-3.10%2B-1B4F72.svg)](https://www.python.org/)
[![Lisans: MIT](https://img.shields.io/badge/Lisans-MIT-117A65.svg)](LICENSE)
[![Scikit-Learn](https://img.shields.io/badge/API-Scikit--Learn%20Uyumlu-2C3E50.svg)](https://scikit-learn.org/)
[![Numba JIT](https://img.shields.io/badge/Motor-Numba%20Paralel%20JIT-1B4F72.svg)](https://numba.pydata.org/)
[![Doğrulama](https://img.shields.io/badge/Doğrulama-5--Katlı%20CV-A93226.svg)](#5-katlı-çapraz-doğrulama-özet-sonuçları)

**EvoBoost**, geleneksel gradyan artırma kütüphanelerinin (XGBoost, LightGBM, CatBoost) eksene paralel tek değişkenli bölünme sınırını aşan, Scikit-Learn uyumlu bir makine öğrenmesi kütüphanesidir. İç içe iki seviyeli (bilevel) hibrit tasarımında; **iki değişkenli eğik bölünme hiperdüzlemleri** ($\mathbf{w}_k^T \mathbf{x} = \cos\phi_k \, x_{f_1} + \sin\phi_k \, x_{f_2} \ge \theta_k$) genetik algoritma ile evrimleştirilirken, terminal yaprak ağırlıkları **ikinci mertebe Taylor yaklaşımı** üzerinden kapalı formda deterministik olarak çözülür.

<p align="center">
  <img src="thesis/figures/fig3_1_workflow.png" alt="EvoBoost Beş Aşamalı Mimari Akış Şeması" width="92%">
</p>

---

## Temel Yenilikler ve Özellikler

1. **İki Değişkenli Eğik ve Hibrit Bölünmeler (`oblique=True`):** Her iç düğüm kutupsal açı $\phi_k \in (-\pi, \pi]$ ile birim normal vektörü parametrelenmiş doğrusal bir kesim uygular. `ObliqueToggleMutation` operatörü sayesinde gereken düğümler eksen-hizalı tek değişkenli kesimlere ($f_{k,2} = -1$) otomatik olarak dönebilir.
2. **Kapalı Formda İkinci Mertebe Analitik Yaprak Çözücü:** Sürekli yaprak ağırlıkları genetik arama uzayından tamamen çıkarılır ve $w_j^* = -G_j / (H_j + \lambda)$ denklemiyle doğrudan çözülür. Erişilebilir yaprak sayısını sayan $-\gamma |\mathcal{T}_{\text{reach}}(\mathbf{C})|$ cezası ağaç şişmesini engeller.
3. **Birleştirilmiş Numba JIT ve Bit-Düzeyinde Determinizm:** Popülasyon başlatma, turnuva seçimi, alt ağaç çaprazlaması ve altı özel mutasyon derlenmiş Numba JIT çekirdeklerinde çalışır (orta boyutlu veri setlerinde 30 ağaçlık warm-JIT eğitim `0.05–0.14 s`; örnek başına çıkarım `0.19 µs`). Aynı `random_state` ile ardışık çalıştırmalar bit düzeyinde aynıdır.
4. **Yerel Kategorik Destek ve `NaN` Yönlendirme:** `pandas.DataFrame` veya NumPy dizilerini doğrudan kabul eder; permütasyon-sıralı hedef kodlama, düğüm düzeyinde evrimleşen yumuşatma parametresi ($\alpha_k \in [0.5, 8.0]$) ve IEEE-754 korumalı kayıp değer yönlendirme biti ($b_{k,\text{nan}} \in \{0, 1\}$) içerir.
5. **Çok Yönlü Eğitim Seçenekleri:** Sürekli regresyon, ikili sınıflandırma, çok sınıflı Softmax ($C \ge 3$), DART ağaç düşürme (`booster="dart"`), GOSS alt örnekleme (`goss=True`), doğrulama tabanlı erken durdurma (`early_stopping_rounds`) ve özel amaç fonksiyonlarını (`objective`) destekler.
6. **Yerleşik Açıklanabilirlik ve ANSI C99 Dışa Aktarım:** Eğitim sırasında kare projeksiyon ağırlıklarıyla Özellik Önemi (`model.feature_importances_`) hesaplar ve sayısal modelleri bağımsız ANSI C99 koduna (`model.to_c_code()`) derler.

---

## Kurulum (`pip install`)

### GitHub üzerinden doğrudan kurulum

```bash
pip install git+https://github.com/mustafacannacak-ux/evo_boost.git
```

### Benchmark ve görselleştirme eklentileri ile kurulum

```bash
pip install "evoboost[benchmarks] @ git+https://github.com/mustafacannacak-ux/evo_boost.git"
```

### Yerel geliştirici kurulumu (kod üzerinde çalışma ve deneyleri tekrarlama için)

```bash
git clone https://github.com/mustafacannacak-ux/evo_boost.git
cd evo_boost
pip install -e .
```

Kurulumu doğrulamak için:

```bash
python -c "import evoboost; from evoboost import EvoBoostClassifier, EvoBoostRegressor; print(evoboost.__version__)"
```

> **Not:** Makale yayın sürecinin ardından `pip install evoboost` şeklinde PyPI dağıtımı da sunulacaktır. Şimdilik doğrudan GitHub üzerinden veya yerel kopyadan `pip` ile kurabilirsiniz.

---

## Hızlı Başlangıç ve Kullanım Örnekleri

### 1. İkili Sınıflandırma ve Scikit-Learn Uyumu

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_val_score, StratifiedKFold
from evoboost import EvoBoostClassifier

X, y = load_breast_cancer(return_X_y=True)

clf = EvoBoostClassifier(
    n_estimators=30,
    learning_rate=0.10,
    population_size=60,
    generations=15,
    max_nodes=15,
    oblique=True,
    random_state=42,
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(clf, X, y, cv=cv, scoring="roc_auc")
print(f"5-Katlı Ortalama AUC-ROC: {scores.mean():.4f} +/- {scores.std():.4f}")
```

### 2. Ham Kategorik Değişkenler ve Eksik Değerler (`NaN`)

Ön işlem (`OneHotEncoder` veya `SimpleImputer`) gerektirmez; `pandas.DataFrame` doğrudan verilebilir:

```python
import numpy as np
import pandas as pd
from evoboost import EvoBoostClassifier

df = pd.DataFrame({
    "yas": [25.0, 42.0, np.nan, 33.0, 48.0, 55.0],
    "sehir": ["Istanbul", "Ankara", "Izmir", "Istanbul", "Bursa", "Antalya"],
    "gelir": [7000.0, 18000.0, 4500.0, 9200.0, np.nan, 24000.0],
})
y = [0, 1, 0, 1, 1, 1]

clf = EvoBoostClassifier(n_estimators=20, learning_rate=0.10, random_state=42)
clf.fit(df, y)
olasiliklar = clf.predict_proba(df)
```

### 3. Çok Sınıflı Softmax Sınıflandırma

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from evoboost import EvoBoostClassifier

X, y = load_wine(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

clf = EvoBoostClassifier(n_estimators=30, learning_rate=0.10, oblique=True, random_state=42)
clf.fit(X_tr, y_tr)
print(f"Test Doğruluğu: %{accuracy_score(y_te, clf.predict(X_te)) * 100:.2f}")
```

### 4. Sürekli Regresyon ve Erken Durdurma (`early_stopping_rounds`)

```python
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from evoboost import EvoBoostRegressor

X, y = fetch_california_housing(return_X_y=True)
X_tr, X_val, y_tr, y_val = train_test_split(X[:2500], y[:2500], test_size=0.25, random_state=42)

reg = EvoBoostRegressor(
    n_estimators=50,
    learning_rate=0.15,
    max_nodes=25,
    oblique=True,
    random_state=42,
)
reg.fit(X_tr, y_tr, eval_set=(X_val, y_val), early_stopping_rounds=5)
print(f"En iyi tur: {reg.best_iteration_} | R2: {r2_score(y_val, reg.predict(X_val)):.4f}")
```

### 5. DART Ağaç Düşürme, GOSS ve Özel Amaç Fonksiyonu

```python
from evoboost import EvoBoostClassifier, EvoBoostRegressor

# DART + Gradient-Based One-Side Sampling (GOSS)
clf_dart = EvoBoostClassifier(
    n_estimators=30,
    booster="dart",
    rate_drop=0.2,
    skip_drop=0.5,
    goss=True,
    top_rate=0.2,
    other_rate=0.1,
    random_state=42,
)

# Özel türevlenebilir kayıp fonksiyonu: objective(y_true, y_pred) -> (grad, hess)
def pseudo_huber(y_true, y_pred):
    delta = 1.0
    diff = y_pred - y_true
    denom = (1.0 + (diff / delta) ** 2) ** 0.5
    return diff / denom, 1.0 / (denom ** 3)

reg_custom = EvoBoostRegressor(n_estimators=20, objective=pseudo_huber, random_state=42)
```

### 6. Özellik Önemi ve Bağımsız ANSI C99 Dışa Aktarım

```python
# Eğik Yapısal Kazanç (toplamları 1.0'a normalize edilir)
onemler = clf.feature_importances_

# Sayısal modeller için sıfır bağımlılıklı ANSI C99 kodu üretimi
c_kodu = clf.to_c_code("evoboost_model.c", function_name="evoboost_predict")
# Derleme: gcc -O3 -shared -fPIC -o model.so evoboost_model.c -lm
```

---

## Temel Hiperparametreler

| Parametre | Varsayılan | Açıklama |
| :--- | :--- | :--- |
| `n_estimators` | `30` | Dış gradyan artırma turu sayısı $M$. |
| `learning_rate` | `0.15` | Her zayıf öğreniciye uygulanan küçültme katsayısı $\eta \in (0, 1]$. |
| `population_size` | `60` | Her artırma turundaki genetik popülasyon boyutu $N_p$. |
| `generations` | `15` | Tur başına evrimsel nesil sayısı $G_{\max}$. |
| `max_nodes` | `15` | Sabit SoA düğüm kapasitesi ($15 \Rightarrow D=3$, 8 yaprak; $25 \Rightarrow D \le 4$). |
| `oblique` | `True` | İki değişkenli eğik bölünmeleri ($w_1 x_{f_1} + w_2 x_{f_2} \ge \theta$) etkinleştirir. |
| `gamma` | `0.05` | Yaprak sayısı karmaşıklık cezası $\gamma$. |
| `lambda_reg` | `1.0` | $L_2$ yaprak ağırlığı düzenlileştirme katsayısı $\lambda$. |
| `booster` | `"gbtree"` | Artırma modu: `"gbtree"` veya `"dart"` (stokastik ağaç düşürme). |
| `goss` | `False` | Gradyan tabanlı tek taraflı örneklemeyi (`top_rate=0.2`, `other_rate=0.1`) açar. |
| `subsample` / `colsample_bytree` | `1.0` / `1.0` | Satır ve sütun alt örnekleme oranları. |
| `cat_features` | `None` | Kategorik sütun ad/indeks listesi (`None` ise otomatik algılanır). |
| `random_state` | `None` | NumPy ve Numba JIT çekirdekleri için deterministik rastgelelik tohumu. |

---

## 5-Katlı Çapraz Doğrulama Özet Sonuçları

Tüm deneyler kat-içi (`fold-local`) `OrdinalEncoder` ve tüm GBDT çerçeveleri arasında birebir eşitlenmiş hiperparametrelerle ($M = 30$; sınıflandırmada $\eta = 0.10$, regresyonda $\eta = 0.15$) **5-katlı çapraz doğrulama** üzerinden gerçekleştirilmiştir.

<p align="center">
  <img src="thesis/figures/decision_boundaries.png" alt="Karar Sınırları Karşılaştırması" width="96%">
</p>

- **İkili Sınıflandırma (7 Veri Seti):** Ortalama Doğruluk **%87.33** (LightGBM %87.40, XGBoost %87.19, CatBoost %86.95, CART %83.77) ve tüm modeller arasında **1. sıra ortalama AUC-ROC sıralaması (1.71)** (Friedman testi: $\chi^2_{\text{Acc}} = 13.26, p = 0.0101$; $\chi^2_{\text{AUC}} = 16.57, p = 0.0023$). Öne çıkanlar: *Breast Cancer* **%96.14 / 0.9946 AUC**, *Banknote* **%99.56 / 1.0000 AUC**, *Ionosphere* **0.9698 AUC**, *Pima Diabetes* **0.8348 AUC**.
- **Çok Sınıflı Sınıflandırma (3 Veri Seti):** *Iris* (`%96.00`), *Wine* (`%97.17`, F1 `0.9731`) ve 10 sınıflı *Optical Digits* (`%94.71`) üzerinde **%95.96 ortalama doğruluk ile 1. sıra**.
- **Sürekli Regresyon (2 Veri Seti):** *California Housing* $R^2 = 0.7446 \pm 0.0199$; *Diabetes Progression* $R^2 = 0.4590 \pm 0.0408$ (5 model arasında en düşük kat-larası standart sapma).
- **Ablasyon Çalışması (`oblique=False` vs. `oblique=True`):** Eğik hiperdüzlemler üç veri setinin tamamında doğruluğu artırmıştır (*Rotated Diagonal*: `%94.00 -> %95.60`, *Breast Cancer*: `%95.96 -> %96.14`, *Titanic*: `%79.99 -> %80.29`; Wilcoxon $\Delta = +0.69\%, p = 0.0581$).

---

## Testler ve Deneylerin Tekrarlanması

```bash
# Birim testlerini çalıştır (determinizm, NaN yönlendirme, DART, sklearn clone, C99, encoder)
python -m unittest discover -s tests -v

# 5-katlı CV benchmark betiklerini çalıştır (evoboost[benchmarks] gerektirir)
python benchmarks/run_popular_benchmarks.py
python benchmarks/run_multiclass_benchmark.py
python benchmarks/run_oblique_benchmark.py
```

---

## Atıf (Citation)

```bibtex
@article{nacak2026evoboost,
  author  = {Nacak, Mustafa Can and {\.I}{\c{c}}en, Duygu},
  title   = {EvoBoost: Evolutionary Gradient Boosted Oblique Decision Trees with Second-Order Analytic Leaf Optimization},
  year    = {2026},
  note    = {Department of Statistics / Data Science Graduate Program, Hacettepe University}
}
```

## Lisans

Bu proje [MIT Lisansı](LICENSE) altında lisanslanmıştır.
