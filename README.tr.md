<p align="center">
  <img src="https://raw.githubusercontent.com/mustafacannacak-ux/EvoGBM/main/docs/assets/evogbm_logo.png" alt="EvoGBM Logosu" width="440">
</p>

# EvoGBM: Evrimsel Eğik Karar Ağaçlı Gradyan Artırma

[English](README.md) | **Türkçe** | [Read the Docs](https://evogbm.readthedocs.io/en/stable/) | [Proje Vitrini](https://mustafacannacak-ux.github.io/EvoGBM/?lang=tr)

[![PyPI](https://img.shields.io/pypi/v/evogbm.svg?color=1B4F72)](https://pypi.org/project/evogbm/)
[![Docs](https://readthedocs.org/projects/evogbm/badge/?version=stable)](https://evogbm.readthedocs.io/en/stable/)
[![CI](https://github.com/mustafacannacak-ux/EvoGBM/actions/workflows/ci.yml/badge.svg)](https://github.com/mustafacannacak-ux/EvoGBM/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-1B4F72.svg)](https://www.python.org/)
[![Lisans: MIT](https://img.shields.io/badge/Lisans-MIT-117A65.svg)](LICENSE)
[![Scikit-Learn](https://img.shields.io/badge/API-Scikit--Learn%20Uyumlu-2C3E50.svg)](https://scikit-learn.org/)
[![Numba JIT](https://img.shields.io/badge/Motor-Numba%20Paralel%20JIT-1B4F72.svg)](https://numba.pydata.org/)
[![Doğrulama](https://img.shields.io/badge/Doğrulama-5--Katlı%20CV-A93226.svg)](#5-katlı-çapraz-doğrulama-özet-sonuçları-30-veri-seti)

**EvoGBM**, geleneksel gradyan artırma kütüphanelerinin (XGBoost, LightGBM, CatBoost) eksene paralel tek değişkenli bölünme sınırını aşan, Scikit-Learn uyumlu bir makine öğrenmesi kütüphanesidir. İç içe iki seviyeli (bilevel) hibrit tasarımında; **iki değişkenli eğik bölünme hiperdüzlemleri** ($\mathbf{w}_k^T \mathbf{x} = \cos\phi_k \, x_{f_1} + \sin\phi_k \, x_{f_2} \ge \theta_k$) genetik algoritma ile evrimleştirilirken, terminal yaprak ağırlıkları **ikinci mertebe Taylor yaklaşımı** üzerinden kapalı formda deterministik olarak çözülür.

<p align="center">
  <img src="https://raw.githubusercontent.com/mustafacannacak-ux/EvoGBM/main/thesis/figures/fig3_1_workflow.png" alt="EvoGBM Beş Aşamalı Mimari Akış Şeması" width="92%">
</p>

---

## Temel Yenilikler ve Özellikler

1. **İki Değişkenli Eğik ve Hibrit Bölünmeler (`oblique=True`):** Her iç düğüm kutupsal açı $\phi_k \in (-\pi, \pi]$ ile birim normal vektörü parametrelenmiş doğrusal bir kesim uygular. `ObliqueToggleMutation` operatörü sayesinde gereken düğümler eksen-hizalı tek değişkenli kesimlere ($f_{k,2} = -1$) otomatik olarak dönebilir.
2. **Kapalı Formda İkinci Mertebe Analitik Yaprak Çözücü:** Sürekli yaprak ağırlıkları genetik arama uzayından tamamen çıkarılır ve $w_j^* = -G_j / (H_j + \lambda)$ denklemiyle doğrudan çözülür. Erişilebilir yaprak sayısını sayan $-\gamma |\mathcal{T}_{\text{reach}}(\mathbf{C})|$ cezası ağaç şişmesini engeller.
3. **Birleştirilmiş Numba JIT ve Bit-Düzeyinde Determinizm:** Popülasyon başlatma, turnuva seçimi, alt ağaç çaprazlaması ve altı özel mutasyon derlenmiş Numba JIT çekirdeklerinde çalışır (ikili ve regresyon veri setlerinde 30 ağaçlık warm-JIT eğitim `0.05–0.28 s`; örnek başına CPU çıkarım `0.22 µs`). Aynı `random_state` ile ardışık çalıştırmalar bit düzeyinde aynıdır.
4. **Yerel Kategorik Destek ve `NaN` Yönlendirme:** `pandas.DataFrame` veya NumPy dizilerini doğrudan kabul eder; permütasyon-sıralı hedef kodlama, düğüm düzeyinde evrimleşen yumuşatma parametresi ($\alpha_k \in [0.5, 8.0]$) ve IEEE-754 korumalı kayıp değer yönlendirme biti ($b_{k,\text{nan}} \in \{0, 1\}$) içerir.
5. **Çok Yönlü Eğitim Seçenekleri:** Sürekli regresyon, ikili sınıflandırma, çok sınıflı Softmax ($C \ge 3$), DART ağaç düşürme (`booster="dart"`), GOSS alt örnekleme (`goss=True`), doğrulama tabanlı erken durdurma (`early_stopping_rounds`) ve özel amaç fonksiyonlarını (`objective`) destekler.
6. **Yerleşik Açıklanabilirlik ve ANSI C99 Dışa Aktarım:** Eğitim sırasında kare projeksiyon ağırlıklarıyla Özellik Önemi (`model.feature_importances_`) hesaplar ve sayısal modelleri bağımsız ANSI C99 koduna (`model.to_c_code()`) derler.

---

## Kurulum (`pip install`)

### PyPI üzerinden kurulum (önerilen)

```bash
pip install evogbm
```

### Benchmark ve görselleştirme eklentileri ile kurulum

```bash
pip install "evogbm[benchmarks]"
```

### GitHub üzerinden geliştirici sürümü kurulumu

```bash
pip install git+https://github.com/mustafacannacak-ux/EvoGBM.git
```

### Yerel geliştirici kurulumu (kod üzerinde çalışma ve deneyleri tekrarlama için)

```bash
git clone https://github.com/mustafacannacak-ux/EvoGBM.git
cd EvoGBM
pip install -e ".[dev]"
```

Kurulumu doğrulamak için:

```bash
python -c "import evogbm; from evogbm import EvoGBMClassifier, EvoGBMRegressor; print(evogbm.__version__)"
```

---

## Hızlı Başlangıç ve Kullanım Örnekleri

### 1. İkili Sınıflandırma ve Scikit-Learn Uyumu

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_val_score, StratifiedKFold
from evogbm import EvoGBMClassifier

X, y = load_breast_cancer(return_X_y=True)

clf = EvoGBMClassifier(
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
from evogbm import EvoGBMClassifier

df = pd.DataFrame({
    "yas": [25.0, 42.0, np.nan, 33.0, 48.0, 55.0],
    "sehir": ["Istanbul", "Ankara", "Izmir", "Istanbul", "Bursa", "Antalya"],
    "gelir": [7000.0, 18000.0, 4500.0, 9200.0, np.nan, 24000.0],
})
y = [0, 1, 0, 1, 1, 1]

clf = EvoGBMClassifier(n_estimators=20, learning_rate=0.10, random_state=42)
clf.fit(df, y)
olasiliklar = clf.predict_proba(df)
```

### 3. Çok Sınıflı Softmax Sınıflandırma

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from evogbm import EvoGBMClassifier

X, y = load_wine(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

clf = EvoGBMClassifier(n_estimators=30, learning_rate=0.10, oblique=True, random_state=42)
clf.fit(X_tr, y_tr)
print(f"Test Doğruluğu: %{accuracy_score(y_te, clf.predict(X_te)) * 100:.2f}")
```

### 4. Sürekli Regresyon ve Erken Durdurma (`early_stopping_rounds`)

```python
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from evogbm import EvoGBMRegressor

X, y = fetch_california_housing(return_X_y=True)
X_tr, X_val, y_tr, y_val = train_test_split(X[:2500], y[:2500], test_size=0.25, random_state=42)

reg = EvoGBMRegressor(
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
from evogbm import EvoGBMClassifier, EvoGBMRegressor

# DART + Gradient-Based One-Side Sampling (GOSS)
clf_dart = EvoGBMClassifier(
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

reg_custom = EvoGBMRegressor(n_estimators=20, objective=pseudo_huber, random_state=42)
```

### 6. Özellik Önemi ve Bağımsız ANSI C99 Dışa Aktarım

```python
# Eğik Yapısal Kazanç (toplamları 1.0'a normalize edilir)
onemler = clf.feature_importances_

# Sayısal modeller için sıfır bağımlılıklı ANSI C99 kodu üretimi
c_kodu = clf.to_c_code("evogbm_model.c", function_name="evogbm_predict")
# Derleme: gcc -O3 -shared -fPIC -o model.so evogbm_model.c -lm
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

## 5-Katlı Çapraz Doğrulama Özet Sonuçları (30 Veri Seti)

Tüm deneyler kat-içi (`fold-local`) `OrdinalEncoder` ve tüm GBDT çerçeveleri arasında birebir eşitlenmiş hiperparametrelerle ($M = 30$; sınıflandırmada $\eta = 0.10$, regresyonda $\eta = 0.15$) **5-katlı çapraz doğrulama** üzerinden gerçekleştirilmiştir.

<p align="center">
  <img src="https://raw.githubusercontent.com/mustafacannacak-ux/EvoGBM/main/thesis/figures/decision_boundaries.png" alt="Karar Sınırları Karşılaştırması" width="88%">
</p>

- **İkili Sınıflandırma (15 Farklı Veri Seti):** **1. sıra ortalama AUC-ROC (`0.9032`, ortak 1. sıra `2.20`)** ve **`%86.26` ortalama doğruluk** (sıra `2.37`; XGBoost `%86.22`, CatBoost `%86.08`, CART `%82.53`, LightGBM `%86.45`; Friedman $\chi^2_{\text{Acc}} = 28.51, p = 9.82\times 10^{-6}$; $\chi^2_{\text{AUC}} = 33.01, p = 1.19\times 10^{-6}$).
- **Çok Sınıflı Sınıflandırma (7 Veri Seti):** **Genel ortalama doğrulukta (`%84.17`, sıra `1.79`) ve Macro-F1 ortalama sırasında (`1.43`, ortalama `0.7997`) 1. sıra**; sınıf-özel *one-vs-rest* sıralı hedef kodlama sayesinde tamamen kategorik *Car Evaluation* veri setinde (`%90.45` / `0.6961`) CART, CatBoost ve XGBoost'u Macro-F1'de geride bırakır, *Vehicle Silhouettes* (`%76.60`) ve *Glass* (`%78.08`) üzerinde liderdir.
- **Sürekli Regresyon (7 Veri Seti):** Hem **ortalama $R^2$ (`0.7637`, sıra `1.86`) hem RMSE (`10.1520`, sıra `1.86`) değerlerinde 1. sıra** (*Abalone* `0.5690`, *Auto MPG* `0.8666`, *Airfoil* `0.8382`).
- **Ablasyon Çalışması (`oblique=False` vs. `oblique=True`):** Eğik hiperdüzlemler *Rotated Diagonal* (`%93.07 -> %95.53`), *Breast Cancer* (`%95.96 -> %96.14`) ve *Titanic* (`%79.99 -> %80.29`) üzerinde anlamlı eşleştirilmiş kazanç sağlar (Wilcoxon $\Delta = +0.98\%, W = 84.50, p = 0.0222$).

## Ek Materyal ve Özellik İstatistikleri (`Supplementary Material`)

Tüm **30 veri seti ve 504 özniteliğin** (446 sayısal, 58 kategorik) ortalama, standart sapma, medyan, $Q_1, Q_3$, çeyrekler açıklığı (IQR), min/maks, çarpıklık (skewness), basıklık (kurtosis), kategorik kardinalite/mod/entropi, eksik değer oranları ve 30 SHAP vs. $\mathcal{I}_f$ grafiği [`supplementary/README.md`](supplementary/README.md) altında GitHub üzerinde doğrudan görüntülenebilir (CSV tabloları: [`dataset_summary.csv`](supplementary/dataset_summary.csv), [`feature_statistics.csv`](supplementary/feature_statistics.csv), [`shap_summary_30.csv`](supplementary/shap_summary_30.csv)).

---

## Testler ve Deneylerin Tekrarlanması

```bash
# Birim testlerini çalıştır (determinizm, NaN yönlendirme, DART, sklearn clone, C99, encoder)
python -m unittest discover -s tests -v

# 30 veri seti sabit bütçe ve Nested HPO deneylerini çalıştır (evogbm[benchmarks] gerektirir)
python benchmarks/run_30dataset_benchmarks.py
python benchmarks/run_nested_hpo_benchmark.py
python benchmarks/generate_supplementary_package.py
```

---

## Atıf (Citation)

```bibtex
@article{nacak2026evogbm,
  author  = {Nacak, Mustafa Can and {\.I}{\c{c}}en, Duygu},
  title   = {EvoGBM: Evolutionary Oblique Gradient Boosting Machine with Second-Order Analytic Leaf Optimization},
  year    = {2026},
  note    = {Department of Statistics / Data Science Graduate Program, Hacettepe University}
}
```

## Lisans

Bu proje [MIT Lisansı](LICENSE) altında lisanslanmıştır.
