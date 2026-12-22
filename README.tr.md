<p align="center">
  <img src="https://raw.githubusercontent.com/mustafacannacak-ux/EvoGBM/main/docs/assets/evogbm_logo.png" alt="EvoGBM" width="380">
</p>

<p align="center">
  <a href="https://pypi.org/project/evogbm/"><img src="https://img.shields.io/pypi/v/evogbm.svg?color=1B4F72" alt="PyPI"></a>
  <a href="https://github.com/mustafacannacak-ux/EvoGBM/actions/workflows/ci.yml"><img src="https://github.com/mustafacannacak-ux/EvoGBM/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://evogbm.readthedocs.io/en/stable/"><img src="https://readthedocs.org/projects/evogbm/badge/?version=stable" alt="Docs"></a>
  <a href="https://github.com/mustafacannacak-ux/EvoGBM/blob/main/LICENSE"><img src="https://img.shields.io/badge/Lisans-MIT-117A65.svg" alt="Lisans: MIT"></a>
</p>

<p align="center">
  <a href="https://github.com/mustafacannacak-ux/EvoGBM/blob/main/README.md">English</a> | Türkçe | <a href="https://evogbm.readthedocs.io/en/stable/">Dokümantasyon</a>
</p>

EvoGBM, ağaçları yalnızca tek bir değişken yerine iki değişkenin doğrusal birleşimiyle bölünebilen bir gradyan artırma kütüphanesidir. Bölünmeler genetik algoritma ile aranır ve kütüphane scikit-learn `fit`/`predict` arayüzünü izler.

<p align="center">
  <img src="https://raw.githubusercontent.com/mustafacannacak-ux/EvoGBM/main/docs/assets/readme_boundary_comparison.png" alt="XGBoost eksene paralel merdiven sınırı ve EvoGBM eğik sınırı" width="88%">
  <br>
  <em>Döndürülmüş doğrusal bir problemde eksene paralel merdiven sınırı (XGBoost, derinlik 4) ile daha pürüzsüz eğik sınır (EvoGBM, derinlik 3).</em>
</p>

## Kurulum

```bash
pip install evogbm
```

Python 3.10+ ve `scikit-learn>=1.6` gerektirir. Bir oturumdaki ilk `fit()` çağrısı Numba çekirdeklerini derler (yaklaşık 1–3 sn); sonraki çağrılar önbelleği kullanır.

## Hızlı Başlangıç

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from evogbm import EvoGBMClassifier

X, y = load_breast_cancer(return_X_y=True)

clf = EvoGBMClassifier(
    n_estimators=30,
    learning_rate=0.10,
    oblique=True,
    random_state=42,
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(clf, X, y, cv=cv, scoring="roc_auc")
print(f"5-Fold AUC-ROC: {scores.mean():.4f} +/- {scores.std():.4f}")
```

Çıktı:

```text
5-Fold AUC-ROC: 0.9946 +/- 0.0041
```

## Ne zaman EvoGBM kullanmalı (ne zaman kullanmamalı)

EvoGBM şu durumlarda uygundur:

- İlişkili sayısal öznitelikler veya eğik karar sınırları içeren küçük-orta boyutlu (yaklaşık 10 bin satıra kadar) veri setleri.
- Sığ ağaçlar (derinlik 3, en fazla 8 yaprak) veya bağımsız ANSI C99 dışa aktarımı (`to_c_code()`) gereken senaryolar.
- Hızlı CPU çıkarımının önemli olduğu durumlar (aynı makinede örnek başına 0.22 us; XGBoost için 0.68 us).

Şu durumlarda LightGBM, XGBoost veya CatBoost tercih edin:

- Büyük tablolarda (50 bin+ satır) veya çok sınıflı (10+) problemlerde eğitim hızı öncelikliyse.
- Sürekli geometri içermeyen tamamen ayrık/kategorik kural tabloları söz konusuysa.
- Seyrek matris (`scipy.sparse`) girdisi veya GPU eğitimi gerekiyorsa (EvoGBM CPU üzerinde eğitilir).

## Benchmark özeti

29 sabit bütçeli veri setinin özeti (5-katlı CV, 30 ağaç, yalnızca CPU, AMD Ryzen 7 9700X). Düşük sıra daha iyidir:

| Model | İkili AUC sırası (15) | Çok sınıflı Acc sırası (7) | Regresyon R² sırası (7) | Medyan eğitim / kat |
| :--- | :---: | :---: | :---: | :---: |
| EvoGBM | 2.20 | 1.79 | 1.86 | 0.119 s |
| LightGBM | 2.20 | 2.36 | 2.43 | 0.007 s |
| XGBoost | 3.07 | 2.64 | 2.43 | 0.011 s |
| CatBoost | 2.53 | 3.21 | 3.29 | 0.042 s |
| CART | 5.00 | 5.00 | 5.00 | 0.002 s |

Dört gradyan artırma modeli de CART'ı geride bırakır; EvoGBM, LightGBM, XGBoost ve CatBoost arasındaki ikili sıra farkları ise Nemenyi kritik farkının içinde kalır.

## Dokümantasyon

Ayrıntılı rehberler, hiperparametre referansı ve örnekler [evogbm.readthedocs.io](https://evogbm.readthedocs.io/en/stable/) adresindedir:

- [Hızlı başlangıç ve GridSearchCV](https://evogbm.readthedocs.io/en/stable/user-guide/quickstart/)
- [Kategorik değişkenler ve eksik değerler (`NaN`)](https://evogbm.readthedocs.io/en/stable/user-guide/categoricals-and-nan/)
- [DART, GOSS, `sample_weight`, özel amaç fonksiyonları ve C99 dışa aktarım](https://evogbm.readthedocs.io/en/stable/user-guide/advanced/)
- [Teori ve algoritma](https://evogbm.readthedocs.io/en/stable/theory/)
- [30 veri seti benchmark sonuçları ve nested HPO](https://evogbm.readthedocs.io/en/stable/benchmarks/) ([ek CSV ve SHAP raporları](https://github.com/mustafacannacak-ux/EvoGBM/tree/main/paper/supplementary))
- [API referansı](https://evogbm.readthedocs.io/en/stable/api/estimators/)

## Atıf

```bibtex
@article{nacak2026evogbm,
  author  = {Nacak, Mustafa Can and {\.I}{\c{c}}en, Duygu},
  title   = {EvoGBM: Evolutionary Oblique Gradient Boosting Machine with Second-Order Analytic Leaf Optimization},
  year    = {2026},
  note    = {Department of Statistics / Data Science Graduate Program, Hacettepe University}
}
```

## Lisans

MIT Lisansı. Ayrıntılar için [LICENSE](https://github.com/mustafacannacak-ux/EvoGBM/blob/main/LICENSE) dosyasına bakın.
