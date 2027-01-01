<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/mustafacannacak-ux/EvoGBM/main/docs/assets/evogbm-logo-dark.png">
    <img src="https://raw.githubusercontent.com/mustafacannacak-ux/EvoGBM/main/docs/assets/evogbm-logo-light.png" alt="EvoGBM" width="300">
  </picture>
</p>

<p align="center">
  <a href="https://pypi.org/project/evogbm/"><img src="https://img.shields.io/pypi/v/evogbm.svg?color=1B4F72" alt="PyPI"></a>
  <a href="https://pypi.org/project/evogbm/"><img src="https://img.shields.io/pypi/pyversions/evogbm.svg" alt="Python sürümleri"></a>
  <a href="https://github.com/mustafacannacak-ux/EvoGBM/actions/workflows/ci.yml"><img src="https://github.com/mustafacannacak-ux/EvoGBM/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://evogbm.readthedocs.io/en/stable/"><img src="https://readthedocs.org/projects/evogbm/badge/?version=stable" alt="Dokümantasyon"></a>
  <a href="https://github.com/mustafacannacak-ux/EvoGBM/blob/main/LICENSE"><img src="https://img.shields.io/badge/lisans-MIT-117A65.svg" alt="Lisans: MIT"></a>
</p>

<p align="center">
  <a href="https://github.com/mustafacannacak-ux/EvoGBM/blob/main/README.md">English</a> | Türkçe | <a href="https://evogbm.readthedocs.io/en/stable/">Dokümantasyon</a>
</p>

EvoGBM, tablo verisi için yazılmış bir gradyan artırma (gradient boosting) kütüphanesidir. Ağaçlar tek bir değişkene göre bölmek yerine iki değişkenin ağırlıklı toplamını (`w1*x1 + w2*x2 >= t`) kullanabilir. Böylece sığ bir ağaç, eksene paralel basamaklar dizmeden eğik bir sınırı izleyebilir. Bölünmeleri küçük bir genetik algoritma arar; yaprak değerleri ise XGBoost'taki gibi gradyan ve Hessian'dan kapalı formda hesaplanır.

Tahminciler scikit-learn arayüzünü izler. `Pipeline`, `cross_val_score`, `GridSearchCV` ve `clone` ile sorunsuz çalışır.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/mustafacannacak-ux/EvoGBM/main/docs/assets/boundary-comparison-dark.svg">
    <img src="https://raw.githubusercontent.com/mustafacannacak-ux/EvoGBM/main/docs/assets/boundary-comparison-light.svg" alt="Karar sınırları: XGBoost için basamaklı, EvoGBM için eğik bir çizgi" width="720">
  </picture>
  <br>
  <em>Eğik bir sınıf sınırı: solda 4 derinlikli XGBoost, sağda 3 derinlikli EvoGBM.</em>
</p>

> **Durum:** beta. 1.0'a kadar API küçük sürümler arasında değişebilir. Geriye dönük uyumu bozan değişiklikler [CHANGELOG](https://github.com/mustafacannacak-ux/EvoGBM/blob/main/CHANGELOG.md) dosyasında yazılı.

## Kurulum

```bash
pip install evogbm
```

Python 3.10 veya üstü ve `scikit-learn>=1.6` gerekir. Kurulumdan sonraki ilk `fit()` Numba çekirdeklerini derlediği için birkaç saniye sürer. Sonuç diske kaydedilir, sonraki oturumlar bu kaydı kullanır.

## Hızlı başlangıç

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from evogbm import EvoGBMClassifier

X, y = load_breast_cancer(return_X_y=True)

clf = EvoGBMClassifier(n_estimators=30, learning_rate=0.1, random_state=42)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(clf, X, y, cv=cv, scoring="roc_auc")
print(f"AUC: {scores.mean():.4f} +/- {scores.std():.4f}")
# AUC: 0.9946 +/- 0.0041
```

`EvoGBMRegressor` aynı şekilde kullanılır. Ek ayar gerektirmeden desteklenenler:

- eksik değerler (`NaN`): her bölünme bu değerlerin hangi tarafa gideceğini kendisi öğrenir
- `cat_features=[...]` ile kategorik sütunlar (sıralı hedef istatistikleriyle)
- `sample_weight`, `eval_set` ile erken durdurma, DART (`booster="dart"`) ve GOSS (`goss=True`)
- `(grad, hess)` döndüren özel amaç fonksiyonları
- eğitilmiş sayısal bir modeli `to_c_code()` ile bağımlılıksız bir C dosyasına aktarma

## En çok işe yarayan parametreler

| Parametre | Varsayılan | Ne yapar |
| :--- | :---: | :--- |
| `n_estimators` | 30 | Artırma turu sayısı. |
| `learning_rate` | 0.15 | Her ağaca uygulanan küçültme katsayısı. |
| `max_nodes` | 15 | Ağaç başına düğüm sayısı (15 = derinlik 3, en fazla 8 yaprak). |
| `oblique` | `True` | İki değişkenli bölünmeye izin verir. `False` olursa klasik eksene paralel ağaç elde edilir. |
| `population_size` | 60 | Genetik aramada tur başına aday ağaç sayısı. |
| `generations` | 15 | Tur başına arama adımı. Eğitim süresi kabaca `population_size * generations` ile artar. |
| `lambda_reg`, `gamma` | 1.0, 0.05 | Yaprak değerleri için L2 cezası ve yaprak başına karmaşıklık cezası. |
| `random_state` | `None` | Tekrarlanabilir sonuç için sabitleyin. |

Tam liste [API referansında](https://evogbm.readthedocs.io/en/stable/api/estimators/).

## EvoGBM ne zaman uygun

Sayısal değişkenlerin birbiriyle ilişkili olduğu ya da sınıf sınırının çapraz uzandığı küçük ve orta ölçekli tablolar (kabaca 10 bin satıra kadar) için tasarlandı. Sığ ve küçük ağaçlar istediğinizde de uygundur. Küçük gruplarda tahmin hızlıdır: test makinemizde 300 satırda satır başına yaklaşık 0.35 µs, XGBoost'ta 0.71 µs. 100 bin satırda XGBoost daha hızlıdır. C dışa aktarımı da modeli başka bir yazılıma gömmeyi kolaylaştırır.

Şu durumlarda doğru araç değildir:

- Büyük tablolarda (50 bin+ satır) veya çok sınıflı (10+) problemlerde. Genetik arama, histogram tabanlı yöntemlerden çok daha yavaştır. 500 bin satırlık denemelerimizde LightGBM ve XGBoost ayrıca daha doğru sonuç verdi.
- Veri, sürekli yapısı olmayan, büyük ölçüde ayrık ve kural benzeri kategorilerden oluşuyorsa.
- Seyrek (`scipy.sparse`) girdi ya da GPU ile eğitim gerekiyorsa. EvoGBM yalnızca CPU'da çalışır.

Bu durumlarda LightGBM, XGBoost veya CatBoost daha iyi seçimdir.

## Benchmark

### Aynı ayarlarla, 30 ağaç

29 veri seti, 5 katlı çapraz doğrulama, her model için 30 ağaç, yalnızca CPU (AMD Ryzen 7 9700X). Değerler ortalama sıradır, düşük olan daha iyidir.

| Model | İkili AUC (15) | Çok sınıflı doğruluk (7) | Regresyon R² (7) | Medyan eğitim süresi / kat |
| :--- | :---: | :---: | :---: | :---: |
| **EvoGBM** | 2.20 | 1.79 | 1.86 | 0.058 s |
| LightGBM | 2.20 | 2.36 | 2.43 | 0.006 s |
| XGBoost | 3.07 | 2.64 | 2.43 | 0.009 s |
| CatBoost | 2.53 | 3.21 | 3.29 | 0.040 s |
| CART | 5.00 | 5.00 | 5.00 | 0.002 s |

EvoGBM, LightGBM, XGBoost ve CatBoost arasındaki farklar istatistiksel olarak anlamlı değil. Yani bu tablo bir üstünlük değil, benzer doğruluk gösteriyor. Eğitim daha uzun sürer: medyanda CatBoost'un yaklaşık 1.5, XGBoost'un 7, LightGBM'in 10 katı.

### Ayar araması ve erken durdurma ile

Aynı 29 veri seti, model ve kat başına 20 ayar, en fazla 1.000 ağaç. Karşılaştırma test kaybı (log-loss veya RMSE) üzerinden yapıldı ve kuralları ölçümden önce sabitlendi. İki veya üç değişkenin rastgele birleşimleriyle de bölünen [miter](https://github.com/misterekkk/miter) sonradan, aynı kurallarla eklendi.

| Kütüphane | EvoGBM'in kaybı daha düşük | Medyan değişim | Ortalama değişim | Holm p |
| :--- | :---: | :---: | :---: | :---: |
| LightGBM | 19 / 29 | -%1.9 | +%1.5 | 0.055 |
| XGBoost | 22 / 29 | -%1.8 | -%2.1 | 0.055 |
| CatBoost | 13 / 29 | +%0.3 | +%2.8 | 0.86 |
| miter | 8 / 29 | +%0.9 | +%10.4 | 0.12 |

EvoGBM'in kaybı, veri setlerinin çoğunda LightGBM ve XGBoost'tan düşük çıktı. miter'in kaybı ise 29 veri setinin 21'inde EvoGBM'den düşük. Düzeltme dört kütüphane üzerinden yapılınca bu farkların hiçbiri anlamlı değil. miter'siz ilk karşılaştırmada LightGBM ve XGBoost için p değeri 0.04 idi. Sonuçların sınırları şunlar:

- Tipik kazanç küçük. AUC, doğruluk ve R²'de LightGBM, XGBoost ve CatBoost ile anlamlı fark yok.
- Bütün değişkenleri kategorik olan Car Evaluation'da EvoGBM'in kaybı diğer kütüphanelerinkinin 5 ila 16 katı. Ortalama değişimleri yukarı çeken de bu.
- Ayar araması tek iş parçacığında kat başına medyan 72 saniye sürdü. Bu süre LightGBM'de 3, miter'de 8 saniye.
- Sonuçlar tek bir kat bölmesinden geliyor ve yukarıdaki tabloyla aynı veri setlerini kullanıyor.

Ayrıntılar [karşılaştırma raporunda](https://github.com/mustafacannacak-ux/EvoGBM/blob/main/benchmarks/tuned_comparison.md) ve [miter raporunda](https://github.com/mustafacannacak-ux/EvoGBM/blob/main/benchmarks/oblique_comparison.md).

### Tasarım tercihlerinin katkısı

İki değişkenli bölünmeler test kaybını 30 ağaçta 29 veri setinin 26'sında, erken durdurmayla 24'ünde düşürdü (medyan değişim -%2.6 ve -%1.3). Genetik arama, aynı sayıda değerlendirme yapan rastgele aramayı 30 ağaçta geçti (26 / 29). Erken durdurmayla fark bulunmadı (14 / 29). Yani varsayılan ayarlarla genetik arama asıl ağaç sayısı azken işe yarıyor. Raporlar: [30 ağaç](https://github.com/mustafacannacak-ux/EvoGBM/blob/main/benchmarks/search_ablation_results.md), [erken durdurma](https://github.com/mustafacannacak-ux/EvoGBM/blob/main/benchmarks/search_ablation_early_stopping.md).

### Her ağaç ne kadar iyi aranmalı?

Başka 47 tabloda, eğitilen her ağaç için değerlendirilen aday sayısını 56'dan 12.984'e kadar değiştirdik; varsayılan değer 816. Genetik arama varsayılanın 16 katı bütçeyle çok daha iyi tekil ağaçlar buldu ve medyan model 137 yerine 87 ağaçla yetindi. En fazla 30 ağaçta test kaybı %8.5 düştü. Erken durdurmayla düşüş yalnızca %2.5, düzeltmeden sonra anlamlı değil (p = 0.10) ve eğitim yaklaşık 12 kat uzun sürdü. Yani daha büyük bütçe, asıl ağaç sayısının az kalması gerektiğinde denemeye değer. Rapor: [arama bütçesi](https://github.com/mustafacannacak-ux/EvoGBM/blob/main/benchmarks/tree_search/results.md).

### Büyük tablolar

Yaklaşık 500 bin satırlık üç tabloda LightGBM ve XGBoost, EvoGBM'den daha doğru sonuç verdi ve 8 ila 40 kat daha hızlı eğitildi.

Bütün tablolar, ayar aramalı sonuçlar ve tekrar çalıştırma komutları [benchmark sayfasında](https://evogbm.readthedocs.io/en/stable/benchmarks/). Betikler ve ham sonuçlar [`benchmarks/`](https://github.com/mustafacannacak-ux/EvoGBM/tree/main/benchmarks) klasöründe.

## Geliştirme

```bash
git clone https://github.com/mustafacannacak-ux/EvoGBM.git
cd EvoGBM
pip install -e ".[dev]"
python -m pytest
```

Ayrıntılar [CONTRIBUTING.md](https://github.com/mustafacannacak-ux/EvoGBM/blob/main/CONTRIBUTING.md) dosyasında. Hata bildirimleri ve sorular için [issue](https://github.com/mustafacannacak-ux/EvoGBM/issues) açabilirsiniz.

## Atıf

EvoGBM'i akademik bir çalışmada kullandıysanız yazılımı kaynak gösterin (GitHub'daki "Cite this repository" düğmesi [CITATION.cff](https://github.com/mustafacannacak-ux/EvoGBM/blob/main/CITATION.cff) dosyasını okur):

```bibtex
@software{nacak_evogbm,
  author  = {Nacak, Mustafa Can and {\.I}{\c{c}}en, Duygu},
  title   = {{EvoGBM}: Evolutionary Oblique Gradient Boosting Machine},
  url     = {https://github.com/mustafacannacak-ux/EvoGBM},
  version = {0.2.0},
  year    = {2026}
}
```

EvoGBM, Hacettepe Üniversitesi İstatistik Bölümü'nde yürütülen bir lisansüstü çalışmanın parçası olarak geliştirildi.

## Lisans

[MIT](https://github.com/mustafacannacak-ux/EvoGBM/blob/main/LICENSE)
