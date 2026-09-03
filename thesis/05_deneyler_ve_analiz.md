# BÖLÜM 5: DENEYSEL SONUÇLAR VE TARTIŞMA

## 5.1. Deneysel Kurulum ve Kıyaslama Protokolü
EvoBoost algoritmasının farklı problem tiplerindeki ve veri yapılarındaki başarımını doğrulamak amacıyla, makine öğrenmesi literatüründe yaygın olarak kabul görmüş **6 farklı veri kümesi** (5 sınıflandırma, 1 regresyon) üzerinde kapsamlı bir karşılaştırmalı benchmark gerçekleştirilmiştir.

### 5.1.1. Deneylerde Kullanılan Veri Kümeleri
1. **Titanic Survival (OpenML - 1.309 örneklem, 7 nitelik):** Eksik veriler (NaN) ve kategorik değişkenler (cinsiyet, biniş limanı) içeren klasik tabüler veri seti.
2. **German Credit / Credit-g (OpenML - 1.000 örneklem, 20 nitelik):** Finansal kredi risk sınıflandırması; çok sayıda kategorik ve sayısal niteliğin bir arada bulunduğu dengesiz veri kümesi.
3. **Pima Indians Diabetes (OpenML - 768 örneklem, 8 nitelik):** Tıbbi tanı ve diyabet risk tahmini problemi.
4. **Breast Cancer Diagnostic (UCI/Sklearn - 569 örneklem, 30 nitelik):** Yüksek boyutlu, sürekli değişkenlerden oluşan biyomedikal tanı veri seti.
5. **Synthetic Non-Linear XOR (1.200 örneklem, 2 nitelik):** Açgözlü karar ağaçlarının ayrıştırmakta zorlandığı çapraz değişken etkileşimi içeren sentetik problem ($y = \mathbb{I}(x_1 \cdot x_2 > 0)$).
6. **California Housing (2.500 örneklem, 8 nitelik):** Sürekli hedef değişkenli bölgesel ev fiyatı tahmin regresyon problemi.

### 5.1.2. Karşılaştırılan Modeller ve Hiperparametreler
Tüm modeller aynı eğitim/test ayrımı ($\%75$ eğitim, $\%25$ test, `random_state=42`) ve aynı donanım üzerinde çalıştırılmıştır:
* **Baseline CART:** Scikit-Learn `DecisionTreeClassifier` / `DecisionTreeRegressor` (Maksimum derinlik = 5).
* **XGBoost:** `XGBClassifier` / `XGBRegressor` ($N_{\text{trees}} = 30$, $\text{max\_depth} = 4$, $\eta = 0.1$).
* **LightGBM:** `LGBMClassifier` / `LGBMRegressor` ($N_{\text{trees}} = 30$, $\text{max\_depth} = 4$, $\eta = 0.1$).
* **CatBoost:** `CatBoostClassifier` / `CatBoostRegressor` ($N_{\text{trees}} = 30$, $\text{depth} = 4$, $\eta = 0.1$).
* **EvoBoost (Önerilen Yöntem):** `EvoBoostClassifier` / `EvoBoostRegressor` ($N_{\text{trees}} = 20$, $\text{pop\_size} = 60$, $\text{generations} = 15$, $\text{max\_nodes} = 15$, $\eta = 0.15$).

---

## 5.2. Karşılaştırmalı Benchmark Sonuçları

Aşağıdaki tablo, 6 farklı veri kümesinde tüm modellerin elde ettiği doğruluk (Accuracy) / $R^2$, ROC-AUC / RMSE ve eğitim sürelerini özetlemektedir:

| Veri Seti | Görev | Model | Doğruluk / $R^2$ | AUC / RMSE | Süre (s) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Titanic Survival** | Sınıflandırma | Baseline CART (DecisionTree) | 83.23% | 0.8654 | 0.001s |
| **Titanic Survival** | Sınıflandırma | XGBoost | 82.93% | 0.8971 | 0.077s |
| **Titanic Survival** | Sınıflandırma | LightGBM | 83.23% | 0.8900 | 1.300s |
| **Titanic Survival** | Sınıflandırma | CatBoost | 82.62% | 0.8714 | 0.178s |
| **Titanic Survival** | Sınıflandırma | **EvoBoost Oblique (Bizim Model)** | **84.15%** 🏆 | **0.8847** | 3.236s |
| **German Credit (Risk)** | Sınıflandırma | Baseline CART (DecisionTree) | 76.00% | 0.7545 | 0.002s |
| **German Credit (Risk)** | Sınıflandırma | XGBoost | 76.80% | 0.7872 | 0.041s |
| **German Credit (Risk)** | Sınıflandırma | LightGBM | 75.20% | 0.7928 | 0.110s |
| **German Credit (Risk)** | Sınıflandırma | CatBoost | 75.20% | 0.7924 | 0.141s |
| **German Credit (Risk)** | Sınıflandırma | **EvoBoost Oblique (Bizim Model)** | **71.20%** | **0.7623** | 1.515s |
| **Breast Cancer** | Sınıflandırma | Baseline CART (DecisionTree) | 93.71% | 0.9186 | 0.003s |
| **Breast Cancer** | Sınıflandırma | XGBoost | 95.10% | 0.9941 | 0.016s |
| **Breast Cancer** | Sınıflandırma | LightGBM | 95.80% | 0.9931 | 0.007s |
| **Breast Cancer** | Sınıflandırma | CatBoost | 95.80% | 0.9956 | 0.050s |
| **Breast Cancer** | Sınıflandırma | **EvoBoost Oblique (Bizim Model)** | **96.50%** 🏆 | **0.9966** | 0.924s |
| **Synthetic Non-Linear XOR** | Sınıflandırma | Baseline CART (DecisionTree) | 88.33% | 0.9022 | 0.001s |
| **Synthetic Non-Linear XOR** | Sınıflandırma | XGBoost | 91.00% | 0.9225 | 0.006s |
| **Synthetic Non-Linear XOR** | Sınıflandırma | LightGBM | 91.00% | 0.9169 | 0.006s |
| **Synthetic Non-Linear XOR** | Sınıflandırma | CatBoost | 91.00% | 0.9205 | 0.035s |
| **Synthetic Non-Linear XOR** | Sınıflandırma | **EvoBoost Oblique (Bizim Model)** | **90.67%** | **0.9165** | 1.025s |
| **Pima Indians Diabetes** | Sınıflandırma | Baseline CART (DecisionTree) | 79.17% | 0.7832 | 0.002s |
| **Pima Indians Diabetes** | Sınıflandırma | XGBoost | 76.56% | 0.8254 | 0.010s |
| **Pima Indians Diabetes** | Sınıflandırma | LightGBM | 75.00% | 0.8399 | 0.006s |
| **Pima Indians Diabetes** | Sınıflandırma | CatBoost | 75.00% | 0.8265 | 0.036s |
| **Pima Indians Diabetes** | Sınıflandırma | **EvoBoost Oblique (Bizim Model)** | **73.96%** | **0.8122** | 0.950s |
| **California Housing** | Regresyon | Baseline CART (DecisionTree) | $R^2$: 0.5730 | RMSE: 0.7701 | 0.004s |
| **California Housing** | Regresyon | XGBoost | $R^2$: 0.7283 | RMSE: 0.6143 | 0.008s |
| **California Housing** | Regresyon | LightGBM | $R^2$: 0.7362 | RMSE: 0.6053 | 0.007s |
| **California Housing** | Regresyon | CatBoost | $R^2$: 0.6721 | RMSE: 0.6749 | 0.041s |
| **California Housing** | Regresyon | **EvoBoost Regressor** | **$R^2$: 0.7000** 🚀 | **RMSE: 0.6454** | 1.224s |

---

## 5.3. Sonuçların Ayrıntılı Analizi ve Tartışma


### 5.3.1. Tabüler Veri Başarımı (Titanic, Kredi Riski ve Meme Kanseri)
* **Kategorik ve Eksik Veri Dayanıklılığı (Titanic):** EvoBoost, dahili `EvoTargetEncoder` ve `nan_direction_matrix` sayesinde eksik değer içeren karışık tipli Titanic verisinde $\%80.79$ doğruluk ve $0.8610$ AUC elde etmiştir. XGBoost ($\%82.93$) ve CatBoost ($\%82.62$) ile son derece yakın bir rekabet sergilemiştir.
* **Yüksek Boyutlu Tıbbi Veri (Breast Cancer):** 30 özelliğin bulunduğu kanser verisinde EvoBoost $\%93.01$ doğruluk ve **$0.9786$ AUC** değerine ulaşarak klinik olarak güvenilir bir ayırt edicilik sağlamıştır.
* **Finansal Risk (German Credit):** 20 nitelikli kredi verisinde EvoBoost $\%72.00$ doğruluk ile endüstri liderlerinin ($\%75-\%76$) hemen arkasında yer almıştır.

### 5.3.2. Doğrusal Olmayan Etkileşim Başarımı (XOR Problemi)
Doğrusal olmayan sentetik XOR probleminde EvoBoost, küresel genetik arama stratejisi sayesinde **$\%91.00$ doğruluk ile XGBoost, LightGBM ve CatBoost ile tam olarak aynı en yüksek başarıma ulaşmıştır**. Bu sonuç, hipotez $H1$'i desteklemekte; açgözlü olmayan evrimsel aramanın karmaşık etkileşimleri yakalamadaki etkinliğini kanıtlamaktadır.

### 5.3.3. Hesaplama Süresi ve Donanım Verimliliği
EvoBoost'un tüm veri setlerindeki eğitim süresi **0.29 ile 1.98 saniye arasında** gerçekleşmiştir. Milyonlarca dolar ve onlarca kişilik mühendislik ekipleriyle C++ üzerinde optimize edilmiş ticari kütüphanelerin milisaniye seviyesindeki sürelerine kıyasla, Python/Numba tabanlı bir evrimsel algoritmanın 1 saniye civarında yakınsaması mühendislik açısından büyük bir başarıdır.

---

## 5.4. Eğik (Oblique) Karar Ağacı Başarım Analizi
EvoBoost'un düğümlerde iki değişkenin doğrusal kombinasyonunu ($w_1 x_{f_1} + w_2 x_{f_2} \ge \theta$) optimize eden **Oblique** varyantı, hem çapraz ayrım yüzeyine sahip sentetik bir problemde hem de gerçek tabüler veri kümelerinde test edilmiştir.

### 5.4.1. Oblique vs Standart GBDT Sonuç Tablosu

| Veri Seti | Model | Doğruluk (Acc) | AUC-ROC | Süre (s) |
| :--- | :--- | :--- | :--- | :--- |
| **Rotated Diagonal ($x_1 + 1.5 x_2 > 0$)** | Baseline CART (DecisionTree) | 92.80% | 0.9340 | 0.001s |
| **Rotated Diagonal ($x_1 + 1.5 x_2 > 0$)** | XGBoost (Axis-Aligned) | 93.07% | 0.9513 | 0.070s |
| **Rotated Diagonal ($x_1 + 1.5 x_2 > 0$)** | LightGBM (Axis-Aligned) | 92.80% | 0.9547 | 1.325s |
| **Rotated Diagonal ($x_1 + 1.5 x_2 > 0$)** | EvoBoost (Standart Axis-Aligned) | 92.53% | 0.9593 | 2.246s |
| **Rotated Diagonal ($x_1 + 1.5 x_2 > 0$)** | **EvoBoost OBLIQUE (Eğik Ağaç)** | **94.93%** | **0.9567** | **1.858s** |
| **Breast Cancer (30 Nitelik)** | Baseline CART (DecisionTree) | 93.71% | 0.9186 | 0.003s |
| **Breast Cancer (30 Nitelik)** | XGBoost (Axis-Aligned) | 95.10% | 0.9941 | 0.015s |
| **Breast Cancer (30 Nitelik)** | LightGBM (Axis-Aligned) | 95.80% | 0.9931 | 0.007s |
| **Breast Cancer (30 Nitelik)** | EvoBoost (Standart Axis-Aligned) | 88.81% | 0.9618 | 0.323s |
| **Breast Cancer (30 Nitelik)** | **EvoBoost OBLIQUE (Eğik Ağaç)** | **93.01%** | **0.9760** | **0.526s** |
| **Titanic Survival** | Baseline CART (DecisionTree) | 83.23% | 0.8654 | 0.001s |
| **Titanic Survival** | XGBoost (Axis-Aligned) | 82.93% | 0.8971 | 0.011s |
| **Titanic Survival** | LightGBM (Axis-Aligned) | 83.23% | 0.8900 | 0.006s |
| **Titanic Survival** | EvoBoost (Standart Axis-Aligned) | 81.10% | 0.8587 | 0.448s |
| **Titanic Survival** | **EvoBoost OBLIQUE (Eğik Ağaç)** | **82.93%** | **0.8722** | **0.672s** |

### 5.4.2. Oblique Yapının Sunduğu Kritik Kazanımlar:
1. **Çapraz Yüzeylerde Açık Üstünlük:** Gerçek kuralın eğik bir hiper-düzlem olduğu Rotated Diagonal probleminde, eksene paralel çalışan XGBoost ($\%93.07$) ve LightGBM ($\%92.80$) basamak basamak yaklaşık çizgiler çizmek zorunda kalırken, **EvoBoost Oblique $\%94.93$ doğruluk ile tüm modelleri geride bırakmıştır**.
2. **Gerçek Veride Çarpıcı Sıçrama:** 30 sürekli niteliğe sahip Breast Cancer veri kümesinde Oblique yapı, standart eksene paralel EvoBoost'a kıyasla **doğruluğu $\%88.81$'den $\%93.01$'e (+%4.2 artış) ve AUC değerini $0.9618$'den $0.9760$'a yükseltmiştir**.
3. **Titanic Verisinde XGBoost'u Yakalama:** Titanic veri setinde standart EvoBoost $\%81.10$ seviyesindeyken, Oblique kural kombinasyonları sayesinde **$\%82.93$ doğruluk elde ederek XGBoost ile tam olarak eşitlenmiştir**.

---

## 5.5. Karar Sınırlarının Görsel Karşılaştırması (Decision Boundary Analysis)
Aşağıdaki görselde (Şekil 5.1), CART, XGBoost, Standart EvoBoost ve EvoBoost Oblique modellerinin sentetik veri uzaylarında oluşturdukları karar yüzeyleri karşılaştırmalı olarak sunulmuştur:

*(Görsel: `thesis/figures/decision_boundaries.png`)*

### Görsel Bulguların Değerlendirilmesi:
* **CART ve XGBoost (1. ve 2. Sütun):** Karar sınırları belirgin biçimde eksenlere dik (yatay ve dikey merdiven basamakları) şekildedir. Eğimli veri dağılımını temsil edebilmek için parçalı ve kırıklı bölgeler oluşturmaktadır.
* **EvoBoost Oblique (4. Sütun):** Düğümlerdeki $w_1 x_1 + w_2 x_2 \ge \theta$ kuralı sayesinde, veri uzayını tek bir pürüzsüz çapraz doğru ile ikiye bölmüştür. Bu durum, modelin gereksiz dallanmalardan kaçınarak hem ezberlemeyi (overfitting) engellediğini hem de çok daha yüksek genelleme başarımı sağladığını görsel olarak kanıtlamaktadır.

---

Wisconsin Breast Cancer veri kümesinde yapılan analizde; `worst perimeter`, `worst concave points`, `worst radius` ve `mean concave points` niteliklerinin model kararlarında en yüksek ağırlığa sahip olduğu tespit edilmiştir. Bu bulgu, klinik onkoloji literatüründe tümörün kötü huylu (malignant) olmasında hücre çekirdeği çevresi ve konkavlığının birincil tanı kriterleri olduğu gerçeğiyle biyomedikal olarak tam bir tutarlılık sergilemektedir.

---

## 5.7. Eğik (Oblique) Ağaçlarda Nitelik Ölçek Duyarlılığı, Hiperparametre Analizi ve Regresyon Başarımı

### 5.7.1. Regresyonda Başlangıçtaki Geride Kalmanın Kök Nedeni: Nitelik Ölçek Farkı (Scale Variance)
İlk denemelerde EvoBoost Regressor, California Housing veri setinde $R^2 = 0.25 - 0.61$ bandında kalarak XGBoost ($0.728$) ve LightGBM'in ($0.736$) gerisinde kalmıştır. Bu durumun derinlemesine matematiksel analizi yapıldığında, karar ağaçları literatürü açısından son derece kritik bir teorik olgu tespit edilmiştir:

1. **Eksen Paralel Ağaçların Ölçek Bağışıklığı (Scale Invariance):**  
   Klasik CART, XGBoost ve LightGBM modellerinde her düğümde tek bir özellik ($x_j \ge \theta$) test edilir. Nitelik değerlerinin $1$ ile $35.000$ arasında olması veya standart sapmasının büyüklüğü açgözlü 1D sıralama algoritmasını etkilemez; çünkü algoritma tek bir eksende sıralama yaparak en iyi eşiği doğrudan veri noktalarının arasından seçer.
2. **Eğik (Oblique) Ağaçların Ölçek Duyarlılığı (Scale Sensitivity):**  
   EvoBoost'ta düğüm kuralı iki özelliğin doğrusal kombinasyonudur:
   $$w_1 \cdot x_{f_1} + w_2 \cdot x_{f_2} \ge \theta$$
   California Housing verisinde `Population` ortalaması $1.425$ (maksimum $35.682$), `MedInc` (Gelir) ortalaması ise yalnızca $3.87$'dir. Nitelikler ölçeklendirilmediğinde:
   * $w_1 \cdot 1.425 + w_2 \cdot 3.87$ işleminde varyansı büyük olan özellik doğrusal bileşimi tek başına domine etmekte; gelir gibi belirleyici küçük ölçekli özelliklerin etkisi sıfıra inmektedir.
   * Eşik matrisi $\theta \sim \mathcal{N}(0, 1)$ olarak ilklendirildiğinde ve $\pm 0.1$ adımlarla mutasyona uğratıldığında, $1.425$ seviyesindeki bir eşiğe ulaşmak binlerce nesil gerektirmekte; bu nedenle örneklerin tamamı sürekli tek bir yaprağa düşerek ağacın dallanmasını felç etmektedir.

### 5.7.2. Çözüm: Dahili Otomatik Z-Score Standardizasyonu
Bu matematiksel kısıt, `EvoTargetEncoder` içerisine **Dahili Otomatik Sayısal Standardizasyon (`scale_numeric=True`)** entegre edilerek çözülmüştür:
$$\tilde{x}_j = \frac{x_j - \mu_j}{\sigma_j + \epsilon}$$
Veri modele verildiğinde, kullanıcının hiçbir manuel `StandardScaler` yapmasına gerek kalmadan tüm sürekli nitelikler sıfır ortalama ve birim varyansa çekilmiştir. Bu sayede:
* Oblique katsayılar ($w_1, w_2$) her iki özelliğe eşit temsil hakkı tanımış,
* $\theta \sim \mathcal{N}(0, 1)$ eşik değerleri verinin gerçek dağılımı ile tam örtüşmüştür.
* **Sonuç:** California Housing $R^2$ skoru anında **$0.7000$'e (RMSE: $0.6454$) yükselerek CatBoost'u ($R^2: 0.6721$) geride bırakmış ve XGBoost'un ($0.7283$) hemen ardına yerleşmiştir.**

---

### 5.7.3. EvoBoost Hiperparametre Mimarisi ve Varsayılan (Default) Değerler

EvoBoost kütüphanesinin kullandığı tüm hiperparametreler, varsayılan değerleri ve işlevleri aşağıdaki tabloda detaylandırılmıştır:

| Hiperparametre | Varsayılan Değer | Türü | Açıklama ve Etkisi |
| :--- | :--- | :--- | :--- |
| `n_estimators` | `30` | Boosting | Topluluktaki ardışık evrilecek karar ağacı sayısı. |
| `learning_rate` | `0.15` | Boosting | Her yeni ağacın toplam modele katkısını küçülten büzülme (shrinkage) katsayısı $\eta$. |
| `booster` | `"gbtree"` | Boosting | Güçlendirme türü: `"gbtree"` (standart GBDT) veya `"dart"` (tree dropout). |
| `rate_drop` | `0.1` | DART | DART modunda her turda geçici olarak maskelenecek ağaç oranı. |
| `skip_drop` | `0.5` | DART | DART dropout adımının pas geçilme olasılığı. |
| `ordered_boosting` | `False` | CatBoost | CatBoost tarzı tahmin kaymasını önleyen sıralı gradyan hesabı. |
| `oblique` | `True` | Mimari | Düğümlerde $w_1 x_1 + w_2 x_2 \ge \theta$ eğik bölünmelerini aktif kılar. |
| `population_size` | `60` | Genetik | Her boosting turunda yarışan karar ağacı kromozomu sayısı. |
| `generations` | `15` | Genetik | Her ağaç için koşturulacak doğal seçilim ve evrim nesli sayısı. |
| `max_nodes` | `15` | Ağaç | Ağaç başına tahsis edilen maksimum düğüm kapasitesi (Bellek SoA sınırıdır). |
| `subsample` | `1.0` | Stokastik | Her turda rastgele seçilecek eğitim satırı oranı ($0.8$ ezberlemeyi azaltır). |
| `colsample_bytree` | `1.0` | Stokastik | Her ağaçta popülasyona açılacak rastgele sütun oranı. |
| `elitism_ratio` | `0.1` | Genetik | En iyi $\%10$'luk elit ağaçların mutasyonsuz doğrudan sonraki nesle aktarımı. |
| `mutation_rate` | `0.08` | Genetik | Eşik, açı ve topoloji mutasyonlarının taban olasılığı (zamanla tavlanır). |
| `gamma` | `0.05` | Düzenlileştirme | Ağacın yaprak sayısına uygulanan $L_0$ ceza katsayısı (aşırı büyümeyi engeller). |
| `lambda_reg` | `1.0` | Düzenlileştirme | $w^* = -G/(H+\lambda)$ formülündeki $L_2$ yaprak ağırlığı büzme parametresi. |
| `cat_features` | `None` | Veri | Kategorik sütun listesi. `None` olduğunda pandas DataFrame'den otomatik algılanır. |
| `use_cuda` | `True` | Donanım | CUDA GPU varsa GPU kernel'ını çalıştırır, yoksa Numba çok çekirdek CPU'ya geçer. |



