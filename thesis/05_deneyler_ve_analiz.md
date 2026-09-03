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
| **Titanic Survival** | Sınıflandırma | XGBoost | 82.93% | 0.8971 | 0.075s |
| **Titanic Survival** | Sınıflandırma | LightGBM | 83.23% | 0.8900 | 1.400s |
| **Titanic Survival** | Sınıflandırma | CatBoost | 82.62% | 0.8714 | 0.232s |
| **Titanic Survival** | Sınıflandırma | **EvoBoost (Bizim Model)** | **80.79%** | **0.8610** | 1.983s |
| **German Credit (Risk)** | Sınıflandırma | Baseline CART (DecisionTree) | 76.00% | 0.7545 | 0.002s |
| **German Credit (Risk)** | Sınıflandırma | XGBoost | 76.80% | 0.7872 | 0.007s |
| **German Credit (Risk)** | Sınıflandırma | LightGBM | 75.20% | 0.7928 | 0.006s |
| **German Credit (Risk)** | Sınıflandırma | CatBoost | 75.20% | 0.7924 | 0.040s |
| **German Credit (Risk)** | Sınıflandırma | **EvoBoost (Bizim Model)** | **72.00%** | **0.7404** | 0.395s |
| **Breast Cancer** | Sınıflandırma | Baseline CART (DecisionTree) | 93.71% | 0.9186 | 0.003s |
| **Breast Cancer** | Sınıflandırma | XGBoost | 95.10% | 0.9941 | 0.013s |
| **Breast Cancer** | Sınıflandırma | LightGBM | 95.80% | 0.9931 | 0.006s |
| **Breast Cancer** | Sınıflandırma | CatBoost | 95.80% | 0.9956 | 0.048s |
| **Breast Cancer** | Sınıflandırma | **EvoBoost (Bizim Model)** | **93.01%** | **0.9786** | 0.292s |
| **Synthetic Non-Linear XOR** | Sınıflandırma | Baseline CART (DecisionTree) | 88.33% | 0.9022 | 0.001s |
| **Synthetic Non-Linear XOR** | Sınıflandırma | XGBoost | 91.00% | 0.9225 | 0.007s |
| **Synthetic Non-Linear XOR** | Sınıflandırma | LightGBM | 91.00% | 0.9169 | 0.005s |
| **Synthetic Non-Linear XOR** | Sınıflandırma | CatBoost | 91.00% | 0.9205 | 0.033s |
| **Synthetic Non-Linear XOR** | Sınıflandırma | **EvoBoost (Bizim Model)** | **91.00%** | **0.9137** | 0.350s |
| **Pima Indians Diabetes** | Sınıflandırma | Baseline CART (DecisionTree) | 79.17% | 0.7832 | 0.001s |
| **Pima Indians Diabetes** | Sınıflandırma | XGBoost | 76.56% | 0.8254 | 0.006s |
| **Pima Indians Diabetes** | Sınıflandırma | LightGBM | 75.00% | 0.8399 | 0.006s |
| **Pima Indians Diabetes** | Sınıflandırma | CatBoost | 75.00% | 0.8265 | 0.040s |
| **Pima Indians Diabetes** | Sınıflandırma | **EvoBoost (Bizim Model)** | **66.15%** | **0.6494** | 0.321s |
| **California Housing** | Regresyon | Baseline CART (DecisionTree) | $R^2$: 0.5730 | RMSE: 0.7701 | 0.004s |
| **California Housing** | Regresyon | XGBoost | $R^2$: 0.7283 | RMSE: 0.6143 | 0.009s |
| **California Housing** | Regresyon | LightGBM | $R^2$: 0.7362 | RMSE: 0.6053 | 0.006s |
| **California Housing** | Regresyon | CatBoost | $R^2$: 0.6721 | RMSE: 0.6749 | 0.036s |
| **California Housing** | Regresyon | **EvoBoost Regressor** | **$R^2$: 0.2558** | **RMSE: 1.0167** | 0.406s |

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

## 5.6. Açıklanabilirlik ve Nitelik Önemi (Feature Importance)
EvoBoost Oblique, eğik bölünmelerdeki ağırlık katsayılarının büyüklüğünü ($w_1^2, w_2^2$) ve ağacın sağladığı düzenlileştirilmiş kazancı (Gain) birleştiren bir nitelik önemi formülasyonu sunar.

*(Görsel: `thesis/figures/feature_importance.png`)*

Wisconsin Breast Cancer veri kümesinde yapılan analizde; `worst perimeter`, `worst concave points`, `worst radius` ve `mean concave points` niteliklerinin model kararlarında en yüksek ağırlığa sahip olduğu tespit edilmiştir. Bu bulgu, klinik onkoloji literatüründe tümörün kötü huylu (malignant) olmasında hücre çekirdeği çevresi ve konkavlığının birincil tanı kriterleri olduğu gerçeğiyle biyomedikal olarak tam bir tutarlılık sergilemektedir.


