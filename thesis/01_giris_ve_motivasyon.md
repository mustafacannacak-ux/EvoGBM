# BÖLÜM 1: GİRİŞ VE MOTİVASYON

## 1.1. Problem Tanımı
Tabüler (yapılandırılmış) veri kümeleri üzerinde makine öğrenmesi uygulamalarında, Gradyan Güçlendirmeli Karar Ağaçları (Gradient Boosted Decision Trees - GBDT) günümüzün en yaygın ve başarılı model ailesidir. XGBoost, LightGBM ve CatBoost gibi modern kütüphaneler, Kaggle yarışmalarından endüstriyel finans ve sağlık sistemlerine kadar geniş bir yelpazede yüksek başarımla kullanılmaktadır.

Ancak bu popüler kütüphanelerin temel yapı taşı olan karar ağaçları (CART), **açgözlü (greedy)** bir yaklaşımla inşa edilir. Açgözlü arama stratejisi:
1. Her düğümde sadece o anki bölünme kriterini en çok iyileştiren tek bir özelliği ve eşik değerini seçer.
2. Ağacın daha derin katmanlarında ortaya çıkabilecek daha üstün kombinasyonları öngöremez (yerel optimum tuzağı).
3. Özellikler arasındaki karmaşık, doğrusal olmayan veya karşılıklı etkileşimleri (örneğin XOR tipi yapılar) yakalamakta zorlanır ve bunun sonucunda aşırı derin, genelleme kabiliyeti düşük ağaçlar üretir.

Öte yandan, **Genetik Algoritmalar (GA)** gibi popülasyon tabanlı evrimsel arama yöntemleri, arama uzayını küresel (global) ölçekte tarayarak yerel minimumlardan kaçma yeteneğine sahiptir. Fakat genetik algoritmalarla tekil karar ağaçları eğitmek hem hesaplama açısından son derece maliyetlidir hem de tek başına modern boosting modellerinin sunduğu yüksek tahmin başarısına ulaşamamaktadır.

## 1.2. Tezin Amacı
Bu tezin temel amacı; gradyan güçlendirmenin (Gradient Boosting) **toplamsal hata düzeltme gücü** ile genetik algoritmaların **küresel arama yeteneğini** bir araya getiren, grafik işlem birimi (GPU) hızlandırmalı yenilikçi bir makine öğrenmesi algoritması olan **EvoBoost**'u tasarlamak, geliştirmek ve başarımını deneysel olarak doğrulamaktır.

## 1.3. Araştırma Soruları ve Hipotezler
Bu çalışma kapsamında aşağıdaki temel sorulara yanıt aranmaktadır:
* **H1:** Açgözlü CART bölünmesi yerine evrimsel arama (GA) ile oluşturulan zayıf öğreniciler, tabüler verilerdeki karmaşık değişken etkileşimlerini daha sığ ağaçlarla yakalayabilir mi?
* **H2:** Genetik algoritmaların en büyük handikabı olan hesaplama süresi, Structure of Arrays (SoA) matris mimarisi ve CUDA çekirdekleri aracılığıyla endüstriyel seviyede kabul edilebilir sürelere indirilebilir mi?
* **H3:** Ağaç yapısını GA ile ararken, yaprak ağırlıklarını 2. mertebe gradyanlar (Newton-Raphson adımı) ile analitik olarak hesaplamak yakınsama hızını ve doğruluğu nasıl etkiler?

## 1.4. Özgün Değer ve Temel Katkılar
Bu çalışmanın literatüre ve uygulamaya sunduğu başlıca katkılar şunlardır:
1. **Sıralı Evrimsel Gradyan Güçlendirme Mimarisi (Sequential EvoBoost):** Her boosting iterasyonunda, artık hataları (gradyanları) minimize eden karar ağacı genetik operatörler (çaprazlama, mutasyon, elitizm) ile evrimleştirilir.
2. **Hibrit Yaprak Optimizasyonu:** GA sürekli sayısal yaprak değerlerini aramakla zaman kaybetmez; ağaç yapısı GA tarafından belirlenirken yaprak değerleri doğrudan analitik türevlerle kapalı formda hesaplanır.
3. **GPU-Hızlandırmalı SoA Matris Altyapısı:** Ağaç popülasyonları nesne yönelimli hiyerarşik yapılar yerine düzleştirilmiş matrisler (Structure of Arrays) olarak saklanır. Numba CUDA çekirdekleri ile binlerce ağacın tüm veri kümesi üzerindeki tahminleri GPU paralel iş parçacıklarında mikro-saniyeler mertebesinde koşturulur.
4. **Scikit-Learn Uyumlu Açık Kaynak Kütüphane:** Geliştirilen algoritma `fit`, `predict`, `predict_proba` gibi standart arayüzlere tam uyumlu bir Python paketi haline getirilmiştir.
