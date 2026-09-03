# BÖLÜM 6: SONUÇLAR VE GELECEK ÇALIŞMALAR

## 6.1. Elde Edilen Başarılar ve Kazanımlar
Bu bitirme projesi kapsamında; gradyan güçlendirmeli karar ağaçlarının (GBDT) temelini oluşturan açgözlü (greedy) bölünme yaklaşımının eksikliklerini gidermek amacıyla, genetik algoritma (GA) tabanlı küresel arama mekanizmasına sahip **EvoBoost** algoritması tasarlanmış, geliştirilmiş ve doğrulanmıştır.

Çalışmanın somut çıktıları şu şekilde özetlenebilir:
1. **Teorik Bütünlük:** Standart boosting fonksiyonel gradyan inişi omurgası ($F_m(x) = F_{m-1}(x) + \eta h_m(x)$) korunmuş, karar ağaçlarının dallanma ve yaprak yapısı evrimsel optimizasyon ile modellenmiştir.
2. **Hibrit Yaprak Çözümü:** Yaprak düğüm değerleri rastgele evrimsel aramayla değil; XGBoost tarzı 2. mertebe Taylor açılımı (Gradient $g$ ve Hessian $h$) kullanılarak analitik olarak kapalı formda çözülmüştür. Bu durum yakınsama hızını ve doğruluğu dramatik biçimde artırmıştır.
3. **Yüksek Başarımlı GPU/CPU Mimarisi:** Structure of Arrays (SoA) matris temsili ve Numba CUDA çekirdekleri sayesinde, genetik algoritmaların tarihsel hesaplama maliyeti engeli aşılmıştır. Sistemde GPU bulunmadığında otomatik olarak çok çekirdekli Numba CPU motoruna geçilerek kesintisiz çalışma sağlanmıştır.
4. **Endüstriyel Uyum:** Scikit-Learn arayüzü (`fit`, `predict`, `predict_proba`) ile tam uyumlu, kategorik değişkenleri otomatik hedef kodlamayla (Ordered Target Encoding) işleyebilen bir açık kaynak Python kütüphanesi ortaya konmuştur.

## 6.2. Algoritmanın Kısıtları
* **Eğitim Süresi:** Her boosting adımında bir popülasyonun nesiller boyu evrilmesi, saf C++ ile yazılmış ve sadece yerel histogram taraması yapan LightGBM'e kıyasla daha yüksek bir hesaplama süresi gerektirmektedir.
* **Bellek Tüketimi:** SoA matrislerinde binlerce ağacın düğüm bilgilerinin paralel tamponlarda tutulması, aşırı derin ağaçlarda ($N_{\text{nodes}} > 128$) GPU bellek sınırlarını zorlayabilmektedir.

## 6.3. Gelecek Çalışmalar (Future Work)
Projenin gelecekteki sürümleri ve olası genişletilmeleri için aşağıdaki yönler önerilmektedir:
1. **Eğik (Oblique) Düğüm Mutasyonları:** Düğümlerde tek bir eksene paralel özellik ($x_j < s$) yerine birden fazla özelliğin doğrusal kombinasyonunun ($w_1 x_1 + w_2 x_2 < s$) genetik olarak evrimleştirilmesi.
2. **Çoklu Sınıflandırma (Multiclass):** Softmax kaybı ve tek-karşı-hepsi (One-vs-Rest) mekanizmalarının entegrasyonu ile 2'den fazla sınıfa sahip problemlerin desteklenmesi.
3. **Dağıtık GPU Eğitimi:** Çoklu GPU (Multi-GPU CUDA Streams / NCCL) desteği ile yüzbinlerce satırlık büyük veri kümelerine ölçeklenme.
