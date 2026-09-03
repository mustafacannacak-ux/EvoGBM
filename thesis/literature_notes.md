# Literatür İnceleme Notları ve Analiz Matrisi
**Proje:** EvoBoost (Genetik Algoritma Destekli Gradyan Güçlendirme)  
**Tarih:** 2026  

---

## 1. Temel Makalelerin İncelenmesi

### 1.1. Friedman (2001) - Greedy Function Approximation: A Gradient Boosting Machine
* **Ana Fikir:** Boosting algoritmasını fonksiyon uzayında gradyan inişi (gradient descent) olarak formüle etmiştir. Her iterasyonda yeni bir zayıf öğrenici (karar ağacı), mevcut modelin negatif gradyanlarına (artık hatalara) fit edilir.
* **Kısıtlar & Açıklar:** Friedman'ın yaklaşımı açgözlü (greedy) bölünme kullanır. Her düğümde sadece o anki bölünme kriterini (örneğin MSE azalması) maksimize eden tek bir özellik ve eşik seçilir. Bu durum yerel minimumlara (local optima) takılmaya müsaittir; değişkenler arası karmaşık veya çapraz etkileşimler gözden kaçabilir.
* **EvoBoost'un Konumu:** EvoBoost, Friedman'ın matematiksel omurgasını ($F_m(x) = F_{m-1}(x) + \eta h_m(x)$) korur; ancak $h_m(x)$ zayıf öğrenicisini açgözlü CART ile değil, global arama yapan Genetik Algoritma ile inşa eder.

---

### 1.2. Chen & Guestrin (2016) - XGBoost: A Scalable Tree Boosting System
* **Ana Fikir:** 2. mertebe Taylor açılımı (Gradient $g_i$ ve Hessian $h_i$) kullanarak yaprak ağırlıklarını analitik olarak optimize eden regularized loss yapısı ($L_0$ ve $L_2$ cezaları). Seyrek veri işleme ve paralelleştirme.
* **Analitik Yaprak Ağırlığı Formülü:**
  $$w_j^* = -\frac{\sum_{i \in I_j} g_i}{\sum_{i \in I_j} h_i + \lambda}$$
* **Kısıtlar & Açıklar:** XGBoost ne kadar hızlı ve optimize olsa da hala eksene paralel (axis-aligned) açgözlü ağaç büyütme mantığına dayanır. Aşırı parametre hassasiyeti vardır ve non-convex çok modlu yüzeylerde optimum altı ağaçlar üretebilir.
* **EvoBoost'un Entegrasyonu:** EvoBoost, XGBoost'un bu dahiyane analitik yaprak ağırlığı formülünü doğrudan benimser. Böylece Genetik Algoritma yaprak ağırlıklarını rastgele aramakla zaman kaybetmez; GA sadece ağacın bölünme yapısını (feature ve threshold) optimize eder, yaprak değerleri analitik olarak doğrudan türetilir.

---

### 1.3. Barros vd. (2012) - A Survey of Genetic Programming for Decision Tree Induction
* **Ana Fikir:** Karar ağaçlarının evrimsel algoritmalar ve genetik programlama ile inşa edilmesine dair en kapsamlı literatür derlemesidir.
* **Bulgular:**
  * Bireysel karar ağaçlarını genetik yöntemlerle üretmek, CART ve C4.5'e kıyasla daha dengeli ve genelleme yeteneği yüksek ağaçlar üretir.
  * En büyük iki darboğaz: **Aşırı hesaplama maliyeti ( computational time )** ve **karmaşık ağaç yapıları (bloat)**.
* **EvoBoost'un Çözümü:**
  * Hesaplama maliyeti darboğazı: **Numba CUDA** ile GPU'da matris tabanlı (SoA - Structure of Arrays) paralel değerlendirme yapılarak çözülür.
  * Bloat problemi: Ağaç derinliğini ve yaprak sayısını kısıtlayan $L_0$ karmaşıklık cezası ile kontrol altında tutulur.

---

### 1.4. Del Jesus vd. (2004) - Evolutionary Boosting Algorithm for Learning Classification Rules
* **Ana Fikir:** AdaBoost çatısı altında her adımda kural tabanlı zayıf hipotezleri genetik algoritma ile üretmiştir.
* **Kısıtlar:** Gradyan tabanlı sürekli kayıp fonksiyonlarını ve modern karar ağaçlarını desteklemez; bulanık (fuzzy) kurallar üzerinde sınırlı kalmıştır.
* **EvoBoost'un Farkı:** EvoBoost modern GBDT formatında, diferansiyellenebilir tüm kayıp fonksiyonlarında çalışabilen genel amaçlı bir makine öğrenmesi kütüphanesidir.

---

### 1.5. Murthy vd. (1994) - System for Induction of Oblique Decision Trees
* **Ana Fikir:** Karar ağaçlarında eksene paralel ($x_i < c$) splitler yerine doğrusal kombinasyonlu eğik ($w_1 x_1 + w_2 x_2 < c$) splitlerin gerekliliğini ortaya koymuştur.
* **Önemi:** Standart CART'ın basamak basamak yüzlerce düğümle yakaladığı doğrusal olmayan sınırları, tek bir eğik bölünme ile kusursuzca ayırabilir.
* **EvoBoost ile Bağı:** Genetik algoritma, bu $w$ ağırlıklarını sürekli uzayda mutasyonla optimize etmek için doğal bir araçtır.

---

## 2. Karşılaştırma Matrisi

| Algoritma | Arama Stratejisi | Bölünme Tipi | Yaprak Optimizasyonu | GPU Hızlandırma |
| :--- | :--- | :--- | :--- | :--- |
| **CART / C4.5** | Açgözlü (Greedy) | Eksene Paralel | Örneklem Ortalaması / Mod | Yok (CPU) |
| **XGBoost** | Açgözlü (Histogram / Exact) | Eksene Paralel | 2. Mertebe Analitik ($w^*$) | CUDA (Histogram) |
| **LightGBM** | Açgözlü (GOSS + EFB) | Eksene Paralel | 2. Mertebe Analitik ($w^*$) | OpenCL / CUDA |
| **Standart GP-Tree**| Evrimsel (Global Arama) | Eksene Paralel / Eğik | Evrimsel / Heuristic | Genelde Yok (Yavaş) |
| **EvoBoost (Bu Çalışma)**| **Evrimsel (GA) + Sıralı Boosting** | **Eksene Paralel & Eğik** | **2. Mertebe Analitik ($w^*$)** | **Numba CUDA (SoA Batched)** |
