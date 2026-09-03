# BÖLÜM 2: LİTERATÜR TARAMASI

## 2.1. Karar Ağaçları ve Açgözlü İndüksiyon (Decision Trees & Greedy Induction)
Karar ağaçları, açıklanabilirlikleri ve doğrusal olmayan ilişkileri modelleme yetenekleri nedeniyle makine öğrenmesinin temel algoritmalarından biridir (Breiman vd., 1984). Klasik karar ağacı algoritmaları (CART, ID3, C4.5), ağaç yapısını yukarıdan aşağıya (top-down) özyinelemeli ikili bölme (recursive binary splitting) yöntemiyle oluşturur.

Matematiksel olarak her düğümde, veriyi iki alt kümeye ayıran en uygun özellik $j$ ve eşik değeri $s$ aranır:
$$\arg\max_{j, s} \left[ L(\text{Kök}) - (L(\text{Sol}(j, s)) + L(\text{Sağ}(j, s))) \right]$$

Bu arama stratejisi **açgözlüdür (greedy)**. O anki düğüm için en iyi görünen ayrım yapılır, ancak bu ayrımın ilerleyen adımlarda global maliyet fonksiyonu üzerindeki etkisi değerlendirilemez. Bu nedenle standart karar ağaçları yerel minimumlara takılmaya son derece yatkındır.

## 2.2. Gradyan Güçlendirmeli Karar Ağaçları (Gradient Boosted Decision Trees - GBDT)
Ensemble (topluluk) öğrenmesi, birden çok zayıf öğreniciyi (weak learner) birleştirerek daha güçlü ve dayanıklı bir tahminci elde etme felsefesine dayanır. Freund ve Schapire (1997) tarafından önerilen AdaBoost, yanlış sınıflandırılan örneklerin ağırlıklarını artıran adaptif bir yeniden ağırlıklandırma mekanizması sunmuştur.

Friedman (2001), boosting konseptini fonksiyonel gradyan inişi (gradient descent in function space) olarak formüle ederek Gradient Boosting Machine (GBM) algoritmasını geliştirmiştir. $m$. adımdaki model tahmini:
$$F_m(x) = F_{m-1}(x) + \eta h_m(x)$$
şeklindedir. Burada $h_m(x)$, mevcut modelin kaybının negatif gradyanlarına uydurulan zayıf karar ağacıdır; $\eta$ ise öğrenme oranıdır (learning rate).

Chen ve Guestrin (2016) tarafından geliştirilen **XGBoost**, kayıp fonksiyonunun ikinci mertebe Taylor açılımını kullanarak optimizasyon sürecine Hessian ($h_i$) terimlerini eklemiş ve yaprak ağırlıklarını analitik olarak optimize eden düzenlileştirilmiş (regularized) bir nesnel fonksiyon tanımlamıştır. Bunu takiben Ke vd. (2017) **LightGBM** ile histogram tabanlı hızlı bölünme ve GOSS (Gradient-based One-Side Sampling) mekanizmalarını; Prokhorenkova vd. (2018) ise **CatBoost** ile hedef sızıntısını önleyen sıralı hedef kodlama (Ordered Target Encoding) yaklaşımlarını literatüre kazandırmıştır.

## 2.3. Genetik Algoritmalar ve Evrimsel Karar Ağaçları (Evolutionary Decision Trees)
Genetik Algoritmalar (GA), doğal seçilim ve evrim mekanizmalarından esinlenen stokastik küresel optimizasyon yöntemleridir (Holland, 1992). Barros vd. (2012) tarafından yapılan kapsamlı literatür taramasında, karar ağacı indüksiyonunda genetik programlamanın açgözlü algoritmalara kıyasla daha küçük ve daha yüksek doğruluklu ağaçlar üretebildiği gösterilmiştir.

Evrimsel karar ağacı yaklaşımlarında ağaçlar genetik birer kromozom olarak kodlanır:
* **Seçilim (Selection):** Başarımı (fitness) yüksek ağaçların sonraki nesillere aktarılması.
* **Çaprazlama (Crossover):** İki başarılı ağacın alt dallarının veya bölünme kurallarının takas edilmesi.
* **Mutasyon (Mutation):** Bölünme eşiklerinin rastgele kaydırılması, özellik indekslerinin değiştirilmesi veya yeni dalların eklenmesi.

Ancak literatürdeki mevcut evrimsel karar ağacı çalışmalarının iki temel kısıtı bulunmaktadır:
1. **Yüksek Hesaplama Zamanı:** Bütün bir popülasyonun her nesilde tüm veri kümesi üzerinde değerlendirilmesi CPU tabanlı sistemlerde saatler sürebilmektedir.
2. **Tekil Ağaç Odaklılık:** Çalışmaların ezici çoğunluğu tek bir nihai karar ağacı evrimleştirmeye odaklanmıştır; bu ağaçların ardışık bir gradyan güçlendirme (GBDT) mimarisi içerisinde zayıf öğrenici olarak kullanılması literatürde çok az incelenmiştir.

## 2.4. Literatürdeki Boşluk ve EvoBoost'un Yaklaşımı
Mevcut literatür incelendiğinde;
* GBDT algoritmaları son derece hızlı ve başarılıdır ancak hala açgözlü bölünme stratejisine bağımlıdır.
* Evrimsel karar ağaçları küresel arama kabiliyetine sahiptir ancak hesaplama açısından yavaştır ve boosting entegrasyonu zayıftır.

**EvoBoost**, modern GPU mimarisinin (CUDA) devasa paralelleştirme gücünü kullanarak evrimsel aramanın hesaplama engelini aşmakta ve her boosting adımında artık hatalara global ölçekte en iyi oturan zayıf karar ağacını genetik olarak üretmektedir.

---

## 2.5. Eğik (Oblique) Karar Ağaçları Literatürü ve Histogram Tabanlı GBDT Kısıtları

### 2.5.1. Tarihsel Gelişim: Breiman'dan Nature SPORF'a
Ağaç tabanlı modellerde eksenlere paralel bölünmelerin yetersizliği ilk olarak Breiman vd. (1984) tarafından dile getirilmiş ve CART-LC (Linear Combinations) önerilmiştir. Ancak arama uzayının sonsuz eğim kombinasyonları içermesi (NP-Hard karmaşıklık) nedeniyle, erken dönem tepe tırmanma (hill-climbing) algoritmaları yerel minimumlara takılmış ve pratik kullanımda yaygınlaşamamıştır.

Murthy vd. (1994) tarafından geliştirilen OC1 (Oblique Classifier 1), rastgele yön sarsıntılarıyla eğik hiper-düzlemleri optimize etmeye çalışmıştır. Cantú-Paz ve Kamath (2003), Genetik Algoritmaların sürekli ağırlık uzayında ($w \in \mathbb{R}^d$) mutasyon ve çaprazlama yoluyla en uygun eğik düzlemi bulmada klasik gradyan inişinden çok daha başarılı olduğunu göstermiştir. 

Topluluk (ensemble) düzeyinde ise Menze vd. (2011) ve yakın tarihte Tomita vd. (2020) tarafından *Nature Machine Intelligence* dergisinde yayınlanan SPORF (Sparse Projection Oblique Randomer Forests), rastgele eğik projeksiyonların Random Forest başarımını dramatik şekilde artırdığını kanıtlamıştır.

### 2.5.2. XGBoost ve LightGBM Neden Oblique Bölünme Yapamaz?
Modern GBDT kütüphanelerinin (XGBoost, LightGBM, CatBoost) yüksek hızının arkasındaki temel mekanizma **1 Boyutlu Histogram** yöntemidir. Özellik değerleri eğitim başında sayısal aralıklara (bins) bölünür ve her düğümde sadece bu önceden hesaplanmış tek boyutlu diziler taranır.

Bir düğüme $w_1 x_1 + w_2 x_2 \ge \theta$ şeklinde doğrusal bir kombinasyon eklendiğinde:
1. İki sürekli değişkenin sonsuz sayıdaki açı ($\arctan(w_2/w_1)$) kombinasyonu önceden hesaplanmış 1D histogramları işlevsiz hale getirir.
2. Açgözlü arama algoritmaları bu 2 boyutlu sürekli uzayda yön türevi alamadığı için kilitlenir.
3. Bu nedenle XGBoost ve LightGBM mimari gereği eksene paralel (univariate) bölünmelerle sınırlandırılmıştır.

EvoBoost, popülasyon tabanlı stokastik evrim mekanizması ve Structure of Arrays (SoA) GPU paralelliği sayesinde bu arama darboğazını aşmakta; literatürde ilk kez **Oblique Karar Ağacı İndüksiyonunu, analitik 2. mertebe Taylor açılımlı Gradient Boosting çatısı altında** birleştirmektedir.

