# BÖLÜM 3: YÖNTEM VE MATEMATİKSEL MODEL

## 3.1. Genel Mimari Bakış
EvoBoost, gradyan güçlendirmeli karar ağaçları (GBDT) ile genetik algoritmaların (GA) kuramsal birleşimine dayanan hibrit bir ensemble modelidir. Algoritmanın çalışma prensibi; açgözlü (greedy) CART bölünmesi yerine, her iterasyonda kayıp fonksiyonunun artık gradyanlarını en çok düşüren karar ağacını genetik popülasyon aramasıyla bulmaya dayanır.

Aşağıdaki akış şeması, $M$ adet sıralı ağacın inşa sürecini özetlemektedir:

```
Veri (X, y)
    │
    ▼
[Temel Tahmin F_0 Hesabı] ──► (Log-Odds veya Ortalama)
    │
    ▼
DÖNGÜ m = 1'den M'ye kadar:
    │
    ├──► 1. 1. ve 2. Mertebe Gradyan Hesabı:
    │       g_i = ∂L/∂F(x_i),  h_i = ∂²L/∂F(x_i)²
    │
    ├──► 2. Aday Ağaç Popülasyonu Başlatma (SoA Matrisleri)
    │
    ├──► 3. EVRİM DÖNGÜSÜ (G Nesil):
    │       ├── Yaprak Ağırlıklarının Analitik Çözümü:
    │       │     w_j* = - ∑ g_i / (∑ h_i + λ)
    │       ├── Kazanç (Fitness) Hesabı:
    │       │     Gain = 0.5 * ∑ [ (∑ g_i)² / (∑ h_i + λ) ] - γ * T
    │       ├── Elitizm ve Seçilim (En iyi %10 korunur)
    │       ├── Çaprazlama (Crossover)
    │       └── Mutasyon (Eşik, Düğüm Bölme, NaN yönü)
    │
    ├──► 4. En İyi Ağacın (h_m) Seçilmesi
    │
    └──► 5. Model Güncellemesi:
            F_m(x) = F_{m-1}(x) + η * h_m(x)
```

## 3.2. Matematiksel Formülasyon

### 3.2.1. Amaç Fonksiyonu ve 2. Mertebe Taylor Açılımı
$m$. boosting adımında minimize edilmek istenen düzenlileştirilmiş amaç fonksiyonu:
$$\mathcal{L}^{(m)} = \sum_{i=1}^n L\left(y_i, F_{m-1}(x_i) + h_m(x_i)\right) + \Omega(h_m)$$

Burada $\Omega(h_m)$, ağaç karmaşıklığını cezalandıran düzenlileştirme terimidir:
$$\Omega(h_m) = \gamma T + \frac{1}{2}\lambda \sum_{j=1}^T w_j^2$$
* $T$: Ağaçtaki yaprak sayısı ($L_0$ cezası).
* $w_j$: $j$. yaprağın tahmin ağırlığı ($L_2$ cezası).
* $\gamma, \lambda$: Düzenlileştirme hiperparametreleri.

Kayıp fonksiyonuna $F_{m-1}(x_i)$ etrafında 2. mertebe Taylor açılımı uygulandığında:
$$\tilde{\mathcal{L}}^{(m)} \approx \sum_{i=1}^n \left[ g_i h_m(x_i) + \frac{1}{2} h_i h_m^2(x_i) \right] + \gamma T + \frac{1}{2}\lambda \sum_{j=1}^T w_j^2$$

Burada $g_i$ ve $h_i$ sırasıyla 1. mertebe (Gradient) ve 2. mertebe (Hessian) türevlerdir:
$$g_i = \left[ \frac{\partial L(y_i, F(x_i))}{\partial F(x_i)} \right]_{F=F_{m-1}}, \quad h_i = \left[ \frac{\partial^2 L(y_i, F(x_i))}{\partial F(x_i)^2} \right]_{F=F_{m-1}}$$

### 3.2.2. Analitik Yaprak Ağırlığı Çözümü
$j$. yaprağa düşen örneklem indeks kümesi $I_j = \{i \mid q(x_i) = j\}$ olarak tanımlansın. Amaç fonksiyonu yaprak bazında yeniden yazılabilir:
$$\tilde{\mathcal{L}}^{(m)} = \sum_{j=1}^T \left[ \left(\sum_{i \in I_j} g_i\right) w_j + \frac{1}{2} \left(\sum_{i \in I_j} h_i + \lambda\right) w_j^2 \right] + \gamma T$$

Bu ifade $w_j$'ye göre dışbükey (convex) bir ikinci derece polinomdur. Türevi sıfıra eşitlenerek en uygun yaprak ağırlığı kapalı formda bulunur:
$$\frac{\partial \tilde{\mathcal{L}}}{\partial w_j} = \left(\sum_{i \in I_j} g_i\right) + \left(\sum_{i \in I_j} h_i + \lambda\right) w_j = 0$$

$$w_j^* = -\frac{\sum_{i \in I_j} g_i}{\sum_{i \in I_j} h_i + \lambda}$$

Elde edilen $w_j^*$ değeri amaç fonksiyonunda yerine yazıldığında, ağacın sağladığı maksimum kayıp azalması (Gain / Fitness) elde edilir:
$$\text{Fitness}(h_m) = \frac{1}{2} \sum_{j=1}^T \frac{\left(\sum_{i \in I_j} g_i\right)^2}{\sum_{i \in I_j} h_i + \lambda} - \gamma T$$

## 3.3. Genetik Kodlama ve Operatörler

### 3.3.1. Structure of Arrays (SoA) Kromozom Temsili
Geleneksel genetik programlama nesne tabanlı ağaç düğümleri (pointer/tree nodes) kullanır. Bu yaklaşım CPU önbelleğinde parçalanmaya (cache miss) ve GPU'da iş parçacığı sapmasına (warp divergence) neden olur.

EvoBoost'ta $P$ adet ağaç içeren popülasyon, paralel belleğe dost SoA matrisleri ile temsil edilir:
* `feature_matrix` $[P \times N_{\text{nodes}}]$: Düğümde test edilen özellik indeksi (yapraklar için $-1$).
* `threshold_matrix` $[P \times N_{\text{nodes}}]$: Bölünme eşik değerleri ($s \in \mathbb{R}$).
* `left_child_matrix`, `right_child_matrix` $[P \times N_{\text{nodes}}]$: Çocuk düğüm indeksleri.
* `leaf_weight_matrix` $[P \times N_{\text{nodes}}]$: Analitik yaprak çıktıları ($w^*$).
* `nan_direction_matrix` $[P \times N_{\text{nodes}}]$: Eksik verinin gideceği yön ($0$: sol, $1$: sağ).
* `smoothing_matrix` $[P \times N_{\text{nodes}}]$: Kategorik hedef kodlama düzeltme katsayısı ($\alpha$).

### 3.3.2. Genetik Operatörler
1. **Elitist Seçilim:** Popülasyon uygunluk puanına göre sıralanır; en iyi $\%10$'luk elit kesim mutasyona uğramadan doğrudan bir sonraki nesle kopyalanır.
2. **Culling ve Çaprazlama:** En başarısız $\%50$'lik kesim silinir. Yerlerine elit bireyler ile ortalama bireyler arasında rastgele seçilen bir bölünme noktasından (`split_point`) alt-ağaç takası yapılarak yeni çocuklar üretilir.
3. **Gauss Eşik Mutasyonu:** Bölünme eşiklerine $s' = s + \mathcal{N}(0, \sigma^2)$ gürültüsü eklenerek karar sınırları hassaslaştırılır.
4. **Yapısal Düğüm Bölme Mutasyonu (Node Split):** Aktif yapraklardan biri rastgele seçilerek iki yeni yaprağa bölünür ve karar düğümüne dönüştürülür. Bu sayede ağaç yapısı dinamik olarak büyür.

---

## 3.4. Eğik (Oblique) Karar Ağacı Genişletmesi

### 3.4.1. Klasik Eksen Kısıtının Matematiksel Aşılması
Klasik karar ağaçlarında (CART, XGBoost) karar kuralı $x_j \ge \theta$ şeklinde tek boyutludur. Bu durum, veri uzayında yalnızca eksenlere dik hiper-düzlemler tanımlayabilir. İki veya daha fazla değişkenin doğrusal bileşimiyle ayrışabilen sınıflarda, klasik modeller merdiven basamağı (staircase) şeklinde çok sayıda düğüm üretmek zorundadır.

EvoBoost, seyrek eğik (sparse oblique / bivariate) karar kuralını benimser:
$$\mathbf{w}^T \mathbf{x} = w_1 \cdot x_{f_1} + w_2 \cdot x_{f_2} \ge \theta$$

Burada:
* $f_1, f_2 \in \{0, 1, \dots, d-1\}$: Düğümde seçilen birinci ve ikinci özellik indeksleri ($f_2 = -1$ olduğunda model klasik eksene paralel ağaca indirgenir).
* $w_1, w_2 \in \mathbb{R}$: Doğrusal kombinasyon katsayıları ($\|\mathbf{w}\|_2 = 1$ olarak normalize edilir).
* $\theta \in \mathbb{R}$: Bölünme eşik değeri.

### 3.4.2. Oblique Arama Uzayının Genetik Evrimi
En uygun $(f_1, f_2, w_1, w_2, \theta)$ beşlisini bulmak sürekli ve ayrık değişkenlerin bir arada bulunduğu NP-Hard bir arama problemidir. EvoBoost'ta bu süreç iki özel genetik operatörle çözülür:
1. **Açı Mutasyonu (Weight Mutation):** Ağırlık vektörüne $\mathbf{w}' = \mathbf{w} + \mathcal{N}(0, \sigma^2)$ gürültüsü eklenir ve vektör birim çember üzerinde tutularak karar doğrusunun eğimi döndürülür.
2. **Oblique Toggle Mutasyonu:** Düğümlere stokastik olarak ikinci bir özellik eklenir veya çıkarılır. Bu sayede model hangi düğümlerde eğik, hangi düğümlerde standart bölünme yapması gerektiğini serbestçe keşfeder.

---

## 3.5. DART (Dropouts meet Multiple Additive Trees) Entegrasyonu

### 3.5.1. Klasik GBDT'de Aşırı Uzmanlaşma (Over-Specialization) Problemi
Geleneksel gradyan güçlendirmede $F_m(x) = F_{m-1}(x) + \eta h_m(x)$ ardışık toplamı kullanılır. Bu mimaride, eğitimin ilk adımlarında üretilen ağaçlar genel örüntüyü hızla öğrenerek model tahmininin ezici çoğunluğunu belirler. İlerleyen adımlarda eklenen ağaçlar ise yalnızca ilk ağaçların yarattığı küçük artık hatalara (residual noise) odaklanır. Bu durum:
1. Sonraki ağaçların topluluk içerisindeki etkisinin marjinalleşmesine,
2. Modelin eğitim verisindeki gürültüyü ezberleyerek (overfitting) genelleme yeteneğini kaybetmesine yol açar.

### 3.5.2. Evrimsel DART Mekanizması
EvoBoost, derin öğrenmedeki Dropout felsefesini karar ağaçlarına taşıyan DART (Rashmi & Gilad-Bachrach, 2016) algoritmasını evrimsel süreçle birleştirir. $m$. boosting adımında:

1. **Rastgele Ağaç Düşürme (Dropout):** Mevcut $m-1$ ağaçtan $k$ tanesi $\mathcal{D} \subset \{0, \dots, m-1\}$ alt-kümesi olarak rastgele seçilir ve geçici olarak maskelenir.
2. **Alt-Topluluk Üzerinde Gradyan Hesabı:** 1. ve 2. mertebe gradyanlar tüm model yerine yalnızca maskelenmemiş ağaçların tahmini üzerinden hesaplanır:
   $$\hat{F}_{\setminus \mathcal{D}}(x) = F_0 + \eta \sum_{j \notin \mathcal{D}} a_j \cdot h_j(x)$$
   Yeni Oblique ağaç $h_m(x)$, eksik bırakılmış bu alt-modelin yarattığı büyük hatayı telafi etmek üzere Genetik Algoritma ile evrilir.
3. **Normalizasyon ve Küçültme (Shrinkage):** Model çıktısının büyüklüğünün kontrolsüz artışını engellemek için ağırlık katsayıları güncellenir:
   $$a_m = \frac{1}{k + 1}$$
   $$\forall j \in \mathcal{D}, \quad a_j \leftarrow a_j \times \frac{k}{k + 1}$$

Bu mekanizma sayesinde her ağaç bağımsız olarak anlamlı bir bilgi taşır; aşırı uzmanlaşma engellenir ve test verisindeki AUC skoru yükselir.


