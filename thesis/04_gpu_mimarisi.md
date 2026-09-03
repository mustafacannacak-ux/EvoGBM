# BÖLÜM 4: GPU VE HESAPLAMA MİMARİSİ

## 4.1. Hesaplama Darboğazı ve Mühendislik Çözümü
Genetik algoritmaların en büyük tarihsel engeli, popülasyondaki her adayın büyük veri kümeleri üzerinde tekrar tekrar test edilmesinin getirdiği devasa hesaplama yüküdür. 
Örneğin; $M = 50$ ağaçlık bir boosting modelinde her ağaç için $P = 100$ bireylik bir popülasyon $G = 25$ nesil boyunca evrildiğinde:
$$\text{Toplam Ağaç Değerlendirme Sayısı} = 50 \times 100 \times 25 = 125.000$$

$10.000$ satırlık bir veri kümesinde bu durum $1.25 \times 10^9$ düğüm geçişi demektir. Geleneksel Python nesneleri ile bu işlem saatler sürerken, EvoBoost'un geliştirdiği **CUDA + SoA mimarisi** ile saniyeler mertebesine indirilmiştir.

## 4.2. 2 Boyutlu CUDA İş Parçacığı Izgarası (2D Thread Grid)
EvoBoost CUDA çekirdeğinde, hesaplama iki boyutlu bir uzayda paralel hale getirilmiştir:
* **X Boyutu (Ağaç Paralelliği):** Popülasyondaki farklı aday ağaçlar.
* **Y Boyutu (Veri Paralelliği):** Veri kümesindeki farklı gözlem satırları.

```
       Ağaç 0        Ağaç 1        Ağaç 2       ...       Ağaç P
    ┌─────────────┬─────────────┬─────────────┬───────┬─────────────┐
Satır 0 │ Thread(0,0) │ Thread(1,0) │ Thread(2,0) │  ...  │ Thread(P,0) │
Satır 1 │ Thread(0,1) │ Thread(1,1) │ Thread(2,1) │  ...  │ Thread(P,1) │
Satır 2 │ Thread(0,2) │ Thread(1,2) │ Thread(2,2) │  ...  │ Thread(P,2) │
  ...   │     ...     │     ...     │     ...     │  ...  │     ...     │
Satır N │ Thread(0,N) │ Thread(1,N) │ Thread(2,N) │  ...  │ Thread(P,N) │
    └─────────────┴─────────────┴─────────────┴───────┴─────────────┘
```

Thread blokları $(16 \times 16) = 256$ iş parçacığı olarak yapılandırılmıştır. Bu boyut, modern NVIDIA mimarilerinde (Ampere, Ada Lovelace, Turing) Warp kullanım oranını (Warp Occupancy) maksimize eder.

## 4.3. Sıfır Bellek Tahsisi (Zero Allocation in Evolution Loops)
CUDA programlamada en yaygın performans hatası, döngü içerisinde sürekli `cuda.device_array()` veya `to_device()` çağrısı yaparak bellek tahsisi ve serbest bırakma (malloc/free) işlemlerine takılmaktır.

EvoBoost'ta `EvoCudaEngine`:
1. Eğitim başında veri kümesini ($X$) ve hedef kodlama matrislerini GPU belleğine sadece **bir kez** yükler.
2. Popülasyon matrisleri (`feature`, `threshold`, `left`, `right`) için GPU'da sabit bir bellek alanı (`device_array_like`) ayrılır.
3. Her nesilde yeni bellek tahsis edilmez; sadece güncellenen genler mevcut GPU tamponuna kopyalanır (`copy_to_device`).
4. Çıktı matrisi `d_predictions` GPU üzerinde yerinde güncellenir.

## 4.4. Çökmelere ve Sapmalara Karşı Güvenlik Korumaları
Genetik çaprazlama ve mutasyonlar stokastik olduğu için, nadiren de olsa döngüsel bağlı veya bozuk kromozomlar üretebilir. GPU üzerinde sonsuz döngüye giren veya sınır dışı bellek erişimi (Segmentation Fault) yapan bir iş parçacığı tüm CUDA bağlamını düşürür.

Bunu engellemek için CUDA çekirdeğinde 3 aşamalı donanım koruması uygulanmıştır:
1. **Adım Sayacı Koruması:** `step_count < max_nodes` kontrolü ile ağaç içindeki olası döngüsel yönlendirmelerde sonsuz döngü engellenir.
2. **Özellik Sınır Koruması:** `feature < 0 or feature >= X.shape[1]` kontrolü ile veri sınırları dışındaki bellek okumaları engellenir.
3. **Düğüm İndeks Koruması:** `node_idx < 0 or node_idx >= max_nodes` kontrolü ile matris sınırları dışına erişim önlenir.

## 4.5. Hibrit CPU Fallback Mekanizması
Kütüphanenin donanım bağımsız çalışabilmesi için, sistemde CUDA uyumlu bir NVIDIA GPU bulunmadığında otomatik olarak Numba'nın `@njit(parallel=True, fastmath=True)` motoru devreye girer. Bu sayede kodlar OpenMP benzeri bir paralellikle tüm CPU çekirdeklerine dağıtılarak herhangi bir çökme yaşamadan koşturulur.
