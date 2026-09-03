"""
EvoBoost Doğal Kategorik Veri ve Sıralı Hedef Kodlama Modülü (Ordered Target Encoder)
=====================================================================================

SOLID Prensipleri Uyumu:
-------------------------
1. Single Responsibility Principle (Tek Sorumluluk):
   Bu modül YALNIZCA ham tabüler veriyi (sayısal, kategorik, eksik veri, metin)
   modelin GPU/CPU çekirdeğinde işlenebileceği sayısal matrislere ve CatBoost tarzı
   sızıntısız (unbiased) hedef istatistiklerine dönüştürmekten sorumludur.

2. Open/Closed Principle (Açık/Kapalı):
   Yeni kodlama algoritmaları (örn: One-Hot, Frequency) bu sınıf genişletilerek eklenebilir.

3. Dependency Inversion Principle (Bağımlılıkların Tersine Çevrilmesi):
   Üst katmandaki model sınıfları (EvoBoostClassifier / Regressor) doğrudan ham veriye değil,
   bu sınıfın standart arayüzüne (fit_transform, transform) bağımlıdır.
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Union, Optional, Dict


class EvoTargetEncoder:
    """
    CatBoost tarzı Sıralı Hedef Kodlama (Ordered Target Encoding) ve Doğal Kategorik
    Veri Desteği (Native Categorical Support) sağlayan yüksek performanslı ön işleme motoru.

    Temel Özellikler:
    -----------------
    1. Otomatik Tip Tespiti: Pandas DataFrame veya NumPy dizilerindeki object, string
       veya kategori tiplerini otomatik olarak algılar.
    2. Zaman Yolculuğu Engelleme (Permutation-based Ordered Statistics):
       Hedef değişkenin (y) gelecekteki değerlerinin geçmiş satırlara sızmasını
       engellemek için rastgele permütasyon (sıralama) altında kümülatif toplamlar hesaplar.
    3. Eksik Veri (NaN) Hoşgörüsü: Eksik değerleri bozmadan korur; modelin NaN dallanma
       matrisine bırakır.
    4. Bilinmeyen (OOD) Kategori Yönetimi: Çıkarım (Inference) sırasında eğitimde
       görülmemiş kategorilerle karşılaşılırsa otomatik olarak küresel apriori (prior) atanır.
    """

    def __init__(self, categorical_features: Optional[List[Union[int, str]]] = None):
        """
        Parametreler:
        -------------
        categorical_features : List[Union[int, str]], opsiyonel
            Kategorik kabul edilecek sütunların isimleri veya indeksleri.
            None bırakılırsa otomatik olarak tespit edilir (CatBoost davranışı).
        """
        self.user_categorical_features = categorical_features
        self.categorical_indices_: List[int] = []
        self.feature_names_: List[str] = []
        self.prior: float = 0.0
        self.category_mappings_: Dict[int, Dict[str, int]] = {}
        self.global_category_stats_: Dict[int, Dict[str, np.ndarray]] = {}
        self.is_fitted_: bool = False

    def _detect_categorical_columns(self, X: Union[pd.DataFrame, np.ndarray]) -> Tuple[np.ndarray, List[str], List[int]]:
        """
        Girdi verisinin tipini inceler, sütun isimlerini ayıklar ve kategorik
        sütunların tamsayı indekslerini belirler.
        """
        if isinstance(X, pd.DataFrame):
            feature_names = [str(c) for c in X.columns]
            n_features = X.shape[1]
            cat_indices = []

            # 1. Kullanıcı elle belirttiyse onları indekslere çevir
            if self.user_categorical_features is not None:
                for col in self.user_categorical_features:
                    if isinstance(col, str) and col in feature_names:
                        cat_indices.append(feature_names.index(col))
                    elif isinstance(col, int) and 0 <= col < n_features:
                        cat_indices.append(col)
            else:
                # 2. Otomatik Tespit (CatBoost Native Modu):
                # string, object, category veya metin sütunları
                for idx, col_name in enumerate(feature_names):
                    dtype = X[col_name].dtype
                    is_cat = (
                        pd.api.types.is_string_dtype(dtype)
                        or pd.api.types.is_object_dtype(dtype)
                        or pd.api.types.is_categorical_dtype(dtype)
                        or str(dtype).lower() in ['object', 'category', 'string', 'str']
                    )
                    if is_cat:
                        cat_indices.append(idx)


            X_values = X.values
        else:
            # NumPy Dizisi
            X_values = np.asarray(X)
            n_features = X_values.shape[1]
            feature_names = [f"f_{i}" for i in range(n_features)]
            cat_indices = []

            if self.user_categorical_features is not None:
                for col in self.user_categorical_features:
                    if isinstance(col, int) and 0 <= col < n_features:
                        cat_indices.append(col)
            else:
                # İlk birkaç satırı tarayarak string olup olmadığına bak
                for idx in range(n_features):
                    sample_val = X_values[0, idx]
                    if isinstance(sample_val, str) or not np.issubdtype(type(sample_val), np.number):
                        cat_indices.append(idx)

        return X_values, feature_names, sorted(list(set(cat_indices)))

    def fit_transform(
        self, X: Union[pd.DataFrame, np.ndarray], y: np.ndarray, random_state: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Eğitim verisini alır, Ordered Target Statistics hesaplar ve GPU/CPU motoru için
        uygun formatta 3 matris döndürür.

        Döndürür:
        ---------
        X_encoded : np.ndarray (float32)
            Kategorik sütunları tamsayı kodlarına (ID) dönüştürülmüş veri matrisi.
        target_sums : np.ndarray (float32)
            Her satır için o ana kadar gözlemlenen hedef toplamları matrisi.
        counts : np.ndarray (int32)
            Her satır için o ana kadar gözlemlenen kategori frekans adetleri matrisi.
        """
        rng = np.random.default_rng(random_state)
        X_raw, self.feature_names_, self.categorical_indices_ = self._detect_categorical_columns(X)
        n_samples, n_features = X_raw.shape

        y_arr = np.asarray(y, dtype=np.float32)
        self.prior = float(np.mean(y_arr))

        # Çıkış matrislerini ilklendir
        X_encoded = np.empty((n_samples, n_features), dtype=np.float32)
        target_sums = np.zeros((n_samples, n_features), dtype=np.float32)
        counts = np.zeros((n_samples, n_features), dtype=np.int32)

        # 1. Sayısal Sütunları Doğrudan Kopyala
        num_indices = [i for i in range(n_features) if i not in self.categorical_indices_]
        for num_idx in num_indices:
            # Sayısal değerleri float32'ye dönüştür, NaN değerlerini koru
            col_vals = X_raw[:, num_idx]
            try:
                X_encoded[:, num_idx] = col_vals.astype(np.float32)
            except (ValueError, TypeError):
                # String parse hatası olursa NaN bas
                X_encoded[:, num_idx] = pd.to_numeric(pd.Series(col_vals), errors='coerce').values.astype(np.float32)

        # 2. Kategorik Sütunlarda CatBoost Sıralı (Ordered) Hesaplama
        # Hedef sızıntısını (Target Leakage) önlemek için rastgele permütasyon
        permutation = rng.permutation(n_samples)
        inverse_perm = np.argsort(permutation)

        X_permuted = X_raw[permutation]
        y_permuted = y_arr[permutation]

        self.category_mappings_ = {}
        self.global_category_stats_ = {}

        for cat_idx in self.categorical_indices_:
            raw_col_perm = X_permuted[:, cat_idx]

            # Eksik değerleri özel '__MISSING__' kategorisi olarak ele al
            str_col = np.where(pd.isna(raw_col_perm), "__MISSING__", raw_col_perm.astype(str))

            # String -> Tamsayı Kategori Eşleme Haritası
            unique_cats, mapped_col_perm = np.unique(str_col, return_inverse=True)
            self.category_mappings_[cat_idx] = {cat: code for code, cat in enumerate(unique_cats)}

            n_unique = len(unique_cats)
            running_sums = np.zeros(n_unique, dtype=np.float32)
            running_counts = np.zeros(n_unique, dtype=np.int32)

            col_tsum_perm = np.zeros(n_samples, dtype=np.float32)
            col_cnt_perm = np.zeros(n_samples, dtype=np.int32)

            # Zamansal Sıralı İlerleme (CatBoost Online Target Statistics)
            for i in range(n_samples):
                c_id = mapped_col_perm[i]
                # O anki satıra o ana kadar geçmişte birikmiş bilgiyi yaz
                col_tsum_perm[i] = running_sums[c_id]
                col_cnt_perm[i] = running_counts[c_id]

                # O anki satırın hedef değerini gelecekteki satırlar için hafızaya ekle
                running_sums[c_id] += y_permuted[i]
                running_counts[c_id] += 1

            # Orijinal satır indeks sırasına geri dönüştür
            X_encoded[:, cat_idx] = mapped_col_perm[inverse_perm].astype(np.float32)
            target_sums[:, cat_idx] = col_tsum_perm[inverse_perm]
            counts[:, cat_idx] = col_cnt_perm[inverse_perm]

            # Çıkarım (Test/Inference) aşaması için global nihai toplamları kaydet
            self.global_category_stats_[cat_idx] = {
                'sums': running_sums,
                'counts': running_counts
            }

        self.is_fitted_ = True
        return X_encoded, target_sums, counts

    def transform(self, X: Union[pd.DataFrame, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Yeni veya test verisini (Inference) dönüştürür.
        Çıkarım aşamasında permütasyon yapılmaz; eğitimde öğrenilen global toplamlar kullanılır.
        Görülmemiş kategorilere sıfır adet ve apriori ortalama verilir.
        """
        if not self.is_fitted_:
            raise RuntimeError("Dönüştürme yapmadan önce fit_transform çağrılmalıdır.")

        if isinstance(X, pd.DataFrame):
            X_raw = X.values
        else:
            X_raw = np.asarray(X)

        n_samples, n_features = X_raw.shape
        X_encoded = np.empty((n_samples, n_features), dtype=np.float32)
        target_sums = np.zeros((n_samples, n_features), dtype=np.float32)
        counts = np.zeros((n_samples, n_features), dtype=np.int32)

        # Sayısal Sütunlar
        num_indices = [i for i in range(n_features) if i not in self.categorical_indices_]
        for num_idx in num_indices:
            col_vals = X_raw[:, num_idx]
            try:
                X_encoded[:, num_idx] = col_vals.astype(np.float32)
            except (ValueError, TypeError):
                X_encoded[:, num_idx] = pd.to_numeric(pd.Series(col_vals), errors='coerce').values.astype(np.float32)

        # Kategorik Sütunlar (Global İstatistiklerle Eşleme)
        for cat_idx in self.categorical_indices_:
            raw_col = X_raw[:, cat_idx]
            str_col = np.where(pd.isna(raw_col), "__MISSING__", raw_col.astype(str))

            mapping = self.category_mappings_[cat_idx]
            stats = self.global_category_stats_[cat_idx]
            g_sums = stats['sums']
            g_counts = stats['counts']

            col_encoded = np.zeros(n_samples, dtype=np.float32)
            col_tsum = np.zeros(n_samples, dtype=np.float32)
            col_cnt = np.zeros(n_samples, dtype=np.int32)

            for i in range(n_samples):
                val_str = str_col[i]
                if val_str in mapping:
                    c_id = mapping[val_str]
                    col_encoded[i] = float(c_id)
                    col_tsum[i] = g_sums[c_id]
                    col_cnt[i] = g_counts[c_id]
                else:
                    # Görülmemiş Kategori (Out-of-Vocabulary): 0 frekans ata
                    col_encoded[i] = -1.0
                    col_tsum[i] = 0.0
                    col_cnt[i] = 0

            X_encoded[:, cat_idx] = col_encoded
            target_sums[:, cat_idx] = col_tsum
            counts[:, cat_idx] = col_cnt

        return X_encoded, target_sums, counts

    @property
    def categorical_features(self) -> List[int]:
        """Geriye dönük uyumluluk için kategorik indeks listesi."""
        return self.categorical_indices_
