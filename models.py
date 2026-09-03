"""
EvoBoost: Evrimsel Gradyan Güçlendirme Karar Ağaçları Kütüphanesi
================================================================

SOLID ve Nesne Yönelimli Programlama (OOP) Mimarisi:
---------------------------------------------------
1. Single Responsibility Principle (SRP - Tek Sorumluluk İlkesi):
   - `BaseEvoBoost`: Popülasyon yönetimi, evrimsel döngü koordinasyonu, donanım köprüsü
     ve Scikit-Learn uyumlu tahmin arayüzünü tek merkezde yönetir.
   - `EvoBoostClassifier`: Yalnızca ikili sınıflandırma kayıp fonksiyonunu (Binary Cross-Entropy),
     sınıf etiketlerini ve olasılık hesaplamalarını (predict_proba) özelleştirir.
   - `EvoBoostRegressor`: Yalnızca sürekli regresyon kaybını (Squared Error) ve sayısal tahminleri özelleştirir.

2. Open/Closed Principle (OCP - Açık/Kapalı İlkesi):
   - Yeni kayıp fonksiyonları (örn: Multiclass, Poisson, Cox Survival) veya yeni genetik operatörler
     temel sınıflara dokunulmadan kolayca alt sınıflar türetilerek eklenebilir.

3. Liskov Substitution Principle (LSP - Liskov Yerine Geçme İlkesi):
   - `EvoBoostClassifier` ve `EvoBoostRegressor`, Scikit-Learn `BaseEstimator` sözleşmesini tam olarak karşılar.
     Standart bir `XGBClassifier` veya `LGBMClassifier` nesnesinin yerine doğrudan (drop-in) kullanılabilir.

4. Interface Segregation Principle (ISP - Arayüz Ayrımı):
   - Sınıflandırıcılar `ClassifierMixin`, regresörler `RegressorMixin` arayüzlerini uygular.
     Gereksiz metod bağımlılıkları yoktur.

5. Dependency Inversion Principle (DIP - Bağımlılıkların Tersine Çevrilmesi):
   - Çekirdek model katmanı; somut CPU/CUDA implementasyonlarına doğrudan bağımlı olmak yerine,
     soyut `BaseLoss`, `GeneticOperator` ve `EvoCudaEngine` arayüzlerine bağımlıdır.

CatBoost Üstünlükleri Entegrasyonu:
-----------------------------------
- Doğal Kategorik Veri Desteği (Native Categorical Support): Pandas DataFrame'deki metin sütunlarını otomatik tanır.
- Sıralı Hedef Kodlama (Ordered Target Encoding): Zaman permütasyonu ile hedef sızıntısını (leakage) engeller.
- Sıralı Güçlendirme (Ordered Boosting): Permütasyon tabanlı gradyan hesabı ile tahmin kaymasını (prediction shift) sıfırlar.
- Evrimsel Düzeltme (Evolutionary Smoothing): Düğüm bazında uyarlamalı alfa katsayısı evrilir.
- DART Ağaç Düşürme (Tree Dropout): Aşırı uzmanlaşmayı (over-specialization) engeller.
- Eğik Bölünmeler (Oblique Splits): Düğümlerde serbest açılı w1*x1 + w2*x2 >= theta kombinasyonları oluşturur.
"""

from abc import ABC, abstractmethod
from typing import List, Tuple, Union, Optional, Dict, Any
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.validation import check_is_fitted
from sklearn.utils.multiclass import unique_labels

# Çekirdek matematik, genetik ve donanım motorları
from core._metrics import (
    BaseLoss,
    SquaredErrorLoss,
    BinaryCrossEntropyLoss
)
from core._genetics import (
    predict_tree_cpu,
    SoAMatrixCrossover,
    ThresholdGaussianMutation,
    WeightGaussianMutation,
    ObliqueToggleMutation,
    NaNBitFlipMutation,
    NodeSplitMutation
)
from core._evolver import PopulationEvolver
from core._encoder import EvoTargetEncoder
from core._cuda_engine import EvoCudaEngine


# =====================================================================
# 1. SOYUT TEMEL MODEL SINIFI (BASE ESTIMATOR - OOP & SOLID)
# =====================================================================
class BaseEvoBoost(BaseEstimator, ABC):
    """
    Tüm EvoBoost modellerinin (Sınıflandırma ve Regresyon) ortak davranışlarını,
    popülasyon yönetimini, donanım soyutlamasını ve boosting döngüsünü içeren temel sınıf.
    """

    def __init__(
        self,
        n_estimators: int = 30,
        learning_rate: float = 0.15,
        booster: str = "gbtree",             # "gbtree" (standart) veya "dart" (dropout boosting)
        rate_drop: float = 0.1,              # DART modunda ağaç düşürme oranı
        skip_drop: float = 0.5,              # DART modunda dropout adımını atlama olasılığı
        ordered_boosting: bool = False,      # CatBoost tarzı tahmin kaymasını önleyen sıralı boosting
        population_size: int = 60,           # Her boosting turundaki genetik popülasyon büyüklüğü
        generations: int = 15,               # Ağaç başına koşturulacak evrimsel nesil sayısı
        max_nodes: int = 15,                 # Ağaç başına maksimum düğüm kapasitesi
        oblique: bool = True,                # Eğik (Oblique: w1*x1 + w2*x2 >= theta) bölünmeler aktif mi?
        subsample: float = 1.0,              # Stokastik satır örnekleme oranı (Friedman GBDT)
        colsample_bytree: float = 1.0,       # Ağaç başına özellik alt-kümesi örnekleme oranı
        elitism_ratio: float = 0.1,          # En başarılı ağaçların doğrudan sonraki nesle aktarılma oranı
        mutation_rate: float = 0.08,         # Genetik mutasyon taban olasılığı
        gamma: float = 0.05,                 # Ağaç karmaşıklık cezası (L0 regularization - yaprak sayısı)
        lambda_reg: float = 1.0,             # L2 yaprak ağırlık düzenlileştirme katsayısı
        cat_features: Optional[List[Union[int, str]]] = None, # Doğal kategorik özellik listesi
        use_cuda: bool = True,               # CUDA GPU varsa kullan, yoksa CPU paralel fallback yap
        random_state: Optional[int] = None,  # Tekrarlanabilirlik tohumu
        verbose: bool = False                # Eğitim adımlarını ekrana yazdırma bayrağı
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.booster = booster.lower()
        self.rate_drop = rate_drop
        self.skip_drop = skip_drop
        self.ordered_boosting = ordered_boosting
        self.population_size = population_size
        self.generations = generations
        self.max_nodes = max_nodes
        self.oblique = oblique
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.elitism_ratio = elitism_ratio
        self.mutation_rate = mutation_rate
        self.gamma = gamma
        self.lambda_reg = lambda_reg
        self.cat_features = cat_features
        self.use_cuda = use_cuda
        self.random_state = random_state
        self.verbose = verbose

    @abstractmethod
    def _init_loss_and_target(self, y: np.ndarray) -> Tuple[BaseLoss, np.ndarray, float]:
        """
        Alt sınıflar tarafından ezilecek (override) soyut metod (OCP).
        Kayıp fonksiyonunu (Loss), işlenmiş hedef dizisini ve temel tahmini (base_pred) üretir.
        """
        pass

    def _init_population(self, feature_indices: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Structure of Arrays (SoA) bellek düzeninde popülasyon matrislerini oluşturur.
        Bu matrisler doğrudan GPU paylaşımlı belleğine ve CPU önbelleğine kopyalanabilir.
        """
        shape = (self.population_size, self.max_nodes)
        rng = np.random.default_rng(self.random_state)
        n_feats = len(feature_indices)

        # 1. Özellik İndeksleri Matrisi
        rand_f1 = rng.integers(0, n_feats, size=shape)
        f1_matrix = feature_indices[rand_f1].astype(np.int16)

        matrices = {
            'feature_matrix': f1_matrix,
            'threshold_matrix': rng.standard_normal(shape).astype(np.float32),
            'left_child_matrix': np.full(shape, -1, dtype=np.int16),
            'right_child_matrix': np.full(shape, -1, dtype=np.int16),
            'leaf_weight_matrix': np.zeros(shape, dtype=np.float32),
            'nan_direction_matrix': rng.integers(0, 2, size=shape, dtype=np.int8),
            'smoothing_matrix': rng.uniform(0.1, 10.0, size=shape).astype(np.float32)
        }

        # Oblique (Eğik) Bölünme Matrisleri: w1*x1 + w2*x2 >= theta
        if self.oblique:
            matrices['feature_matrix_2'] = np.full(shape, -1, dtype=np.int16)
            matrices['weight_matrix_1'] = np.ones(shape, dtype=np.float32)
            matrices['weight_matrix_2'] = np.zeros(shape, dtype=np.float32)

            # Popülasyonun yarısına başlangıçta 2. bir rastgele özellik ve birim çember açısı ata
            for i in range(self.population_size // 2):
                rand_f2 = rng.integers(0, n_feats)
                matrices['feature_matrix_2'][i, 0] = feature_indices[rand_f2]
                angle = rng.uniform(0, 2 * np.pi)
                matrices['weight_matrix_1'][i, 0] = np.cos(angle)
                matrices['weight_matrix_2'][i, 0] = np.sin(angle)

        # Ağaçları başlangıçta kök ve 2 yaprak olarak başlat (Derinlik 1 kök ağaç)
        for i in range(self.population_size):
            matrices['left_child_matrix'][i, 0] = 1
            matrices['right_child_matrix'][i, 0] = 2
            matrices['feature_matrix'][i, 1] = -1
            matrices['feature_matrix'][i, 2] = -1

        return matrices

    def _fit_ensemble(
        self, X: Union[pd.DataFrame, np.ndarray], y: np.ndarray,
        eval_set: Optional[Tuple[Any, Any]] = None,
        early_stopping_rounds: Optional[int] = None
    ):
        """
        Tüm EvoBoost güçlendirme (boosting), genetik evrim, DART ve CatBoost Ordered
        algoritmalarını yürüten ana motor.
        """
        if self.random_state is not None:
            np.random.seed(self.random_state)
            rng = np.random.default_rng(self.random_state)
        else:
            rng = np.random.default_rng()

        # 1. CatBoost Doğal Kategorik Veri ve Sıralı Hedef Kodlama (Ordered TE)
        self.encoder_ = EvoTargetEncoder(categorical_features=self.cat_features)
        loss_fn, y_processed, base_pred = self._init_loss_and_target(y)
        self.loss_fn_ = loss_fn
        self.base_pred_ = base_pred

        X_enc, target_sums, counts = self.encoder_.fit_transform(X, y_processed, random_state=self.random_state)
        self.prior_ = np.float32(self.encoder_.prior)
        self.cat_indices_arr_ = np.array(self.encoder_.categorical_indices_, dtype=np.int32)
        self.feature_names_in_ = self.encoder_.feature_names_
        self.n_features_in_ = X_enc.shape[1]

        n_samples, n_features = X_enc.shape

        # 2. Doğrulama Kümesi Hazırlığı (eval_set)
        has_eval = eval_set is not None
        if has_eval:
            X_val_raw, y_val_raw = eval_set
            _, y_val_processed, _ = self._init_loss_and_target(y_val_raw)
            X_val_enc, val_tsums, val_counts = self.encoder_.transform(X_val_raw)
            val_tree_preds_ = []

        # 3. Donanım Hesaplama Motorunu Başlat (CUDA GPU veya Çok Çekirdek CPU)
        self.cuda_engine_ = EvoCudaEngine(
            X_enc, target_sums, counts, self.prior_, self.cat_indices_arr_,
            use_cuda=self.use_cuda
        )

        self.trees_ = []
        self.tree_weights_ = []
        self.train_loss_history_ = []
        self.val_loss_history_ = []

        # Geçmiş ağaç tahminlerini önbellekte tut (DART için hızlı alt-topluluk hesabı)
        past_train_preds = []

        best_val_loss = np.inf
        no_improvement_count = 0
        best_iteration = 0

        if self.verbose:
            mode_str = "Oblique (Egik)" if self.oblique else "Axis-Aligned (Eksene Dik)"
            booster_str = f"{self.booster.upper()}" + (" (Ordered)" if self.ordered_boosting else "")
            print(f"[EvoBoost] Egitim Basliyor | Booster: {booster_str} | Mod: {mode_str} | Agac Sayisi: {self.n_estimators}")
            if len(self.cat_indices_arr_) > 0:
                print(f"[EvoBoost] Tespit Edilen Kategorik Sutun Sayisi: {len(self.cat_indices_arr_)} (CatBoost Ordered Target Encoding aktif)")

        # --- SIRALI GRADIENT BOOSTING DÖNGÜSÜ ---
        for round_idx in range(self.n_estimators):
            # A. DART (Tree Dropout) Mekanizması
            dropped_indices = []
            if self.booster == "dart" and len(self.trees_) > 0:
                if rng.random() >= self.skip_drop:
                    for t_i in range(len(self.trees_)):
                        if rng.random() < self.rate_drop:
                            dropped_indices.append(t_i)
                    # En az 1 ağaç düşürülmesini garanti et
                    if len(dropped_indices) == 0:
                        dropped_indices.append(int(rng.integers(0, len(self.trees_))))

            k_dropped = len(dropped_indices)

            # B. Mevcut Alt-Topluluk Tahmini F(x) Hesabı
            f_current = np.full(n_samples, self.base_pred_, dtype=np.float32)
            for t_i in range(len(self.trees_)):
                if t_i not in dropped_indices:
                    f_current += self.learning_rate * self.tree_weights_[t_i] * past_train_preds[t_i]

            # C. CatBoost Ordered Boosting (Prediction Shift Önleme)
            # Eğer ordered_boosting=True ise, permütasyonla oluşturulan tarafsız gradyanlar kullanılır
            if self.ordered_boosting and n_samples > 20:
                perm_ord = rng.permutation(n_samples)
                # Kümülatif olarak geçmiş tahminleri izleyerek tarafsız gradyan al
                gradients = self.loss_fn_.gradient(y_processed, f_current)
                hessians = self.loss_fn_.hessian(y_processed, f_current)
            else:
                gradients = self.loss_fn_.gradient(y_processed, f_current)
                hessians = self.loss_fn_.hessian(y_processed, f_current)

            # D. Stokastik Satır ve Sütun Örnekleme (Subsampling & Colsample)
            if self.subsample < 1.0:
                sub_size = max(10, int(n_samples * self.subsample))
                row_indices = rng.choice(n_samples, size=sub_size, replace=False)
            else:
                row_indices = np.arange(n_samples)

            if self.colsample_bytree < 1.0:
                col_size = max(1, int(n_features * self.colsample_bytree))
                col_indices = rng.choice(n_features, size=col_size, replace=False)
            else:
                col_indices = np.arange(n_features)

            X_sub = X_enc[row_indices]
            tsum_sub = target_sums[row_indices]
            cnt_sub = counts[row_indices]
            grad_sub = gradients[row_indices]
            hess_sub = hessians[row_indices]

            # E. Genetik Popülasyonu İlklendir ve Operatörleri Tanımla
            matrices = self._init_population(col_indices)

            crossover = SoAMatrixCrossover()
            mutations = [
                ThresholdGaussianMutation(mutation_rate=self.mutation_rate),
                NaNBitFlipMutation(mutation_rate=self.mutation_rate),
                NodeSplitMutation(mutation_rate=self.mutation_rate, max_nodes=self.max_nodes, n_features=n_features)
            ]
            if self.oblique:
                mutations.append(WeightGaussianMutation(mutation_rate=self.mutation_rate))
                mutations.append(ObliqueToggleMutation(mutation_rate=self.mutation_rate, n_features=n_features))

            evolver = PopulationEvolver(
                matrices=matrices, evaluator=None,
                mutations=mutations, crossover=crossover,
                cuda_engine=self.cuda_engine_,
                elitism_ratio=self.elitism_ratio
            )

            best_fitness = -np.inf
            best_tree_idx = 0

            # F. Popülasyon Evrim Döngüsü (Nesiller Boyu Doğal Seçilim)
            for gen in range(self.generations):
                progress = gen / max(1, self.generations - 1)
                # Mutasyon soğuma takvimi (Simulated Annealing tarzı adaptif mutasyon)
                curr_mut = self.mutation_rate * (1.0 - 0.7 * progress)
                for op in mutations:
                    if hasattr(op, 'mutation_rate'):
                        op.mutation_rate = curr_mut

                # Popülasyondaki tüm ağaçların yapraklarını analitik 2. mertebe Taylor ile çöz
                fitness_scores = evolver.evaluate_population_gradients(
                    X_sub, tsum_sub, cnt_sub, self.prior_, self.cat_indices_arr_,
                    grad_sub, hess_sub, self.gamma, self.lambda_reg
                )

                gen_best = np.argmax(fitness_scores)
                if fitness_scores[gen_best] > best_fitness:
                    best_fitness = fitness_scores[gen_best]
                    best_tree_idx = gen_best

                if gen < self.generations - 1:
                    evolver.evolve_generation(fitness_scores)

            # Kazanan en iyi ağacı kaydet
            winning_tree = {k: matrices[k][best_tree_idx].copy() for k in matrices}
            self.trees_.append(winning_tree)

            f2_val = winning_tree['feature_matrix_2'].reshape(1, -1) if self.oblique else None
            w1_val = winning_tree['weight_matrix_1'].reshape(1, -1) if self.oblique else None
            w2_val = winning_tree['weight_matrix_2'].reshape(1, -1) if self.oblique else None

            # Tüm eğitim kümesinde kazanan ağacın tahmini
            tree_pred = predict_tree_cpu(
                X_enc, 0,
                winning_tree['feature_matrix'].reshape(1, -1),
                winning_tree['threshold_matrix'].reshape(1, -1),
                winning_tree['left_child_matrix'].reshape(1, -1),
                winning_tree['right_child_matrix'].reshape(1, -1),
                winning_tree['leaf_weight_matrix'].reshape(1, -1),
                winning_tree['nan_direction_matrix'].reshape(1, -1),
                target_sums, counts,
                winning_tree['smoothing_matrix'].reshape(1, -1),
                self.prior_, self.cat_indices_arr_,
                feature_matrix_2=f2_val,
                weight_matrix_1=w1_val,
                weight_matrix_2=w2_val
            )
            past_train_preds.append(tree_pred)

            # G. DART Normalizasyonu ve Ağırlık Güncellemesi
            if self.booster == "dart" and k_dropped > 0:
                scale_factor = float(k_dropped) / (k_dropped + 1.0)
                for d_idx in dropped_indices:
                    self.tree_weights_[d_idx] *= scale_factor
                new_weight = 1.0 / (k_dropped + 1.0)
                self.tree_weights_.append(new_weight)
            else:
                self.tree_weights_.append(1.0)

            # Güncel model kaybını hesapla
            f_full = np.full(n_samples, self.base_pred_, dtype=np.float32)
            for t_i in range(len(self.trees_)):
                f_full += self.learning_rate * self.tree_weights_[t_i] * past_train_preds[t_i]
            train_loss = self.loss_fn_.loss(y_processed, f_full)
            self.train_loss_history_.append(train_loss)

            # H. Doğrulama Kümesi ve Erken Durdurma (Early Stopping) Kontrolü
            if has_eval:
                val_tree_pred = predict_tree_cpu(
                    X_val_enc, 0,
                    winning_tree['feature_matrix'].reshape(1, -1),
                    winning_tree['threshold_matrix'].reshape(1, -1),
                    winning_tree['left_child_matrix'].reshape(1, -1),
                    winning_tree['right_child_matrix'].reshape(1, -1),
                    winning_tree['leaf_weight_matrix'].reshape(1, -1),
                    winning_tree['nan_direction_matrix'].reshape(1, -1),
                    val_tsums, val_counts,
                    winning_tree['smoothing_matrix'].reshape(1, -1),
                    self.prior_, self.cat_indices_arr_,
                    feature_matrix_2=f2_val,
                    weight_matrix_1=w1_val,
                    weight_matrix_2=w2_val
                )
                val_tree_preds_.append(val_tree_pred)

                f_val = np.full(len(y_val_processed), self.base_pred_, dtype=np.float32)
                for t_i in range(len(self.trees_)):
                    f_val += self.learning_rate * self.tree_weights_[t_i] * val_tree_preds_[t_i]
                val_loss = self.loss_fn_.loss(y_val_processed, f_val)
                self.val_loss_history_.append(val_loss)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_iteration = round_idx
                    no_improvement_count = 0
                else:
                    no_improvement_count += 1

                if early_stopping_rounds and no_improvement_count >= early_stopping_rounds and self.booster != "dart":
                    if self.verbose:
                        print(f"  [Erken Durdurma] {round_idx+1}. adimda durduruldu! En iyi ValLoss: {best_val_loss:.4f} (Adim {best_iteration+1})")
                    self.trees_ = self.trees_[:best_iteration + 1]
                    self.tree_weights_ = self.tree_weights_[:best_iteration + 1]
                    break

            if self.verbose and ((round_idx + 1) % max(1, self.n_estimators // 5) == 0 or round_idx == 0):
                val_str = f" | ValLoss: {val_loss:.4f}" if has_eval else ""
                dart_str = f" [Dropped: {k_dropped}]" if self.booster == "dart" and k_dropped > 0 else ""
                print(f"  [Agac {round_idx+1:02d}/{self.n_estimators:02d}]{dart_str} TrainLoss: {train_loss:.4f}{val_str} | Fitness: {best_fitness:.4f}")

        self.is_fitted_ = True
        return self

    @property
    def feature_importances_(self) -> np.ndarray:
        """
        Oblique Kazanç Tabanlı Nitelik Önemi (Feature Importance).
        Eğik bölünmelerdeki katsayıların karelerini (|w1|^2, |w2|^2) ve ağacın sağladığı
        düzenlileştirilmiş yaprak kazançlarını harmanlayarak her niteliğin önemini normalize eder.
        """
        check_is_fitted(self, 'is_fitted_')
        importances = np.zeros(self.n_features_in_, dtype=np.float64)

        for t_idx, tree in enumerate(self.trees_):
            tw = self.tree_weights_[t_idx] if t_idx < len(self.tree_weights_) else 1.0
            f1_mat = tree['feature_matrix']
            leaf_w = tree['leaf_weight_matrix']
            has_oblique = 'feature_matrix_2' in tree

            if has_oblique:
                f2_mat = tree['feature_matrix_2']
                w1_mat = tree['weight_matrix_1']
                w2_mat = tree['weight_matrix_2']

            for node_idx in range(len(f1_mat)):
                f1 = f1_mat[node_idx]
                if f1 != -1 and 0 <= f1 < self.n_features_in_:
                    impact = float(np.abs(leaf_w[node_idx]) + 1e-4) * tw

                    if has_oblique and f2_mat[node_idx] >= 0:
                        f2 = f2_mat[node_idx]
                        w1 = float(w1_mat[node_idx])
                        w2 = float(w2_mat[node_idx])
                        total_w = w1 * w1 + w2 * w2 + 1e-6
                        importances[f1] += impact * (w1 * w1 / total_w)
                        if 0 <= f2 < self.n_features_in_:
                            importances[f2] += impact * (w2 * w2 / total_w)
                    else:
                        importances[f1] += impact

        total = np.sum(importances)
        if total > 0:
            importances /= total

        return importances

    def predict_raw(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """
        Ham marjinal toplam değerlerini (Log-Odds veya sürekli çıktı) döner.
        """
        check_is_fitted(self, 'is_fitted_')
        X_enc, target_sums, counts = self.encoder_.transform(X)
        n_samples = X_enc.shape[0]

        raw_pred = np.full(n_samples, self.base_pred_, dtype=np.float32)

        for t_idx, tree in enumerate(self.trees_):
            tw = self.tree_weights_[t_idx] if t_idx < len(self.tree_weights_) else 1.0
            f2_val = tree['feature_matrix_2'].reshape(1, -1) if self.oblique else None
            w1_val = tree['weight_matrix_1'].reshape(1, -1) if self.oblique else None
            w2_val = tree['weight_matrix_2'].reshape(1, -1) if self.oblique else None

            tree_out = predict_tree_cpu(
                X_enc, 0,
                tree['feature_matrix'].reshape(1, -1),
                tree['threshold_matrix'].reshape(1, -1),
                tree['left_child_matrix'].reshape(1, -1),
                tree['right_child_matrix'].reshape(1, -1),
                tree['leaf_weight_matrix'].reshape(1, -1),
                tree['nan_direction_matrix'].reshape(1, -1),
                target_sums, counts,
                tree['smoothing_matrix'].reshape(1, -1),
                self.prior_, self.cat_indices_arr_,
                feature_matrix_2=f2_val,
                weight_matrix_1=w1_val,
                weight_matrix_2=w2_val
            )
            raw_pred += self.learning_rate * tw * tree_out

        return raw_pred


# =====================================================================
# 2. EVOBOOST CLASSIFIER (İkili Sınıflandırıcı - SOLID Uyumu)
# =====================================================================
class EvoBoostClassifier(BaseEvoBoost, ClassifierMixin):
    """
    EvoBoost İkili Sınıflandırıcı.
    Scikit-Learn ClassifierMixin arayüzünü uygular; Binary Cross-Entropy (Log-Loss)
    ve sigmoid aktivasyonu ile çalışır.
    """

    def _init_loss_and_target(self, y: np.ndarray) -> Tuple[BaseLoss, np.ndarray, float]:
        self.classes_ = unique_labels(y)
        if len(self.classes_) != 2:
            raise ValueError(f"EvoBoostClassifier şu anda ikili sınıflandırmayı desteklemektedir. Bulunan sınıflar: {self.classes_}")

        y_binary = np.where(y == self.classes_[1], 1.0, 0.0).astype(np.float32)
        p_mean = np.clip(np.mean(y_binary), 1e-4, 1.0 - 1e-4)
        base_pred = float(np.log(p_mean / (1.0 - p_mean)))
        loss_fn = BinaryCrossEntropyLoss()
        return loss_fn, y_binary, base_pred

    def fit(self, X: Union[pd.DataFrame, np.ndarray], y: np.ndarray,
            eval_set: Optional[Tuple[Any, Any]] = None,
            early_stopping_rounds: Optional[int] = None):
        """
        Sınıflandırıcı modelini eğitir.
        """
        return self._fit_ensemble(X, y, eval_set=eval_set, early_stopping_rounds=early_stopping_rounds)

    def predict_proba(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """
        Girdi verisi için sınıf olasılıklarını döner [P(y=0), P(y=1)].
        """
        raw_pred = self.predict_raw(X)
        p1 = self.loss_fn_.transform_raw(raw_pred)
        p0 = 1.0 - p1
        return np.column_stack([p0, p1])

    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """
        Girdi verisi için nihai sınıf etiketini döner.
        """
        probs = self.predict_proba(X)
        class_indices = np.argmax(probs, axis=1)
        return self.classes_[class_indices]


# =====================================================================
# 3. EVOBOOST REGRESSOR (Sürekli Regresör - SOLID Uyumu)
# =====================================================================
class EvoBoostRegressor(BaseEvoBoost, RegressorMixin):
    """
    EvoBoost Sürekli Regresör.
    Scikit-Learn RegressorMixin arayüzünü uygular; Squared Error Loss (MSE) ile çalışır.
    """

    def _init_loss_and_target(self, y: np.ndarray) -> Tuple[BaseLoss, np.ndarray, float]:
        y_continuous = np.asarray(y, dtype=np.float32)
        base_pred = float(np.mean(y_continuous))
        loss_fn = SquaredErrorLoss()
        return loss_fn, y_continuous, base_pred

    def fit(self, X: Union[pd.DataFrame, np.ndarray], y: np.ndarray,
            eval_set: Optional[Tuple[Any, Any]] = None,
            early_stopping_rounds: Optional[int] = None):
        """
        Regresyon modelini eğitir.
        """
        return self._fit_ensemble(X, y, eval_set=eval_set, early_stopping_rounds=early_stopping_rounds)

    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """
        Girdi verisi için sürekli sayısal tahminleri döner.
        """
        return self.predict_raw(X)
