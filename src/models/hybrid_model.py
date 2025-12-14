import os
import json
import copy
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union

import numpy as np
import torch
import torch.nn as nn
import yaml
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, classification_report, f1_score,
    precision_score, recall_score, confusion_matrix
)
from sklearn.preprocessing import MinMaxScaler
from sklearn.utils.class_weight import compute_class_weight
import joblib

from .autoencoder import Autoencoder
from .DBN import DBN
from .som_model import SOMModel
from .model_interface import ModelInterface
from src.optimization.pso_optimizer import PSOOptimizer, ParameterRange

# Constants
DEFAULT_CONFIG_PATH = Path(__file__).parent.parent.parent / 'config' / 'config.yaml'
MODEL_SAVE_DIR = 'saved_models'
DEFAULT_AE_WEIGHT = 0.8
DEFAULT_SOM_WEIGHT = 0.2

# Custom YAML handlers for numpy types
def setup_yaml_handlers():
    """Setup custom YAML handlers for numpy types."""
    def numpy_float_constructor(loader, node):
        value = loader.construct_scalar(node)
        try:
            return float(value) if value is not None else None
        except (ValueError, TypeError):
            return None
    
    def numpy_int_constructor(loader, node):
        value = loader.construct_scalar(node)
        try:
            return int(value) if value is not None else None
        except (ValueError, TypeError):
            return None
    
    def numpy_array_constructor(loader, node):
        try:
            return np.array(loader.construct_sequence(node))
        except (ValueError, TypeError):
            return None
    
    # Add constructors to SafeLoader
    yaml.SafeLoader.add_constructor('tag:yaml.org,2002:python/object/apply:numpy.core.multiarray.scalar', 
                                   numpy_float_constructor)
    yaml.SafeLoader.add_constructor('tag:yaml.org,2002:python/object/apply:numpy.dtype',
                                   lambda loader, node: None)
    yaml.SafeLoader.add_constructor('tag:yaml.org,2002:python/object/apply:numpy.ndarray',
                                   numpy_array_constructor)

# Setup YAML handlers when module is imported
setup_yaml_handlers()

class HybridModel(ModelInterface):
    """
    Hybrid model combining Self-Organizing Maps (SOM), Deep Belief Networks (DBN),
    and Autoencoder for cyber attack detection.
    
    This model combines unsupervised feature learning from SOM and Autoencoder with
    the discriminative power of DBN for improved anomaly detection.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        """Initialize the hybrid model.
        
        Args:
            config: Configuration dictionary containing model parameters.
                   If None, loads from default config file.
                   
        Raises:
            FileNotFoundError: If config file is not found
            yaml.YAMLError: If config file has invalid YAML syntax
        """
        self.config = self._load_config() if config is None else config
        self._initialize_components()
        
    def _initialize_components(self) -> None:
        """Initialize model components with default values."""
        self.som: Optional[SOMModel] = None
        self.dbn: Optional[DBN] = None
        self.autoencoder: Optional[Autoencoder] = None
        self.input_dim: Optional[int] = None
        self.num_classes: Optional[int] = None
        self.best_params: Dict[str, Any] = {}
        self.ae_weight: float = self.config.get('HybridModel', {}).get('ae_weight', DEFAULT_AE_WEIGHT)
        self.som_weight: float = self.config.get('HybridModel', {}).get('som_weight', DEFAULT_SOM_WEIGHT)
        self.threshold: Optional[float] = None
        self.criterion: Optional[torch.nn.Module] = None
        self.history: Dict[str, Any] = {}
        self.scaler: MinMaxScaler = MinMaxScaler(feature_range=(0, 1))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _default_search_space(self) -> Dict[str, ParameterRange]:
        """Build default PSO search ranges around current configuration."""
        som_cfg = self.config.get('som', {})
        ae_cfg = self.config.get('autoencoder', {})
        dbn_cfg = self.config.get('dbn', {})

        return {
            'som_sigma': ParameterRange(0.1, max(0.2, float(som_cfg.get('sigma', 1.0)) * 2)),
            'som_learning_rate': ParameterRange(0.01, max(0.02, float(som_cfg.get('learning_rate', 0.1)) * 1.5)),
            'ae_learning_rate': ParameterRange(1e-5, max(1e-5, float(ae_cfg.get('learning_rate', 1e-3)))),
            'ae_encoding_dim': ParameterRange(8, max(16.0, float(ae_cfg.get('encoding_dim', 32))), int),
            'dbn_lr_fin': ParameterRange(1e-6, max(1e-5, float(dbn_cfg.get('lr_fin', 1e-4)))),
        }
        
    def _convert_to_serializable(self, obj: Any) -> Any:
        """Convert numpy types to Python native types for serialization."""
        if hasattr(obj, 'item'):
            return obj.item()
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (list, tuple)):
            return [self._convert_to_serializable(item) for item in obj]
        elif isinstance(obj, dict):
            return {k: self._convert_to_serializable(v) for k, v in obj.items()}
        return obj

    def _apply_particle_to_config(self, config: Dict[str, Any], particle: Dict[str, Any]) -> Dict[str, Any]:
        """Map PSO particle values back into a config dictionary."""
        config = copy.deepcopy(config)
        config.setdefault('som', {})
        config.setdefault('autoencoder', {})
        config.setdefault('dbn', {})

        if 'som_sigma' in particle:
            config['som']['sigma'] = particle['som_sigma']
        if 'som_learning_rate' in particle:
            config['som']['learning_rate'] = particle['som_learning_rate']
        if 'ae_learning_rate' in particle:
            config['autoencoder']['learning_rate'] = particle['ae_learning_rate']
        if 'ae_encoding_dim' in particle:
            config['autoencoder']['encoding_dim'] = int(particle['ae_encoding_dim'])
        if 'dbn_lr_fin' in particle:
            config['dbn']['lr_fin'] = particle['dbn_lr_fin']

        return config

    def save(self, path: str) -> None:
        """
        حفظ النموذج إلى المسار المحدد.
        
        Args:
            path: مسار الحفظ
        """
        directory = Path(path)
        directory.mkdir(parents=True, exist_ok=True)
        
        # حفظ الإعدادات باستخدام JSON
        config_to_save = {
            'input_dim': self.input_dim,
            'num_classes': self.num_classes,
            'ae_weight': self.ae_weight,
            'som_weight': self.som_weight,
            'threshold': self._convert_to_serializable(self.threshold),
            'best_params': self._convert_to_serializable(self.best_params),
            'config': self._convert_to_serializable(self.config)
        }
        with open(directory / 'hybrid_config.json', 'w') as f:
            json.dump(config_to_save, f, indent=4)
        
        # حفظ المكونات الفردية
        if self.autoencoder:
            self.autoencoder.save(str(directory / 'autoencoder_model'))
        if self.som:
            self.som.save(str(directory / 'som_model.pkl'))
        if self.dbn:
            # Use DBN's save_model API
            self.dbn.save_model(str(directory / 'dbn_model.pt'))
            
        print(f"[HybridModel] Model successfully saved to {directory.absolute()}")
            
        # حفظ مقياس الميزات إذا كان متاحًا
        try:
            if hasattr(self.scaler, 'n_features_in_'):
                joblib.dump(self.scaler, str(directory / 'ae_feature_scaler.joblib'))
                print(f"[HybridModel] AE feature scaler saved to {directory / 'ae_feature_scaler.joblib'}")
            else:
                print("[HybridModel] AE feature scaler not fitted; skipping scaler save.")
        except Exception as e:
            print(f"[HybridModel][WARN] Failed to save AE feature scaler: {e}")
    
    def load(self, path: str) -> None:
        """
        تحميل النموذج من المسار المحدد.
        
        Args:
            path: مسار التحميل
        """
        directory = Path(path)
        if not directory.exists():
            raise FileNotFoundError(f"Model directory not found: {directory}")
        
        # تحميل إعدادات النموذج الهجين
        with open(directory / 'hybrid_config.json', 'r') as f:
            saved_meta = json.load(f)
        
        # تعييس الخصائص المحفوظة
        self.input_dim = saved_meta.get('input_dim')
        self.num_classes = saved_meta.get('num_classes')
        self.ae_weight = saved_meta.get('ae_weight', DEFAULT_AE_WEIGHT)
        self.som_weight = saved_meta.get('som_weight', DEFAULT_SOM_WEIGHT)
        self.threshold = saved_meta.get('threshold')
        self.best_params = saved_meta.get('best_params', {})
        
        # تحميل المكونات الفردية
        ae_path = directory / 'autoencoder_model_autoencoder.h5'
        if ae_path.exists():
            self.autoencoder = Autoencoder()
            self.autoencoder.load(str(directory / 'autoencoder_model'))
        
        som_path = directory / 'som_model.pkl_som.pkl'
        if som_path.exists():
            self.som = SOMModel()
            self.som.load(str(som_path))
            
        dbn_path = directory / 'dbn_model.pt'
        if dbn_path.exists():
            # Load DBN using its classmethod
            self.dbn = DBN.load_model(str(dbn_path), device=self.device.type if hasattr(self.device, 'type') else self.device)

        # تحميل مقياس الميزات إذا كان موجودًا
        scaler_path = directory / 'ae_feature_scaler.joblib'
        if scaler_path.exists():
            try:
                self.scaler = joblib.load(str(scaler_path))
                print(f"[HybridModel] AE feature scaler loaded from {scaler_path}")
            except Exception as e:
                print(f"[HybridModel][WARN] Failed to load AE feature scaler: {e}. Will proceed without fitted scaler.")
 
        if self.num_classes is not None:
            self.criterion = nn.CrossEntropyLoss()
            
        print(f"[HybridModel] Model successfully loaded from {directory.absolute()}")

    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from config file.
        
        Returns:
            Dictionary containing model configuration.
            
        Raises:
            FileNotFoundError: If config file is not found
            yaml.YAMLError: If config file has invalid YAML syntax
        """
        try:
            config_path = Path(__file__).parent.parent.parent / 'config' / 'config.yaml'
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            return config.get('model', {})
        except FileNotFoundError as e:
            raise FileNotFoundError(f"Configuration file not found at {config_path}") from e
        except yaml.YAMLError as e:
            raise yaml.YAMLError(f"Error parsing YAML configuration: {e}") from e
    
    def _compute_class_weight(self, y_train: np.ndarray) -> torch.nn.Module:
        """Compute class weights for imbalanced datasets.
        
        Args:
            y_train: Training labels as a numpy array
            
        Returns:
            Initialized CrossEntropyLoss criterion with computed class weights
            
        Raises:
            ValueError: If y_train is empty or contains invalid values
        """
        if not isinstance(y_train, np.ndarray) or len(y_train) == 0:
            raise ValueError("y_train must be a non-empty numpy array")
            
        try:
            classes = np.unique(y_train)
            if len(classes) < 2:
                raise ValueError("At least two classes are required")
                
            class_weights = compute_class_weight(
                class_weight="balanced",
                classes=classes,
                y=y_train,
            )
            # Create weight tensor on the correct device to avoid CPU/CUDA mismatch
            class_weight = torch.FloatTensor(class_weights)
            return nn.CrossEntropyLoss()
            
        except Exception as e:
            raise ValueError(f"Error computing class weights: {e}") from e
    
    def build(self, input_dim: int, num_classes: Optional[int] = None) -> None:
        """Build the hybrid model components.
        
        Args:
            input_dim: Dimension of the input data
            num_classes: Number of classes for classification
            
        Raises:
            ValueError: If input_dim is not a positive integer
            RuntimeError: If model components fail to initialize
        """
        if not isinstance(input_dim, int) or input_dim <= 0:
            raise ValueError(f"input_dim must be a positive integer, got {input_dim}")
            
        self.input_dim = input_dim
        self.num_classes = num_classes
        
        try:
            # Initialize models with configs
            som_config = self.config.get('som', {})
            ae_config = self.config.get('autoencoder', {})
            dbn_config = self.config.get('dbn', {})
            
            self.som = SOMModel(som_config)
            
            # Use provided num_classes or default to 2
            n_classes = num_classes if num_classes is not None else dbn_config.get('n_classes', 2)
            self.dbn = DBN(n_visible=self.input_dim, n_classes=n_classes)
            
            self.autoencoder = Autoencoder(ae_config)
            
            # Get weights from config or use defaults
            hybrid_config = self.config.get('HybridModel', {})
            self.ae_weight = float(hybrid_config.get('ae_weight', DEFAULT_AE_WEIGHT))
            self.som_weight = float(hybrid_config.get('som_weight', DEFAULT_SOM_WEIGHT))
            
            # Validate weights
            if not (0 <= self.ae_weight <= 1) or not (0 <= self.som_weight <= 1):
                raise ValueError("Weights must be between 0 and 1")
                
            # Build autoencoder
            self.autoencoder.build(input_dim)
            
        except Exception as e:
            raise RuntimeError(f"Failed to build model components: {e}") from e

    def optimize_with_pso(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        search_space: Optional[Dict[str, ParameterRange]] = None,
        n_particles: Optional[int] = None,
        n_iterations: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Tune SOM/AE/DBN hyperparameters using Particle Swarm Optimization.

        The fitness function maximizes macro F1 on the provided validation set
        (implemented as minimizing the negative F1).
        """
        if y_train is None or y_val is None:
            raise ValueError("y_train and y_val must be provided for PSO optimization")

        pso_cfg = self.config.get('pso', {})
        search_space = search_space or self._default_search_space()
        optimizer = PSOOptimizer(
            search_space,
            n_particles=n_particles or pso_cfg.get('n_particles', 10),
            n_iterations=n_iterations or pso_cfg.get('n_iterations', 20),
            inertia=pso_cfg.get('w', 0.5),
            cognitive=pso_cfg.get('c1', 1.0),
            social=pso_cfg.get('c2', 2.0),
        )

        def fitness(particle: Dict[str, Any]) -> float:
            cfg = self._apply_particle_to_config(self.config, particle)
            candidate = HybridModel(config=cfg)
            candidate.build(input_dim=X_train.shape[1], num_classes=len(np.unique(y_train)))

            normal_train = X_train[y_train == 0] if len(y_train.shape) == 1 else X_train
            normal_val = X_val[y_val == 0] if len(y_val.shape) == 1 else X_val

            try:
                candidate.train(
                    X_train,
                    y_train,
                    X_train_normal=normal_train,
                    X_val=X_val,
                    X_val_normal=normal_val,
                    y_val=y_val,
                )
                preds = candidate.predict(X_val)
                score = f1_score(y_val, preds, average='macro')
                return -float(score)
            except Exception as exc:
                print(f"[PSO][WARN] candidate failed with {exc}; assigning poor fitness")
                return math.inf

        best_params, history = optimizer.optimize(fitness)
        if best_params:
            self.best_params = best_params
            self.config = self._apply_particle_to_config(self.config, best_params)
        self.history['pso'] = {'best_score': optimizer.global_best_score, 'history': history}
        return {'best_params': best_params, 'history': history}
        
    def train(
        self,
        X_train: np.ndarray,
        y_train: Optional[np.ndarray] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """تدريب النموذج الهجين بجميع مكوناته.
        
        تتكون عملية التدريب من:
        1. تدريب الترميز التلقائي على البيانات الطبيعية
        2. تدريب SOM على الميزات المشفرة الطبيعية
        3. تدريب DBN على مجموعة البيانات الكاملة
        
        Args:
            X_train: بيانات التدريب (مجموعة البيانات الكاملة)
            y_train: تسميات التدريب (اختياري)
            **kwargs: معلمات إضافية تشمل:
                X_train_normal: بيانات التدريب الطبيعية (العينات الطبيعية فقط)
                X_val: بيانات التحقق (مجموعة البيانات الكاملة)
                X_val_normal: بيانات التحقق الطبيعية (العينات الطبيعية فقط)
                y_val: تسميات التحقق
            
        Returns:
            قاموس يحتوي على سجل التدريب لجميع المكونات
            
        Raises:
            ValueError: إذا كانت بيانات الإدخال غير صالحة أو لم يتم بناء النماذج
            RuntimeError: إذا فشل التدريب في أي مرحلة
        """
        # استخراج المعلمات الإضافية من kwargs
        X_train_normal = kwargs.get('X_train_normal')
        X_val = kwargs.get('X_val')
        X_val_normal = kwargs.get('X_val_normal')
        y_val = kwargs.get('y_val')
        
        # Input validation
        self._validate_training_inputs(
            X_train, X_train_normal, y_train, X_val, X_val_normal, y_val
        )
        
        try:
            # Set num_classes if not already set
            if self.num_classes is None:
                self.num_classes = len(np.unique(y_train))
            
            # 1. Train Autoencoder on normal data
            print("\n[1/3] Training Autoencoder...")
            ae_history = self.autoencoder.train(
                X_train_normal,
                X_val=X_val_normal
            )
            self.history['autoencoder'] = ae_history.history if hasattr(ae_history, 'history') else {}
            
            # 2. Train SOM on encoded normal features
            print("\n[2/3] Training SOM on encoded features...")
            self._train_som(X_train_normal, X_val_normal)
            
            # 3. Train DBN on full dataset
            print("\n[3/3] Training Deep Belief Network...")
            self._train_dbn(X_train, y_train, X_val, y_val)
            
            return self.history
            
        except Exception as e:
            raise RuntimeError(f"Training failed: {e}") from e
    
    def _validate_training_inputs(
        self,
        X_train: np.ndarray,
        X_train_normal: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray],
        X_val_normal: Optional[np.ndarray],
        y_val: Optional[np.ndarray],
    ) -> None:
        """Validate training inputs."""
        if not all(isinstance(x, np.ndarray) for x in [X_train, X_train_normal, y_train]):
            raise ValueError("X_train, X_train_normal, and y_train must be numpy arrays")
            
        if X_val is not None and not isinstance(X_val, np.ndarray):
            raise ValueError("X_val must be a numpy array or None")
            
        if X_val_normal is not None and not isinstance(X_val_normal, np.ndarray):
            raise ValueError("X_val_normal must be a numpy array or None")
            
        if y_val is not None and not isinstance(y_val, np.ndarray):
            raise ValueError("y_val must be a numpy array or None")
            
        if X_train.shape[0] != len(y_train):
            raise ValueError("X_train and y_train must have the same number of samples")
            
        if X_val is not None and y_val is not None and X_val.shape[0] != len(y_val):
            raise ValueError("X_val and y_val must have the same number of samples")
    
    def _train_som(
        self,
        X_train_normal: np.ndarray,
        X_val_normal: Optional[np.ndarray] = None,
    ) -> None:
        """Train SOM on encoded normal features."""
        # Encode normal data
        ae_features_train = self.autoencoder.encode(X_train_normal)
        
        # Scale features: fit_transform only on training data
        self.scaler.fit(ae_features_train)
        ae_features_train_scaled = self.scaler.transform(ae_features_train)
        
        # Build and train SOM
        self.som.build(ae_features_train_scaled.shape[1])
        self.som.train(ae_features_train_scaled)
        
        # Set threshold using validation data if available, otherwise use training data
        if X_val_normal is not None:
            self._set_anomaly_threshold(X_val_normal)
        else:
            print("No validation normal data provided for threshold setting. Using training data.")
            self._set_anomaly_threshold(X_train_normal)  # Use training data as fallback
    
    def _train_dbn(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> None:
        """Train DBN on the full dataset."""
        # Ensure DBN is built with correct dimensions if not already
        if self.dbn is None or self.dbn.n_visible != self.input_dim or self.dbn.n_classes != self.num_classes:
            self.dbn = DBN(n_visible=self.input_dim, n_classes=self.num_classes)

        # Compute class weights
        self.criterion = self._compute_class_weight(y_train)
        # Ensure criterion (and its weight tensor) are on the target device
        # self.criterion = self.criterion.to(self.device)
        
        # Train DBN
        dbn_config = self.config.get('dbn', {})
        num_epochs = dbn_config.get('num_epochs_fin', 50)
        
        # Move DBN model to the correct device
        self.dbn.fit(X_train, y_train)
        # self.dbn.to(self.device )

        self.history["dbn"] = self.dbn.train_model(
            criterion=self.criterion,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            num_epochs=num_epochs,
    
        )
    
    def _set_anomaly_threshold(self, X_data: np.ndarray) -> None:
        """Set anomaly detection threshold using provided data."""
        # Get autoencoder reconstruction errors
        ae_scores = self.autoencoder.calculate_reconstruction_error(X_data)
        
        # Get SOM quantization errors
        ae_features = self.autoencoder.encode(X_data)
        # Use transform if scaler is fitted; otherwise skip scaling with a warning
        if hasattr(self.scaler, 'n_features_in_'):
            ae_features_scaled = self.scaler.transform(ae_features)
        else:
            print("[HybridModel][WARN] AE feature scaler is not fitted during threshold setting; skipping scaling.")
            ae_features_scaled = ae_features
        
        som_scores = self.som.get_quantization_errors(ae_features_scaled)
        
        # Combine scores
        combined_scores = (self.ae_weight * ae_scores) + (self.som_weight * som_scores)
        
        # Calculate threshold (e.g., 95th percentile)
        self.threshold =  np.mean(combined_scores) + 2*np.std(combined_scores)
        print(f"Anomaly threshold set to: {self.threshold:.4f}")

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        التنبؤ باستخدام النموذج وفقًا لواجهة ModelInterface.
        
        Args:
            X: بيانات الإدخال للتنبؤ
            
        Returns:
            التنبؤات (تصنيف الهجمات)
        """
        # استدعاء طريقة التنبؤ الأصلية التي تعيد معلومات أكثر تفصيلاً
        _, attack_predictions, _ = self.predict_detailed(X)
        return attack_predictions
        
    def predict_detailed(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict anomalies and classify attacks with detailed output.
        
        Args:
            X: Input features for prediction
            
        Returns:
            Tuple of (anomaly_predictions, attack_predictions, combined_scores)
            
        Raises:
            RuntimeError: If models are not trained or threshold is not set
        """
        if self.autoencoder is None or self.som is None or self.dbn is None:
            raise RuntimeError("Models are not trained. Please train the model first.")
        if self.threshold is None:
            raise RuntimeError("Anomaly threshold is not set. Please train the model with validation data or set it manually.")
            
        # Determine device
       

        # 1. Anomaly Detection (Autoencoder + SOM)
        ae_scores = self.autoencoder.calculate_reconstruction_error(X)
        
        # Scale features using the fitted scaler
        ae_features = self.autoencoder.encode(X)
        if hasattr(self.scaler, 'n_features_in_'):
            ae_features_scaled = self.scaler.transform(ae_features)
        else:
            print("[HybridModel][WARN] AE feature scaler is not fitted during inference; skipping scaling.")
            ae_features_scaled = ae_features
        
        som_scores = self.som.get_quantization_errors(ae_features_scaled)
        
        combined_scores = (self.ae_weight * ae_scores) + (self.som_weight * som_scores)
        anomaly_predictions = (combined_scores > self.threshold).astype(int)
        
        # 2. Attack Classification (DBN)
        # Ensure DBN is in evaluation mode and predict attack types
        attack_predictions = self.dbn.predict(X)
            
        return anomaly_predictions, attack_predictions, combined_scores

    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        y_binary_test: np.ndarray,  # Assuming this is 0 for normal, 1 for attack
    ) -> Dict[str, Any]:
        """Evaluate the hybrid model.
        
        Args:
            X_test: Test features
            y_test: True labels for attack classification (multi-class)
            y_binary_test: True binary labels (0: normal, 1: attack)
            
        Returns:
            Dictionary containing evaluation metrics.
            
        Raises:
            RuntimeError: If models are not trained or threshold is not set
        """
        if self.autoencoder is None or self.som is None or self.dbn is None:
            raise RuntimeError("Models are not trained. Please train the model first.")
        if self.threshold is None:
            raise RuntimeError("Anomaly threshold is not set. Please train the model with validation data or set it manually.")
            
        print("\n[Evaluation] Evaluating Hybrid Model...")
        
        # Perform prediction
        anomaly_preds, attack_preds, combined_scores = self.predict_detailed(X_test)
        
        metrics = {}
        
        # Anomaly Detection Metrics (using y_binary_test)
        print("\n--- Anomaly Detection Metrics ---")
        metrics['anomaly_accuracy'] = accuracy_score(y_binary_test, anomaly_preds)
        metrics['anomaly_precision'] = precision_score(y_binary_test, anomaly_preds, zero_division=0)
        metrics['anomaly_recall'] = recall_score(y_binary_test, anomaly_preds, zero_division=0)
        metrics['anomaly_f1'] = f1_score(y_binary_test, anomaly_preds, zero_division=0)
        metrics['anomaly_confusion_matrix'] = confusion_matrix(y_binary_test, anomaly_preds).tolist()
        
        print(f"Accuracy (Anomaly): {metrics['anomaly_accuracy']:.4f}")
        print(f"Precision (Anomaly): {metrics['anomaly_precision']:.4f}")
        print(f"Recall (Anomaly): {metrics['anomaly_recall']:.4f}")
        print(f"F1-Score (Anomaly): {metrics['anomaly_f1']:.4f}")
        print("Confusion Matrix (Anomaly):\n", np.array(metrics['anomaly_confusion_matrix']))
        print("Classification Report (Anomaly):\n", classification_report(y_binary_test, anomaly_preds, zero_division=0))
        
        # Attack Classification Metrics (using y_test)
        print("\n--- Attack Classification Metrics ---")
        metrics['classification_accuracy'] = accuracy_score(y_test, attack_preds)
        metrics['classification_precision'] = precision_score(y_test, attack_preds, average='weighted', zero_division=0)
        metrics['classification_recall'] = recall_score(y_test, attack_preds, average='weighted', zero_division=0)
        metrics['classification_f1'] = f1_score(y_test, attack_preds, average='weighted', zero_division=0)
        metrics['classification_confusion_matrix'] = confusion_matrix(y_test, attack_preds).tolist()
        
        print(f"Accuracy (Classification): {metrics['classification_accuracy']:.4f}")
        print(f"Precision (Classification): {metrics['classification_precision']:.4f}")
        print(f"Recall (Classification): {metrics['classification_recall']:.4f}")
        print(f"F1-Score (Classification): {metrics['classification_f1']:.4f}")
        print("Confusion Matrix (Classification):\n", np.array(metrics['classification_confusion_matrix']))
        print("Classification Report (Classification):\n", classification_report(y_test, attack_preds, zero_division=0))
        
        return metrics
    
    def extract_features(self, X):
        # implement feature extraction
        return X  
    # =====================
    # Visualization helpers
    # =====================
    def plot_training_curves(self, save_dir: Optional[Union[str, Path]] = None) -> None:
        """Plot DBN training/validation loss and accuracy curves from `self.history`.

        Args:
            save_dir: Optional directory path to save figures. If None, figures are shown.
        """
        if 'dbn' not in self.history:
            print("No DBN training history available to plot.")
            return

        hist = self.history['dbn']
        train_loss = hist.get('train', {}).get('loss', [])
        val_loss = hist.get('valid', {}).get('loss', [])
        train_acc = hist.get('train', {}).get('accuracy', [])
        val_acc = hist.get('valid', {}).get('accuracy', [])

        epochs = range(1, max(len(train_loss), len(val_loss), len(train_acc), len(val_acc)) + 1)

        plt.figure(figsize=(12, 5))
        # Loss subplot
        plt.subplot(1, 2, 1)
        if train_loss:
            plt.plot(range(1, len(train_loss) + 1), train_loss, label='Train Loss')
        if val_loss:
            plt.plot(range(1, len(val_loss) + 1), val_loss, label='Val Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('DBN Loss')
        plt.legend()

        # Accuracy subplot
        plt.subplot(1, 2, 2)
        if train_acc:
            plt.plot(range(1, len(train_acc) + 1), train_acc, label='Train Acc')
        if val_acc:
            plt.plot(range(1, len(val_acc) + 1), val_acc, label='Val Acc')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.title('DBN Accuracy')
        plt.legend()

        plt.tight_layout()
        if save_dir is not None:
            save_path = Path(save_dir)
            save_path.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path / 'dbn_training_curves.png', dpi=150)
            plt.close()
            print(f"Saved: {save_path / 'dbn_training_curves.png'}")
        else:
            plt.show()

    def plot_evaluation(self,
                        X_test: np.ndarray,
                        y_test: np.ndarray,
                        y_binary_test: np.ndarray,
                        save_dir: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
        """Run evaluation then visualize confusion matrices and anomaly score histogram.

        Args:
            X_test: Test features
            y_test: Multi-class labels for attack classification
            y_binary_test: Binary labels for anomaly detection (0 normal, 1 attack)
            save_dir: Optional directory to save figures; if None, show inline

        Returns:
            The metrics dict returned by `evaluate()`
        """
        metrics = self.evaluate(X_test, y_test, y_binary_test)

        # Prepare save/show
        save_path = Path(save_dir) if save_dir is not None else None
        if save_path is not None:
            save_path.mkdir(parents=True, exist_ok=True)

        # Confusion matrices
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        cm_anom = np.array(metrics['anomaly_confusion_matrix'])
        sns.heatmap(cm_anom, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Normal', 'Attack'], yticklabels=['Normal', 'Attack'])
        plt.title('Anomaly Detection Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('True')

        plt.subplot(1, 2, 2)
        cm_cls = np.array(metrics['classification_confusion_matrix'])
        classes = [str(i) for i in range(cm_cls.shape[0])]
        sns.heatmap(cm_cls, annot=True, fmt='d', cmap='Greens',
                    xticklabels=classes, yticklabels=classes)
        plt.title('Attack Classification Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('True')

        plt.tight_layout()
        if save_path is not None:
            plt.savefig(save_path / 'confusion_matrices.png', dpi=150)
            plt.close()
            print(f"Saved: {save_path / 'confusion_matrices.png'}")
        else:
            plt.show()

        # Anomaly score distribution with threshold
        # Recompute scores to get distribution
        _, _, combined_scores = self.predict_detailed(X_test)
        plt.figure(figsize=(6, 4))
        plt.hist(combined_scores, bins=50, alpha=0.75, color='purple')
        if self.threshold is not None:
            plt.axvline(self.threshold, color='red', linestyle='--', label=f'Threshold: {self.threshold:.4f}')
        plt.title('Anomaly Score Distribution')
        plt.xlabel('Combined Score (AE*SOM)')
        plt.ylabel('Count')
        if self.threshold is not None:
            plt.legend()

        if save_path is not None:
            plt.savefig(save_path / 'anomaly_scores_hist.png', dpi=150)
            plt.close()
            print(f"Saved: {save_path / 'anomaly_scores_hist.png'}")
        else:
            plt.show()

        return metrics

    # def save(self, directory: Union[str, Path]) -> None:
    #     """
    #     Save the hybrid model to disk.
        
    #     Args:
    #         directory: Directory to save the model files
    #     """
    #     self.save(directory)

    # @classmethod
    # def load(cls, directory: Union[str, Path], config: Optional[Dict[str, Any]] = None) -> 'HybridModel':
        """
        Load a hybrid model from disk.
        
        Args:
            directory: Directory containing model files
            config: Optional configuration to override saved config
            
        Returns:
            Loaded HybridModel instance
        """
        model = cls(config)
        model.load(directory)
        return model