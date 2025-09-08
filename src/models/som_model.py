import numpy as np
from minisom import MiniSom
import yaml
import os
import matplotlib.pyplot as plt
from matplotlib import colors
from pylab import bone, pcolor, colorbar, plot, show
from sklearn.preprocessing import OneHotEncoder
import numpy as np
import pickle
from typing import Dict, Any, Optional, Union, Tuple, List

from .model_interface import ModelInterface

class SOMModel(ModelInterface):
    """Self-Organizing Map implementation for anomaly detection."""
    
    def __init__(self, config=None):
        """Initialize the SOM model.
        
        Args:
            config (dict, optional): Configuration dictionary. If None, loads from config file.
        """
        if config is None:
            config = self._load_config()
            
        self.config = config
        self.model = None
        self.one_hot_encoder = None 
        
    def _load_config(self):
        """Load configuration from config file."""
        config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 
                                 'config', 'config.yaml')
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config['model']['som']
        
    def build(self, input_dim):
        """Build the SOM model.
        
        Args:
            input_dim (int): Dimension of the input data
        """
        self.model = MiniSom(
            x=self.config['x'],
            y=self.config['y'],
            input_len=input_dim,
            sigma=self.config['sigma'],
            learning_rate=self.config['learning_rate'],
            random_seed=self.config['random_seed'],
            activation_distance='euclidean',
            neighborhood_function='gaussian',
            topology='rectangular',
        )
        
    def train(self, X_train: np.ndarray, y_train: Optional[np.ndarray] = None, **kwargs) -> Dict[str, Any]:
        """تدريب النموذج.
        
        Args:
            X_train: بيانات التدريب
            y_train: تسميات التدريب (غير مستخدمة في SOM)
            **kwargs: معلمات إضافية خاصة بالنموذج
            
        Returns:
            قاموس يحتوي على سجل التدريب
        """
        num_iteration = kwargs.get('num_iteration', None)
        if num_iteration is None:
            num_iteration = self.config['iterations']
            
        # Initialize weights
        self.model.random_weights_init(X_train)
        
        # Train the model
        self.model.train_batch(X_train, num_iteration, verbose=self.config['verbose'])
        
        # --- الجزء المعدل: تهيئة وتدريب OneHotEncoder ---
        # يتم تدريب المُرمّز مرة واحدة فقط بعد تدريب النموذج الرئيسي
        som_shape = self.model.get_weights().shape[:2]
        num_clusters = som_shape[0] * som_shape[1]
        
        # إنشاء مصفوفة تحتوي على جميع مؤشرات العناقيد الممكنة (من 0 إلى num_clusters-1)
        all_possible_clusters = np.arange(num_clusters).reshape(-1, 1)
        
        # إنشاء وتدريب المُرمّز
        self.one_hot_encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        self.one_hot_encoder.fit(all_possible_clusters)
        
        return {'iterations': num_iteration}

    def predict(self, X):
        """
        Get the one-hot encoded cluster features for each sample in X.
        
        Args:
            X (np.array): Input data
            
        Returns:
            np.array: One-hot encoded cluster features
        """
        if self.model is None or self.one_hot_encoder is None:
            raise RuntimeError("Model is not trained yet. Call train() before using predict().")

        # الحصول على إحداثيات النود الفائزة لكل عينة
        winner_coordinates = np.array([self.model.winner(x) for x in X])
        
        # تحويل إحداثيات الفائزين إلى cluster index وحيد لكل عينة
        som_shape = self.model.get_weights().shape[:2]
        cluster_indices = winner_coordinates[:, 0] * som_shape[1] + winner_coordinates[:, 1]
        
        # --- الجزء المعدل: استخدام المُرمّز المُدرَّب مسبقًا ---
        cluster_indices = cluster_indices.reshape(-1, 1)
        one_hot_features = self.one_hot_encoder.transform(cluster_indices)
        
        return one_hot_features

    def quantization_error(self, X):
        """Calculate the quantization error.
        
        Args:
            X (np.array): Input data
            
        Returns:
            float: Quantization error
        """
        return self.model.quantization_error(X)
    
    def get_quantization_errors(self, X):
        """Calculate quantization error for each sample.
        
        Args:
            X (np.array): Input data (n_samples, n_features)
            
        Returns:
            np.array: Quantization error for each sample (n_samples,)
        """
        if self.model is None:
            raise ValueError("Model has not been trained yet. Call train() first.")
        
        errors = np.zeros(len(X))
        for i, x in enumerate(X):
            winner = self.model.winner(x)
            winner_weights = self.model._weights[winner]
            errors[i] = np.linalg.norm(x - winner_weights)
        
        return errors
    
    def distance_map(self):
        """Get the distance map (U-Matrix) of the SOM.
        
        Returns:
            np.array: Distance map
        """
        return self.model.distance_map()
     
    def plot_u_matrix(self, ae_features_train, y_train_binary):
        """Plots the U-Matrix with markers for different classes."""
        bone()
        pcolor(self.model.distance_map().T)
        colorbar()
        markers = ['o', 's']
        colors = ['r', 'g']
        for i, x in enumerate(ae_features_train):
            w = self.model.winner(x)
            plot(w[0] + 0.5,
                 w[1] + 0.5,
                 markers[y_train_binary[i]],
                 markeredgecolor=colors[y_train_binary[i]],
                 markerfacecolor='None',
                 markersize=10,
                 markeredgewidth=2)
        show()

    def save(self, path: str) -> None:
        """حفظ النموذج إلى المسار المحدد.
        
        Args:
            path: مسار الحفظ
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        # حفظ قاموس يحتوي على النموذج والمُرمّز
        with open(f"{path}_som.pkl", 'wb') as f:
            data_to_save = {
                'model': self.model, 
                'encoder': self.one_hot_encoder
            }
            pickle.dump(data_to_save, f)
    
    def load(self, path: str) -> None:
        """تحميل النموذج من المسار المحدد.
        
        Args:
            path: مسار التحميل
        """
        # Check if path already ends with _som.pkl suffix
        if path.endswith('_som.pkl'):
            file_path = path
        else:
            file_path = f"{path}_som.pkl"
            
        with open(file_path, 'rb') as f:
            saved_data = pickle.load(f)
            self.model = saved_data['model']
            self.one_hot_encoder = saved_data['encoder']
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """تقييم النموذج.
        
        Args:
            X_test: بيانات الاختبار
            y_test: تسميات الاختبار
            
        Returns:
            قاموس يحتوي على مقاييس التقييم
        """
        quantization_errors = self.get_quantization_errors(X_test)
        return {
            'quantization_error_mean': np.mean(quantization_errors),
            'quantization_error_std': np.std(quantization_errors)
        }
    
    def extract_features(self, X: np.ndarray) -> np.ndarray:
        """استخراج الميزات من البيانات باستخدام النموذج.
        
        Args:
            X: بيانات الإدخال
            
        Returns:
            الميزات المستخرجة
        """
        return self.predict(X)
        
    # الطرق القديمة للتوافق مع الكود القديم
    def save_model(self, filepath):
        """Save the SOM model and the encoder to a file.
        
        Args:
            filepath (str): Path to save the model
        """
        self.save(filepath)
    
    @classmethod
    def load_model(cls, filepath, config=None):
        """Load a SOM model and encoder from a file.
        
        Args:
            filepath (str): Path to the saved model
            config (dict, optional): Configuration dictionary
            
        Returns:
            SOMModel: Loaded SOM model instance
        """
        som_instance = cls(config)
        som_instance.load(filepath)
        return som_instance
