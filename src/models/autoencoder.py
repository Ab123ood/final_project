import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import yaml
import os
from typing import Dict, Any, Optional, Union, Tuple

from .model_interface import ModelInterface

class Autoencoder(ModelInterface):
    """Autoencoder implementation for dimensionality reduction and feature extraction."""
    
    def __init__(self, config=None):
        """Initialize the Autoencoder.
        
        Args:
            config (dict, optional): Configuration dictionary. If None, loads from config file.
        """
        if config is None:
            config = self._load_config()
            
        self.config = config
        self.encoder = None
        self.decoder = None
        self.autoencoder = None
        self.optimizer = Adam(learning_rate=config['learning_rate'])
        self.history = None
        
    def _load_config(self):
        """Load configuration from config file."""
        config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 
                                 'config', 'config.yaml')
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config['model']['autoencoder']
    
    def build(self, input_dim):
        """Build the autoencoder model.
        
        Args:
            input_dim (int): Dimension of the input data
        """
        # Input layer
        input_layer = Input(shape=(input_dim,))
        
        # Encoder (dynamic from config hidden_layers)
        hidden_layers = self.config.get('hidden_layers', [256, 128])
        x = input_layer
        for i, units in enumerate(hidden_layers, start=1):
            x = Dense(units, activation='relu', name=f'encoder_{i}')(x)
        encoded = Dense(self.config['encoding_dim'], activation='relu', name='encoding_layer')(x)
        
        # Decoder (mirror of encoder)
        y = encoded
        for j, units in enumerate(reversed(hidden_layers), start=1):
            y = Dense(units, activation='relu', name=f'decoder_{j}')(y)
        decoded = Dense(input_dim, activation='sigmoid', name='decoder_output')(y)
        
        # Autoencoder model
        self.autoencoder = Model(input_layer, decoded)
        
        # Encoder model
        self.encoder = Model(input_layer, encoded)
        
        # Decoder model
        encoded_input = Input(shape=(self.config['encoding_dim'],))
        # --- إعادة استخدام طبقات الـ decoder من النموذج الكامل بصورة ديناميكية ---
        z = encoded_input
        for k in range(1, len(hidden_layers) + 1):
            z = self.autoencoder.get_layer(f'decoder_{k}')(z)
        decoder_output_layer = self.autoencoder.get_layer('decoder_output')
        decoded_output = decoder_output_layer(z)
        self.decoder = Model(encoded_input, decoded_output)
        
        # Compile the autoencoder
        self.autoencoder.compile(optimizer=self.optimizer, loss='mse')
    
    def train(self, X_train: np.ndarray, y_train: Optional[np.ndarray] = None, **kwargs) -> Dict[str, Any]:
        """تدريب النموذج.
        
        Args:
            X_train: بيانات التدريب
            y_train: تسميات التدريب (غير مستخدمة في Autoencoder)
            **kwargs: معلمات إضافية مثل validation_data
            
        Returns:
            قاموس يحتوي على سجل التدريب
        """
        callbacks = []
        X_val = kwargs.get('validation_data', None)
        
        if X_val is not None:
            early_stop = EarlyStopping(
                monitor="val_loss",   
                patience=10,          
                restore_best_weights=True 
            )
            callbacks.append(early_stop)

        self.history = self.autoencoder.fit(
            X_train, X_train,
            epochs=self.config['epochs'],
            batch_size=self.config['batch_size'],
            validation_data=(X_val, X_val) if X_val is not None else None,
            callbacks=callbacks,
            verbose=1
        )
        return self.history
    
    def encode(self, X):
        """Encode input data to the latent space.
        
        Args:
            X (np.array): Input data
            
        Returns:
            np.array: Encoded data
        """
        return self.encoder.predict(X)
    
    def decode(self, encoded_data):
        """Decode data from the latent space.
        
        Args:
            encoded_data (np.array): Encoded data
            
        Returns:
            np.array: Decoded data
        """
        return self.decoder.predict(encoded_data)
    
    def reconstruct(self, X):
        """Reconstruct input data.
        
        Args:
            X (np.array): Input data
            
        Returns:
            np.array: Reconstructed data
        """
        return self.autoencoder.predict(X)
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """التنبؤ باستخدام النموذج.
        
        Args:
            X: بيانات الإدخال للتنبؤ
            
        Returns:
            التنبؤات
        """
        return self.reconstruct(X)
    
    def extract_features(self, X: np.ndarray) -> np.ndarray:
        """استخراج الميزات من البيانات باستخدام النموذج.
        
        Args:
            X: بيانات الإدخال
            
        Returns:
            الميزات المستخرجة
        """
        return self.encode(X)
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """تقييم النموذج.
        
        Args:
            X_test: بيانات الاختبار
            y_test: تسميات الاختبار (غير مستخدمة في Autoencoder)
            
        Returns:
            قاموس يحتوي على مقاييس التقييم
        """
        reconstruction_errors = self.calculate_reconstruction_error(X_test)
        return {
            'reconstruction_error_mean': np.mean(reconstruction_errors),
            'reconstruction_error_std': np.std(reconstruction_errors)
        }
    
    def calculate_reconstruction_error(self, X):
        """Calculate reconstruction error.
        
        Args:
            X (np.array): Input data
            
        Returns:
            float: Mean squared reconstruction error
        """
        X_reconstructed = self.reconstruct(X)
        return np.mean(np.power(X - X_reconstructed, 2), axis=1)
    
    def save(self, path: str) -> None:
        """حفظ النموذج إلى المسار المحدد.
        
        Args:
            path: مسار الحفظ
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.autoencoder.save(f"{path}_autoencoder.h5")
    
    def load(self, path: str) -> None:
        """تحميل النموذج من المسار المحدد.
        
        Args:
            path: مسار التحميل
        """
        # Check if path already ends with _autoencoder.h5 suffix
        if path.endswith('_autoencoder.h5'):
            file_path = path
        else:
            file_path = f"{path}_autoencoder.h5"
            
        # تحميل النموذج الكامل مع توفير الكائنات المخصصة
        custom_objects = {'mse': tf.keras.losses.MeanSquaredError()}
        self.autoencoder = tf.keras.models.load_model(
            file_path,
            custom_objects=custom_objects
        )
        
        # إعادة بناء نموذج Encoder
        input_layer = self.autoencoder.input
        encoded_layer = self.autoencoder.get_layer('encoding_layer').output
        self.encoder = tf.keras.models.Model(input_layer, encoded_layer)
        
        # إعادة بناء نموذج Decoder
        encoding_dim = self.config['encoding_dim']
        encoded_input = tf.keras.layers.Input(shape=(encoding_dim,))
        
        # استخدام hidden_layers من الإعدادات لبناء الديكودر ديناميكياً
        hidden_layers = self.config.get('hidden_layers', [256, 128])
        z = encoded_input
        for k in range(1, len(hidden_layers) + 1):
            z = self.autoencoder.get_layer(f'decoder_{k}')(z)
        decoder_output_layer = self.autoencoder.get_layer('decoder_output')
        decoded_output = decoder_output_layer(z)
        self.decoder = tf.keras.models.Model(encoded_input, decoded_output)
        
    # الطريقة القديمة للتوافق مع الكود القديم
    def save_model(self, filepath):
        """Save the autoencoder model to a file.
        
        Args:
            filepath (str): Base path to save the models (without extension)
        """
        self.save(filepath)
    
    @classmethod
    def load_model(cls, filepath, config=None):
        """Load an autoencoder model from files."""
        instance = cls(config)
        instance.load(filepath)
        return instance
        
        return instance
