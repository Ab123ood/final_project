import numpy as np
import yaml
import os
from sklearn.preprocessing import MinMaxScaler
from typing import Dict, Tuple, List, Optional, Union
import tensorflow as tf
from .som_model import SOMModel
from .DBN import DBN
from utils.train import train
from utils.test import test
from .autoencoder import Autoencoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score,classification_report
from sklearn.utils.class_weight import compute_class_weight
import torch
import torch.nn as nn
class HybridModel:
    """Hybrid model combining SOM, DBN, and Autoencoder for cyber attack detection."""
    
    def __init__(self, config=None):
        """Initialize the hybrid model.
        
        Args:
            config (dict, optional): Configuration dictionary. If None, loads from config file.
        """
        if config is None:
            config = self._load_config()
            
        self.config = config
        self.som = None
        self.dbn = None
        self.dbn_model=None
        self.autoencoder = None
        self.input_dim = None
        self.num_classes = None
        self.best_params = None
        self.ae_weight = None
        self.som_weight = None
        self.threshold=None
        self.criterion=None
        self.history ={}
        self.scaler=MinMaxScaler(feature_range=(0,1))
        
    def _load_config(self):
        """Load configuration from config file."""
        config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 
                                 'config', 'config.yaml')
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config['model']
    
    def Compute_class_weight(self,y_train):
  
        class_weight = compute_class_weight(
            class_weight="balanced",
            classes=np.unique(y_train),
            y=y_train,
        )
        class_weight = torch.FloatTensor(class_weight)
        criterion = nn.CrossEntropyLoss()
        return criterion
    
    def build(self, input_dim: int):
        """Build the hybrid model components.
        
        Args:
            input_dim (int): Dimension of the input data
            num_classes (int): Number of output classes
        """
        self.input_dim = input_dim
        # self.num_classes = num_classes
        
        # Initialize models with default configs
        self.som = SOMModel(self.config['som'])
        self.dbn = DBN()
        self.autoencoder = Autoencoder(self.config['autoencoder'])
        self.ae_weight=self.config['HybridModel']['ae_weight']
        self.som_weight=self.config['HybridModel']['som_weight']
        # Build each component
        
        self.autoencoder.build(input_dim)
        # self.dbn(n_visible=input_dim)
        # DBN will be built after feature extraction
        
    def train(self, X_train: np.ndarray,X_train_normal:np.ndarray, y_train: np.ndarray, 
              X_val: np.ndarray = None,X_val_normal:np.ndarray=None, y_val: np.ndarray = None) -> Dict:
        """Train the hybrid model.
        
        Args:
            X_train: Training features
            X_train_normal: Training normal features
            y_train: Training labels
            X_val: Validation features
            X_val_normal: Validation normal features
            y_val: Validation labels
            
        Returns:
            Dictionary containing training history
        """
    
        
        # 1. Train Autoencoder for feature extraction
        print("Training Autoencoder...")
        ae_history = self.autoencoder.train(X_train_normal, X_val_normal)
        self.history['autoencoder'] = ae_history if hasattr(ae_history, 'history') else {}
        
        # 2. Extract features using Autoencoder
        print("Extracting features...")
        ae_features_train_normal = self.autoencoder.encode(X_train_normal)
        ae_features_val_normal = self.autoencoder.encode(X_val_normal)
        # 2. Train SOM for initial clustering
        print("Training SOM...")
        ae_features_train_normal_normalized = self.scaler.fit_transform(ae_features_train_normal)
        ae_features_val_normal_normalized = self.scaler.transform(ae_features_val_normal)
        self.som.build(ae_features_train_normal_normalized.shape[1])
        self.som.train(ae_features_train_normal_normalized)
        
                # Compute AE reconstruction scores on validation
        ae_scores_val = self.autoencoder.calculate_reconstruction_error(X_val_normal)
        
        # Compute SOM quantization error on validation
        som_qe_val = self.som.get_quantization_errors(ae_features_val_normal_normalized)
    
        # Combine scores
        combined_scores_val = self.ae_weight*ae_scores_val + self.som_weight*som_qe_val
        
        # Set threshold automatically (mean + 3*std)
        self.threshold = np.mean(combined_scores_val) + 3*np.std(combined_scores_val)
        print(f"[HybridModel] Threshold set to: {self.threshold:.4f}")
        
        print("Training DBN...")
        self.dbn=DBN(n_visible=self.input_dim,n_classes=np.unique(y_train).shape[0])
        self.dbn_model = self.dbn.fit(X_train, y_train)
        self.criterion=self.Compute_class_weight(y_train)
        self.history['dbn'] = train(self.dbn_model,self.criterion, X_train, y_train,X_val,y_val, self.config['dbn']['num_epochs_fin'], "cpu")
        
        
        
        
        

        return self.som ,self.autoencoder, self.dbn_model
    

    
    def predict(self, X: np.ndarray,y:np.ndarray ) -> np.ndarray:
        """Make predictions using the hybrid model.
        
        Args:
            X: Input data
            
        Returns:
            Predicted class probabilities
        """
        # Encode input data using Autoencoder
        ae_scores = self.autoencoder.calculate_reconstruction_error(X)
                
                # SOM quantization error
        ae_features = self.autoencoder.encode(X)
        ae_features_normalized = self.scaler.transform(ae_features)
        som_qe = self.som.get_quantization_errors(ae_features_normalized)
        
        # Combined score
        combined_scores = self.ae_weight*ae_scores + self.som_weight*som_qe
        
        # Predict anomalies
        predictions = (combined_scores >= self.threshold).astype(int)
       
        self.history['dbn']=test(self.dbn_model, self.criterion, X, y, "cpu")
        dbn_prd = self.history['dbn']["test"]["output_pred"]
        return predictions, combined_scores, ae_scores, som_qe,dbn_prd
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Evaluate the model on test data.
        
        Args:
            X: Test features
            y: True labels
            
        Returns:
            Dictionary of evaluation metrics
        """
       
        
        predictions, combined_scores, ae_scores, som_qe = self.predict(X,y)
  
        print(classification_report(y, predictions))
        print("accuracy:", accuracy_score(y, predictions))
        print("precision:", precision_score(y, predictions, average='weighted'))
        print("recall:", recall_score(y, predictions, average='weighted'))
        print("f1:", f1_score(y, predictions, average='weighted'))
        dbn_pred = self.history['dbn']['train']['output_pred']
        print("Training Set -- Classification Report", end="\n\n")
        print(classification_report(y, dbn_pred))
        
        return predictions, combined_scores, ae_scores, som_qe,dbn_pred
        
    
    
    def save_model(self, directory: str):
        """Save the hybrid model to disk.
        
        Args:
            directory: Directory to save the model
        """
        os.makedirs(directory, exist_ok=True)
        
        # Save individual components
        self.som.save_model(os.path.join(directory, 'som_model.pkl'))
        self.dbn.save_model(os.path.join(directory, 'dbn_model.h5'))
        self.autoencoder.save_model(os.path.join(directory, 'autoencoder'))
        
        # Save configuration
        config_path = os.path.join(directory, 'config.yaml')
        with open(config_path, 'w') as f:
            yaml.dump({
                'input_dim': self.input_dim,
                'num_classes': self.num_classes,
                'best_params': self.best_params or {}
            }, f)
    
    @classmethod
    def load_model(cls, directory: str, config: Dict = None):
        """Load a hybrid model from disk.
        
        Args:
            directory: Directory containing the saved model
            config: Configuration dictionary
            
        Returns:
            Loaded hybrid model instance
        """
        # Create model instance
        model = cls(config)
        
        # Load configuration
        config_path = os.path.join(directory, 'config.yaml')
        with open(config_path, 'r') as f:
            model_config = yaml.safe_load(f)
        
        # Set model properties
        model.input_dim = model_config['input_dim']
        model.num_classes = model_config['num_classes']
        model.best_params = model_config.get('best_params')
        
        # Load individual components
        model.som = SOMModel.load_model(os.path.join(directory, 'som_model.pkl'))
        model.dbn = DBNModel.load_model(os.path.join(directory, 'dbn_model.h5'))
        model.autoencoder = Autoencoder.load_model(os.path.join(directory, 'autoencoder'))
        
        return model
