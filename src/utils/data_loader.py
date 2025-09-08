import os
import pandas as pd
import numpy as np
import yaml
from pathlib import Path
from typing import Dict, Tuple, Optional, Union, Callable
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import joblib
import json

class DataLoader:
    """
    A class for loading and preprocessing cybersecurity datasets.
    
    This class handles loading of train/val/test splits and provides methods for
    data normalization and feature scaling.
    
    Attributes:
        dataset_name (str): Name of the dataset (e.g., 'NSL-KDD', 'CICIoT2023')
        data_dir (str): Path to the processed data directory
        scaler: Scaler object for feature normalization
        splits (dict): Dictionary containing loaded data splits
    """
    
    def __init__(self, dataset_name: str = "NSL-KDD", 
                 config_path: Optional[str] = None,
                 scaler_type: str = "minmax"):
        """
        Initialize the DataLoader.
        
        Args:
            dataset_name: Name of the dataset to load
            config_path: Path to the config file (default: None, will look in config/)
            scaler_type: Type of scaler to use ('minmax' or 'standard')
        """
        self.dataset_name = dataset_name
        self.scaler_type = scaler_type
        self.scaler = None
        self.splits = {}
        self.feature_names = []
        self.label_mappings = {}
        
        # Load configuration
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 
                'config', 'config.yaml'
            )
            
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Config file not found at: {config_path}")
            
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
            
        if dataset_name not in self.config:
            raise ValueError(f"Dataset '{dataset_name}' not found in config. "
                           f"Available datasets: {list(self.config.keys())}")
        
        # Set up paths
        self._setup_paths()
        
        # Initialize scaler
        self._init_scaler()

        # Load any available metadata (feature names, label encoders mappings)
        self._load_metadata()
    
    def _setup_paths(self) -> None:
        """Set up file paths based on configuration."""
        dataset_config = self.config[self.dataset_name]
        common_config = self.config.get('common', {})

        # Project root: <repo>/ (three levels up from this file)
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))

        # Get configured data_path; default to RAW dir so processed is a sibling
        configured_path = dataset_config.get(
            'data_path',
            os.path.join(common_config.get('base_path', './data'), self.dataset_name, 'raw')
        )

        # If relative, make it relative to project root (not current working dir)
        if not os.path.isabs(configured_path):
            configured_path = os.path.normpath(os.path.join(project_root, configured_path))

        # Base dir points to RAW directory
        self.base_dir = os.path.abspath(configured_path)

        # Processed directory is sibling of RAW
        self.processed_dir = os.path.join(os.path.dirname(self.base_dir), 'processed')
        
        # Ensure processed directory exists (created by preprocessing step)
        os.makedirs(self.processed_dir, exist_ok=True)
    
    def _init_scaler(self) -> None:
        """Initialize the feature scaler."""
        if self.scaler_type == "standard":
            self.scaler = StandardScaler()
        else:
            self.scaler = MinMaxScaler(feature_range=(0, 1))

    def _load_metadata(self) -> None:
        """Attempt to load feature names and label mappings JSONs from processed root."""
        try:
            feature_names_path = os.path.join(self.processed_dir, 'feature_names.json')
            label_mappings_path = os.path.join(self.processed_dir, 'label_mappings.json')
            if os.path.exists(feature_names_path):
                with open(feature_names_path, 'r', encoding='utf-8') as f:
                    self.feature_names = json.load(f)
            if os.path.exists(label_mappings_path):
                with open(label_mappings_path, 'r', encoding='utf-8') as f:
                    self.label_mappings = json.load(f)
        except Exception as e:
            print(f"[WARNING] Failed to load metadata JSONs: {e}")
    
    def _load_split(self, split: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Load a single data split (train/val/test).
        
        Args:
            split: Split to load ('train', 'val', or 'test')
            
        Returns:
            Tuple containing (features, normal_features, labels, binary_labels)
        """
        split_dir = os.path.join(self.processed_dir, split)
        
        if not os.path.exists(split_dir):
            print(f"[WARNING] {split} directory not found: {split_dir}")
            return None, None, None, None
            
        try:
            features_path = os.path.join(split_dir, f"{split}_features.pkl")
            normal_path = os.path.join(split_dir, f"{split}_normal_features.pkl")
            labels_path = os.path.join(split_dir, f"{split}_labels.pkl")
            binary_path = os.path.join(split_dir, f"{split}_labels_binary.pkl")
            
            features = pd.read_pickle(features_path).values if os.path.exists(features_path) else None
            normal_features = pd.read_pickle(normal_path).values if os.path.exists(normal_path) else None
            labels = pd.read_pickle(labels_path).values if os.path.exists(labels_path) else None
            binary_labels = pd.read_pickle(binary_path).values if os.path.exists(binary_path) else None
            
            return features, normal_features, labels, binary_labels
            
        except Exception as e:
            print(f"[ERROR] Error loading {split} data: {str(e)}")
            return None, None, None, None
    
    def load_data(self) -> None:
        """Load all data splits (train, validation, test)."""
        self.splits = {
            'train': self._load_split('train'),
            'val': self._load_split('val'),
            'test': self._load_split('test')
        }
        
        # Print data shapes
        for split, (X, X_norm, y, y_bin) in self.splits.items():
            if X is not None:
                print(f"{split.capitalize()} data: {X.shape} features, "
                      f"{y.shape if y is not None else 0} labels")
    
    def normalize(self, fit: bool = True, save_scaler: bool = False) -> None:
        """
        Normalize the features using the specified scaler.
        By default, fits on training data, then transforms all splits.
        If `fit=False`, requires a pre-fitted scaler (e.g., loaded from disk).
        """
        if 'train' not in self.splits or self.splits['train'][0] is None:
            raise ValueError("Training data not loaded. Call load_data() first.")
        
        # Fit on training data if requested or scaler not yet fitted
        if fit or not self.is_scaler_fitted():
            X_train = self.splits['train'][0]
            self.scaler.fit(X_train)
        
        # Transform all splits
        for split in self.splits:
            if self.splits[split][0] is not None:
                X, X_norm, y, y_bin = self.splits[split]
                X_scaled = self.scaler.transform(X)
                X_norm_scaled = self.scaler.transform(X_norm) if X_norm is not None else None
                self.splits[split] = (X_scaled, X_norm_scaled, y, y_bin)

        # Optionally save the fitted scaler
        if save_scaler and self.is_scaler_fitted():
            self.save_scaler()
    
    def get_data(self, split: str = 'all') -> Dict[str, Tuple]:
        """
        Get the loaded data.
        
        Args:
            split: Which split to return ('train', 'val', 'test', or 'all')
            
        Returns:
            Dictionary containing the requested data splits
        """
        if split == 'all':
            return self.splits
        elif split in self.splits:
            return {split: self.splits[split]}
        else:
            raise ValueError(f"Invalid split: {split}. Must be one of: train, val, test, all")
    
    def get_scaler(self):
        """Get the fitted scaler object."""
        return self.scaler
    
    def is_scaler_fitted(self) -> bool:
        """Return True if the scaler appears to be fitted."""
        if self.scaler is None:
            return False
        # Both MinMaxScaler and StandardScaler define n_features_in_ after fit
        return hasattr(self.scaler, 'n_features_in_')

    def save_scaler(self, filepath: Optional[Union[str, Path]] = None) -> str:
        """
        Persist the fitted scaler to disk using joblib.
        If no filepath is provided, saves under the processed_dir with a standard name.
        Returns the path where the scaler was saved.
        """
        if not self.is_scaler_fitted():
            raise RuntimeError("Scaler is not fitted. Call normalize(fit=True) or fit the scaler before saving.")
        if filepath is None:
            filename = f"{self.dataset_name}_{self.scaler_type}_scaler.joblib"
            filepath = os.path.join(self.processed_dir, filename)
        os.makedirs(os.path.dirname(str(filepath)), exist_ok=True)
        joblib.dump(self.scaler, str(filepath))
        print(f"[INFO] Scaler saved to: {filepath}")
        return str(filepath)

    def load_scaler(self, filepath: Union[str, Path]) -> None:
        """Load a pre-fitted scaler from disk and set it on this DataLoader."""
        if not os.path.exists(str(filepath)):
            raise FileNotFoundError(f"Scaler file not found: {filepath}")
        self.scaler = joblib.load(str(filepath))
        print(f"[INFO] Scaler loaded from: {filepath}")

    def get_transformer(self) -> Callable[[np.ndarray], np.ndarray]:
        """
        Return a callable that applies the scaler transform to a numpy array.
        Useful for production inference pipelines.
        """
        if not self.is_scaler_fitted():
            raise RuntimeError("Scaler is not fitted. Fit or load the scaler first.")
        return lambda X: self.scaler.transform(X)
    
    def get_feature_names(self) -> list:
        """Get the feature names if available (loaded from feature_names.json)."""
        return list(self.feature_names) if isinstance(self.feature_names, list) else []
    
    def get_class_names(self) -> list:
        """Get class names if available (first mapping from label_mappings.json)."""
        if isinstance(self.label_mappings, dict) and len(self.label_mappings) > 0:
            # pick the first mapping as class mapping if target not specified
            first_key = next(iter(self.label_mappings.keys()))
            mapping = self.label_mappings.get(first_key, {})
            return list(mapping.keys())
        return []

    def get_label_mappings(self) -> dict:
        """Return the loaded label mappings dictionary."""
        return self.label_mappings if isinstance(self.label_mappings, dict) else {}
