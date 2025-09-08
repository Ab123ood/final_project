import os
import glob
import yaml
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, Union
from .data_loader import DataLoader

class DatasetLoader:
    """
    Unified loader and preprocessor for multiple cybersecurity datasets using config.yaml.
    
    This class handles loading and basic preprocessing of various cybersecurity datasets
    based on configuration provided in a YAML file.
    """
    
    def __init__(self, dataset_name: str, config_path: Optional[str] = None):
        """
        Initialize the dataset loader with the specified dataset and configuration.
        
        Args:
            dataset_name: Name of the dataset (e.g., 'CICIoT2023', 'NSL-KDD', 'UNSW-NB15')
            config_path: Optional path to the config YAML file. If None, looks for config.yaml in the config directory.
            
        Raises:
            ValueError: If the specified dataset is not found in the configuration.
            FileNotFoundError: If the configuration file is not found.
        """
        self.dataset_name = dataset_name
        
        # Load configuration
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 
                'config', 'config.yaml'
            )
            
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Configuration file not found at: {config_path}")
            
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)

        # Get dataset-specific and common configurations
        if dataset_name not in self.config:
            raise ValueError(f"Dataset '{dataset_name}' not found in config. "
                           f"Available datasets: {list(self.config.keys())}")
                           
        self.dataset_config = self.config[dataset_name]
        self.common_config = self.config.get('common', {})
        
        # Set default values if not specified
        self.min_class_count = self.dataset_config.get('min_class_count', 
                                                     self.common_config.get('min_class_count', 2))

        # Set base directories
        # Resolve configured data_path relative to the project root (three levels up from this file)
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        configured_path = self.dataset_config.get(
            'data_path',
            os.path.join(self.common_config.get('base_path', './data'), dataset_name, 'raw')
        )
        if not os.path.isabs(configured_path):
            configured_path = os.path.normpath(os.path.join(project_root, configured_path))
        self.base_dir = os.path.abspath(configured_path)
        
        # processed directory is sibling of raw directory
        self.processed_dir = os.path.join(
            os.path.dirname(self.base_dir), 'processed'
        )
        os.makedirs(self.processed_dir, exist_ok=True)

    def load(self) -> pd.DataFrame:
        """
        Load the dataset based on the configuration.
        
        Returns:
            pd.DataFrame: The loaded and preprocessed dataset
            
        Raises:
            ValueError: If the dataset name is not supported
        """
        # Try to load from processed data first
        processed_path = os.path.join(self.processed_dir, 'preprocessed_data.parquet')
        if os.path.exists(processed_path):
            print(f"Loading preprocessed data from {processed_path}")
            return pd.read_parquet(processed_path)
            
        # Otherwise, load raw data
        if self.dataset_name == "CICIoT2023":
            df = self._load_ciciot2023()
        elif self.dataset_name == "NSL-KDD":
            df = self._load_nslkdd()
        elif self.dataset_name == "UNSW-NB15":
            df = self._load_unswnb15()
        else:
            raise ValueError(f"Unsupported dataset: {self.dataset_name}")
            
        # Save processed data for future use
        if not os.path.exists(processed_path):
            df.to_parquet(processed_path, index=False)
            
        return df

    # ------------------- Private loaders -------------------
    def _load_ciciot2023(self) -> pd.DataFrame:
        """Load and preprocess CICIoT2023 dataset."""
        target_col = self.dataset_config['target_column']
        binary_col = self.dataset_config['binary_target_column']
        
        # Load data
        file_pattern = self.dataset_config.get("train_file", "*.parquet")
        files = glob.glob(os.path.join(self.base_dir, file_pattern))
        
        if not files:
            raise FileNotFoundError(f"No CICIoT2023 files found in {self.base_dir} matching pattern {file_pattern}")
        
        # Read and concatenate all parquet files
        df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        
        # Rename target column if needed
        if target_col != 'label':
            df.rename(columns={target_col: 'label'}, inplace=True)
            
        # Create binary label (0 for normal, 1 for attack)
        if binary_col not in df.columns:
            df[binary_col] = df['label'].apply(
                lambda x: 0 if str(x).lower() == 'benign' or str(x).lower() == 'normal' else 1
            )
            
        return df

    def _load_nslkdd(self) -> pd.DataFrame:
        """Load and preprocess NSL-KDD dataset."""
        target_col = self.dataset_config['target_column']
        binary_col = self.dataset_config['binary_target_column']
        
        # Load training and test data
        train_path = os.path.join(self.base_dir, self.dataset_config["train_file"])
        test_path = os.path.join(self.base_dir, self.dataset_config["test_file"])
        columns = self.dataset_config.get("columns")
        
        if not os.path.exists(train_path) or not os.path.exists(test_path):
            raise FileNotFoundError(
                f"NSL-KDD data files not found. "
                f"Expected files at:\n- {train_path}\n- {test_path}"
            )
        
        # Read data
        train = pd.read_csv(train_path, header=None, names=columns)
        test = pd.read_csv(test_path, header=None, names=columns)
        
        # Combine train and test data
        combined = pd.concat([train, test], ignore_index=True)
        
        # Drop difficulty column if it exists
        if "difficulty" in combined.columns:
            combined.drop("difficulty", axis=1, inplace=True)
        
        # Handle rare classes
        if 'class' in combined.columns and target_col != 'class':
            combined.rename(columns={'class': target_col}, inplace=True)
            
        # Group rare classes
        class_counts = combined[target_col].value_counts()
        rare_classes = class_counts[class_counts < self.min_class_count].index
        if len(rare_classes) > 0:
            combined[target_col] = combined[target_col].replace(
                to_replace=rare_classes.tolist(),
                value='other'
            )
        
        # Create binary label (0 for normal, 1 for attack)
        if binary_col not in combined.columns:
            combined[binary_col] = combined[target_col].apply(
                lambda x: 0 if str(x).lower() == 'normal' else 1
            )
            
        return combined

    def _load_unswnb15(self) -> pd.DataFrame:
        """Load and preprocess UNSW-NB15 dataset."""
        target_col = self.dataset_config['target_column']
        binary_col = self.dataset_config['binary_target_column']
        attack_col = self.dataset_config.get('attack_type_column', 'attack_cat')
        
        # Find all CSV files in the directory
        files = glob.glob(os.path.join(self.base_dir, "*.csv"))
        if not files:
            raise FileNotFoundError(
                f"No UNSW-NB15 CSV files found in {self.base_dir}"
            )
        
        # Read and concatenate all CSV files
        dfs = []
        for file in files:
            try:
                df = pd.read_csv(file)
                # Standardize column names
                df.columns = [
                    c.strip().replace("/", "_").replace(" ", "_").lower() 
                    for c in df.columns
                ]
                dfs.append(df)
            except Exception as e:
                print(f"Warning: Could not read {file}: {str(e)}")
                continue
        
        if not dfs:
            raise ValueError("No valid CSV files could be read")
            
        data = pd.concat(dfs, axis=0, ignore_index=True)
        
        # Handle missing values
        if attack_col in data.columns:
            data[attack_col] = data[attack_col].fillna("normal")
            
        # Clean service column if it exists
        if "service" in data.columns:
            data["service"] = data["service"].replace("-", np.nan)
            
        # Drop unnecessary columns
        drop_cols = ["id", "label"]  # 'label' is the original binary label
        drop_cols = [c for c in drop_cols if c in data.columns and c != target_col and c != binary_col]
        
        if drop_cols:
            data.drop(columns=drop_cols, inplace=True, errors='ignore')
            
        # Create binary label if it doesn't exist
        if binary_col not in data.columns and target_col in data.columns:
            data[binary_col] = data[target_col].apply(
                lambda x: 0 if str(x).lower() == 'normal' else 1
            )
            
        return data
