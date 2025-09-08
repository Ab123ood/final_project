import sys
import os
# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from typing import Tuple, Union, Dict, Optional, List
import warnings
import yaml
from pathlib import Path
import json

# Import data loaders
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)
from utils.dataset_loader import DatasetLoader

class DataPreprocessor:
    def __init__(self, dataset_name: str, config_path: Optional[str] = None, 
                 random_state: int = 42):
        """
        Data processor for loading and preparing cybersecurity datasets.
        
        Args:
            dataset_name: Name of the dataset (NSL-KDD, UNSW-NB15, CICIoT2023)
            config_path: Path to the config YAML file
            random_state: Random seed for reproducible results
        """
        self.dataset_name = dataset_name
        self.random_state = random_state
        self.data = None
        
        # Load configuration
        if config_path is None:
            config_path = os.path.join(os.path.dirname(__file__), '../../config/config.yaml')
            
        print(f"Loading configuration from: {config_path}")
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
            
        # Get dataset-specific config
        print(f"Available datasets in config: {[k for k in self.config.keys() if k not in ['model', 'pso', 'training', 'paths', 'common']]}")
        if dataset_name not in self.config:
            raise KeyError(f"Dataset '{dataset_name}' not found in config. Available datasets: {[k for k in self.config.keys() if k not in ['model', 'pso', 'training', 'paths', 'common']]}")
            
        self.dataset_config = self.config[dataset_name]
        self.common_config = self.config.get('common', {})
        print(f"Successfully loaded configuration for dataset: {dataset_name}")
        
        # Set dataset parameters
        self.target_col = self.dataset_config.get('target_column')
        self.binary_target_col = self.dataset_config.get('binary_target_column')
        self.attack_type_col = self.dataset_config.get('attack_type_column')
        self.drop_cols = self.dataset_config.get('drop_columns', [])
        
        # Set split ratios with fallback to common config
        self.training_size = self.dataset_config.get('train_ratio', 
                                                   self.common_config.get('train_ratio', 0.6))
        self.validation_size = self.dataset_config.get('val_ratio', 
                                                     self.common_config.get('val_ratio', 0.2))
        self.testing_size = self.dataset_config.get('test_ratio', 
                                                  self.common_config.get('test_ratio', 0.2))
        
        # Validate that sizes sum to 1.0
        total = self.training_size + self.validation_size + self.testing_size
        if abs(total - 1.0) > 1e-10:
            raise ValueError(f"The sum of training_size ({self.training_size}), validation_size ({self.validation_size}), "
                           f"and testing_size ({self.testing_size}) must equal 1.0. Current sum: {total}")
        
        # Initialize transformers
        self.label_encoders = {}
        self.scalers = {}
        self.one_hot_encoders = {}
        self.feature_selector = None
        
        # Initialize preprocessing configuration
        self.preprocessing_config = self.dataset_config.get('preprocessing', {})
        
        # Set up dataset-specific configuration
        self._setup_dataset_config()
        
        # Initialize dataset loader
        self.loader = DatasetLoader(dataset_name, config_path)
    
    def _setup_dataset_config(self) -> None:
        """Configure settings for each dataset from the config file"""
        # Get target and binary target columns from config
        self.target_col = self.dataset_config.get('target_column', 'label')
        self.binary_col = self.dataset_config.get('binary_target_column', 'binary_label')
        
        # Get feature types
        self.feature_types = self.dataset_config.get('feature_types', {})
        self.numeric_cols = self.feature_types.get('numeric', [])
        self.categorical_cols = self.feature_types.get('categorical', [])
        self.binary_cols = self.feature_types.get('binary', [])
        
        # Get preprocessing settings
        self.preprocessing_config = self.dataset_config.get('preprocessing', {})
        
        # Columns to drop
        self.drop_cols = [
            col for col in [
                'difficulty',  # Specific to NSL-KDD
                'id'          # Common ID column
            ]
            if col not in [self.target_col, self.binary_col]
        ]
    
    def _detect_categorical_columns(self, max_categories: int = 5) -> List[str]:
        """
        Automatically detect categorical columns in the data
        
        Args:
            max_categories: Maximum number of unique values to consider a column categorical
            
        Returns:
            List: Names of categorical columns
        """
        if self.data is None:
            return []
        
        categorical_columns = []
        
        # Detection based on data type
        object_columns = self.data.select_dtypes(include=['object', 'category']).columns.tolist()
        categorical_columns.extend(object_columns)
        
        # Detection based on unique value count for numerical columns
        numeric_columns = self.data.select_dtypes(include=[np.number]).columns
        for col in numeric_columns:
            unique_vals = self.data[col].nunique()
            
            # استبعاد الأعمدة الثنائية (0/1) حتى لو عدد القيم قليل
            if 2 < unique_vals <= max_categories and col not in self.get_target_columns():
                categorical_columns.append(col)
        
        return categorical_columns
    
    def get_target_columns(self) -> List[str]:
        """Get target column names based on the dataset"""
        config = self.dataset_config.get(self.dataset_name, {})
        target_cols = []
        if "target_col" in config:
            target_cols.append(config["target_col"])
        if "binary_col" in config:
            target_cols.append(config["binary_col"])
        return target_cols
    
    def load_data(self, force_reload: bool = False) -> pd.DataFrame:
        """
        Load data using the DatasetLoader.
        
        Args:
            force_reload: If True, forces reloading from raw data even if processed data exists
            
        Returns:
            DataFrame: Loaded and preprocessed data
        """
        if self.data is not None and not force_reload:
            return self.data
            
        # Load data using the DatasetLoader
        self.data = self.loader.load()
        
        # Ensure target columns exist
        if self.target_col not in self.data.columns:
            raise ValueError(f"Target column '{self.target_col}' not found in the dataset")
            
        # Create binary target if it doesn't exist
        if self.binary_col not in self.data.columns and self.target_col in self.data.columns:
            self.data[self.binary_col] = self.data[self.target_col].apply(
                lambda x: 0 if str(x).lower() in ['normal', 'benign'] else 1
            )
            
        print(f"Loaded {self.dataset_name} with shape {self.data.shape}")
        return self.data
    
    def check_data_integrity(self) -> Dict[str, Union[int, pd.Series]]:
        """
        Check basic data integrity
        
        Returns:
            Dict: Inspection results including missing and duplicate values
        """
        if self.data is None:
            raise ValueError("Data not loaded. Please load data first.")
        
        result = {
            "null_count": self.data.isnull().sum().sum(),
            "null_details": self.data.isnull().sum(),
            "duplicate_count": self.data.duplicated().sum(),
            "data_types": self.data.dtypes,
            "shape": self.data.shape
        }
        
        print(f"Number of missing values: {result['null_count']}")
        print(f"Number of duplicate rows: {result['duplicate_count']}")
        print(f"Data dimensions: {result['shape']}")
        
        if result['null_count'] > 0:
            print("Missing value details:")
            print(result['null_details'][result['null_details'] > 0])
        
        return result
    
    def handle_missing_values(self, strategy: str = "drop", fill_value: Union[int, float, str] = None) -> None:
        """
        Handle missing values in the data
        
        Args:
            strategy: Handling strategy ("drop" or "fill")
            fill_value: Fill value (if strategy is "fill")
        """
        if self.data is None:
            raise ValueError("Data not loaded. Please load data first.")
        
        if strategy == "drop":
            initial_size = len(self.data)
            self.data.dropna(inplace=True)
            removed_count = initial_size - len(self.data)
            print(f"Removed {removed_count} rows containing missing values")
        elif strategy == "fill":
            if fill_value is not None:
                self.data.fillna(fill_value, inplace=True)
                print(f"Filled missing values with value {fill_value}")
            else:
                # Fill with appropriate value based on column type
                for col in self.data.columns:
                    if self.data[col].dtype == 'object':
                        self.data[col].fillna(self.data[col].mode()[0] )
                    else:
                        self.data[col].fillna(self.data[col].median())
                print("Filled missing values with appropriate default values")
        else:
            raise ValueError("Strategy must be 'drop' or 'fill'")
    
    def remove_duplicate_values(self) -> None:
        """Remove duplicate rows from the data"""
        if self.data is None:
            raise ValueError("Data not loaded. Please load data first.")
        
        initial_size = len(self.data)
        self.data.drop_duplicates(inplace=True, keep='first')
        removed_count = initial_size - len(self.data)
        print(f"Removed {removed_count} duplicate rows")
    

    def encode_categorical_variables(self, max_categories: int = 20) -> None:
        """
        Encode categorical variables using LabelEncoder for all categorical columns.
        - Target column and other categorical columns are encoded with LabelEncoder.
        
        Args:
            max_categories: Maximum number of unique values to consider a column categorical
        """
        if self.data is None:
            raise ValueError("Data not loaded. Please load data first.")
        
        target_col = self.target_col

        # --- Encode target column with LabelEncoder ---
        if target_col in self.data.columns:
            le = LabelEncoder()
            self.data[target_col] = le.fit_transform(self.data[target_col].astype(str))
            self.label_encoders[target_col] = le
            print(f"Encoding mapping for target column '{target_col}':")
            for i, class_name in enumerate(le.classes_):
                print(f"{class_name} -> {i}")

        # --- Detect other categorical columns ---
        categorical_columns = self._detect_categorical_columns(max_categories)
        categorical_columns = [col for col in categorical_columns if col != target_col]

        # --- Apply LabelEncoder to remaining categorical columns ---
        for col in categorical_columns:
            le = LabelEncoder()
            self.data[col] = le.fit_transform(self.data[col].astype(str))
            self.label_encoders[col] = le
            print(f"Encoding mapping for column '{col}':")
            for i, class_name in enumerate(le.classes_):
                print(f"{class_name} -> {i}")
    
    def remove_constant_features(self, threshold: float = 0.01) -> None:
        """
        Remove constant or near-constant features
        
        Args:
            threshold: Minimum standard deviation threshold
        """
        if self.data is None:
            raise ValueError("Data not loaded. Please load data first.")
        
        numeric_cols = self.data.select_dtypes(include=np.number).columns
        if len(numeric_cols) == 0:
            print("No numerical columns to remove constant features")
            return
        
        data_std = self.data[numeric_cols].std()
        constant_features = data_std[data_std < threshold].index.tolist()
        
        if constant_features:
            self.data.drop(columns=constant_features, inplace=True)
            print(f"Removed {len(constant_features)} constant features: {constant_features}")
        else:
            print("No constant features found")
    
    def remove_correlated_features(self, threshold: float = 0.95) -> None:
        """
        Remove highly correlated features
        
        Args:
            threshold: Correlation threshold for feature removal
        """
        if self.data is None:
            raise ValueError("Data not loaded. Please load data first.")
        
        numeric_cols = self.data.select_dtypes(include=np.number).columns
        if len(numeric_cols) < 2:
            print("Not enough numerical columns to remove correlated features")
            return
        
        # Correlation matrix
        corr_matrix = self.data[numeric_cols].corr().abs()
        
        # Create a mask for the upper triangle
        upper_triangle = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
        
        # Find features with correlation greater than threshold
        to_drop = set()
        for i in range(len(corr_matrix.columns)):
            for j in range(i):
                if corr_matrix.iloc[i, j] > threshold:
                    colname = corr_matrix.columns[i]
                    to_drop.add(colname)
        
        to_drop = list(to_drop)
        
        if to_drop:
            self.data.drop(columns=to_drop, inplace=True)
            print(f"Removed {len(to_drop)} highly correlated features: {to_drop}")
        else:
            print("No highly correlated features found")
            
    def remove_duplicate_columns(self) -> None:
        """
        Remove duplicate columns
        """
        if self.data is None:
            raise ValueError("Data not loaded. Please load data first.")
        
        duplicate_cols = self.data.columns[self.data.columns.duplicated()].tolist()
        
        if duplicate_cols:
            self.data.drop(columns=duplicate_cols, inplace=True)
            print(f"Removed {len(duplicate_cols)} duplicate columns: {duplicate_cols}")
        else:
            print("No duplicate columns found")
    

 
    def train_valid_test_split(self) -> Tuple:
        """
        Split data into training, validation, and test sets while preserving class distribution
        
        Returns:
            Tuple: Contains (X_train, y_train), (X_val, y_val), (X_test, y_test)
        """
        if self.data is None:
            raise ValueError("Data not loaded. Please load data first.")
        
        target_col = self.target_col
        
        # Ensure target column exists
        if target_col not in self.data.columns:
            raise ValueError(f"Target column {target_col} not found in data")
        
        # Exclude unwanted columns
        drop_cols = [col for col in self.drop_cols if col in self.data.columns]
        X = self.data.drop(drop_cols + [target_col], axis=1, errors="ignore")
        y = self.data[target_col]
        
        # Initial split into training and the rest
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y,
            test_size=(self.validation_size + self.testing_size),
            random_state=self.random_state,
            stratify=y
        )
        
        # Split the rest into validation and test
        test_ratio = self.testing_size / (self.validation_size + self.testing_size)
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp,
            test_size=test_ratio,
            random_state=self.random_state,
            stratify=None
        )
        
        print(f"Data dimensions: Training {X_train.shape}, Validation {X_val.shape}, Testing {X_test.shape}")
        return (X_train, y_train), (X_val, y_val), (X_test, y_test)
    
    def explore_data(self) -> None:
        """Explore data and display basic statistics"""
        if self.data is None:
            raise ValueError("Data not loaded. Please load data first.")
        
        config = self.dataset_config[self.dataset_name]
        
        print("=" * 50)
        print(f"Exploring {self.dataset_name} data")
        print("=" * 50)
        
        # Display basic information
        print(f"Data dimensions: {self.data.shape}")
        print(f"Number of missing values: {self.data.isnull().sum().sum()}")
        print(f"Number of duplicate rows: {self.data.duplicated().sum()}")
        
        # Display target variable distribution
        if config["target_col"] in self.data.columns:
            print("\nTarget variable distribution:")
            print(self.data[config["target_col"]].value_counts())
        
        # Display data types
        print("\nData types:")
        print(self.data.dtypes.value_counts())
        
        # Display detected categorical columns
        categorical_columns = self._detect_categorical_columns()
        print(f"\nNumber of detected categorical columns: {len(categorical_columns)}")
        if categorical_columns:
            print("Categorical columns:", categorical_columns)
        
        # Display numerical statistics
        numeric_cols = self.data.select_dtypes(include=np.number).columns
        if len(numeric_cols) > 0:
            print("\nDescriptive statistics for numerical data:")
            self.data[numeric_cols].describe().round(2)
    
    def check_for_outliers(self, threshold: float = 1.5) -> Dict[str, int]:
        """
        Detect outliers in numerical data using IQR
        
        Args:
            threshold: IQR threshold for outlier detection (1.5 for moderate outliers, 3 for extreme outliers)
        
        Returns:
            Dict: Number of outliers in each column
        """
        if self.data is None:
            raise ValueError("Data not loaded. Please load data first.")
        
        numeric_cols = self.data.select_dtypes(include=np.number).columns
        outliers = {}
        
        for col in numeric_cols:
            Q1 = self.data[col].quantile(0.25)
            Q3 = self.data[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
            
            outlier_count = ((self.data[col] < lower_bound) | (self.data[col] > upper_bound)).sum()
            if outlier_count > 0:
                outliers[col] = outlier_count
        
        if outliers:
            print("Outliers detected in the following columns:")
            for col, count in outliers.items():
                print(f"{col}: {count} outliers ({count/len(self.data)*100:.2f}%)")
        else:
            print("No outliers detected")
        
        return outliers
    
  

    def _get_output_paths(self) -> Dict[str, str]:
        """Get output paths for processed data within the project directory."""
        try:
            print(f"[INFO] Preparing to save data for dataset: {self.dataset_name}")
            
            # Get project root directory (two levels up from src/data/preprocessing.py)
            project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
            print(project_root)
            # Create the base output directory in the project's data folder
            output_base = os.path.join(project_root, 'data', self.dataset_name, 'processed')
            output_base = os.path.normpath(output_base)
            
            print(f"[INFO] Output will be saved to: {output_base}")
            
            # Create the directory structure
            try:
                os.makedirs(output_base, exist_ok=True)
                print(f"[INFO] Output directory ready: {output_base}")
            except Exception as e:
                print(f"[ERROR] Failed to create output directory: {e}")
                raise
            
            # Create subdirectories if they don't exist
            subdirs = ['train', 'val', 'test']
            paths = {}
            
            for subdir in subdirs:
                dir_path = os.path.join(output_base, subdir)
                os.makedirs(dir_path, exist_ok=True)
                print(f"[INFO] Created subdirectory: {dir_path}")
                
                # Set up file paths
                paths[f'{subdir}_features'] = os.path.join(dir_path, f'{subdir}_features.pkl')
                paths[f'{subdir}_normal_features'] = os.path.join(dir_path, f'{subdir}_normal_features.pkl')
                paths[f'{subdir}_labels'] = os.path.join(dir_path, f'{subdir}_labels.pkl')
                paths[f'{subdir}_labels_binary'] = os.path.join(dir_path, f'{subdir}_labels_binary.pkl')
            
            # Metadata paths at the processed root
            paths['processed_root'] = output_base
            paths['feature_names_json'] = os.path.join(output_base, 'feature_names.json')
            paths['label_mappings_json'] = os.path.join(output_base, 'label_mappings.json')
            
            return paths
            
        except Exception as e:
            print(f"[ERROR] Failed to create output directories: {str(e)}")
            raise
        
    def _save_processed_data(self, X_train, X_val, X_test, y_train, y_val, y_test):
        """Save processed data to disk."""
        # Get binary labels
        if self.dataset_name=="NSL-KDD":
            y_train_binary = y_train.apply(lambda x: 0 if x == 16 else 1)
            y_val_binary = y_val.apply(lambda x: 0 if x == 16 else 1)
            y_test_binary = y_test.apply(lambda x: 0 if x == 16 else 1)
     
        
        elif self.dataset_name=="UNSW-NB15":
            y_train_binary = y_train.apply(lambda x: 0 if x == 6 else 1)
            y_val_binary = y_val.apply(lambda x: 0 if x == 6 else 1)
            y_test_binary = y_test.apply(lambda x: 0 if x == 6 else 1)
            
        elif self.dataset_name=="CICIoT2023":
            y_train_binary = y_train.apply(lambda x: 0 if x == 1 else 1)
            y_val_binary = y_val.apply(lambda x: 0 if x == 1 else 1)
            y_test_binary = y_test.apply(lambda x: 0 if x == 1 else 1)
            
            # Get normal data (for anomaly detection)
        X_train_normal = X_train[y_train_binary == 0]
        X_val_normal = X_val[y_val_binary == 0]
        X_test_normal = X_test[y_test_binary == 0]
        
        # Get output paths
        paths = self._get_output_paths()
        
        # Save features
        X_train.to_pickle(paths['train_features'])
        X_val.to_pickle(paths['val_features'])
        X_test.to_pickle(paths['test_features'])
        
        # Save normal features (for anomaly detection)
        X_train_normal.to_pickle(paths['train_normal_features'])
        X_val_normal.to_pickle(paths['val_normal_features'])
        X_test_normal.to_pickle(paths['test_normal_features'])
        
        # Save labels
        y_train.to_pickle(paths['train_labels'])
        y_val.to_pickle(paths['val_labels'])
        y_test.to_pickle(paths['test_labels'])
        
        # Save binary labels
        y_train_binary.to_pickle(paths['train_labels_binary'])
        y_val_binary.to_pickle(paths['val_labels_binary'])
        y_test_binary.to_pickle(paths['test_labels_binary'])
        
        print(f"Processed data saved to: {os.path.dirname(paths['train_features'])}")
        
    def process_and_save_data(self, force_reload: bool = False):
        """
        Run the full preprocessing pipeline and save the processed data.
        
        Args:
            force_reload: If True, forces reloading from raw data even if processed data exists
        """
        # Load data
        self.load_data(force_reload=force_reload)
        
        # Perform data quality checks
        self.check_data_integrity()
        
        # Handle missing values
        missing_strategy = self.preprocessing_config.get('handle_missing', 'drop')
        fill_value = self.preprocessing_config.get('fill_value', 0)
        self.handle_missing_values(strategy=missing_strategy, fill_value=fill_value)
        
        # Remove duplicates if configured
        if self.preprocessing_config.get('remove_duplicates', True):
            self.remove_duplicate_values()
        
        # Encode categorical variables
        self.encode_categorical_variables()
        
        # Feature selection
        if isinstance(self.preprocessing_config, dict) and self.preprocessing_config.get('remove_correlated_features', True):
            feature_selection_config = self.common_config.get('feature_selection', {})
            if isinstance(feature_selection_config, dict):
                threshold = feature_selection_config.get('multicollinearity_threshold', 0.95)
                self.remove_correlated_features(threshold=threshold)
        
        # Remove constant features
        if isinstance(self.preprocessing_config, dict) and self.preprocessing_config.get('remove_constant_features', True):
            self.remove_constant_features()
        
        # Prepare and save metadata (feature names and label mappings)
        try:
            # Determine feature names as used for model inputs (drop target and drop_cols)
            drop_cols = [col for col in self.drop_cols if col in self.data.columns]
            feature_names = self.data.drop(drop_cols + [self.target_col], axis=1, errors='ignore').columns.tolist()

            # Build label mappings from fitted LabelEncoders
            label_mappings = {}
            for col, le in self.label_encoders.items():
                mapping = {str(cls): int(idx) for idx, cls in enumerate(le.classes_)}
                label_mappings[col] = mapping

            # Ensure output base and write JSONs
            meta_paths = self._get_output_paths()
            with open(meta_paths['feature_names_json'], 'w', encoding='utf-8') as f:
                json.dump(feature_names, f, ensure_ascii=False, indent=2)
            with open(meta_paths['label_mappings_json'], 'w', encoding='utf-8') as f:
                json.dump(label_mappings, f, ensure_ascii=False, indent=2)
            print(f"[INFO] Saved feature names and label mappings under: {meta_paths['processed_root']}")
        except Exception as e:
            print(f"[WARNING] Failed to save metadata (feature names / label mappings): {e}")

        # Split data
        (X_train, y_train), (X_val, y_val), (X_test, y_test) = self.train_valid_test_split()
        
        # Save processed data
        self._save_processed_data(X_train, X_val, X_test, y_train, y_val, y_test)
        
        print("Preprocessing completed successfully.")

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Preprocess cybersecurity dataset')
    parser.add_argument('--dataset', type=str, default='NSL-KDD',
                       choices=['NSL-KDD', 'UNSW-NB15', 'CICIoT2023'],
                       help='Dataset to preprocess')
    parser.add_argument('--config', type=str, default=None,
                       help='Path to config file')
    parser.add_argument('--force-reload', action='store_true',
                       help='Force reload from raw data')
    
    args = parser.parse_args()
    
    try:
        preprocessor = DataPreprocessor(
            dataset_name=args.dataset,
            config_path=args.config
        )
        preprocessor.process_and_save_data(force_reload=args.force_reload)
    except Exception as e:
        print(f"Error during preprocessing: {str(e)}")
        raise