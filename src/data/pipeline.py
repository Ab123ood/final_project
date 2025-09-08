import os
import sys
from typing import Optional, Dict, Tuple

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data.preprocessing import DataPreprocessor
from utils.data_loader import DataLoader


class DataPipeline:
    """Unified data pipeline: preprocess -> persist -> load -> normalize.

    Usage:
        pipeline = DataPipeline(dataset_name="NSL-KDD", scaler_type="minmax")
        pipeline.run_preprocessing(force_reload=False)
        splits = pipeline.load_and_normalize(save_scaler=True)
    """

    def __init__(self, dataset_name: str, config_path: Optional[str] = None, scaler_type: str = "minmax"):
        self.dataset_name = dataset_name
        self.config_path = config_path
        self.scaler_type = scaler_type
        self.data_loader: Optional[DataLoader] = None

    def run_preprocessing(self, force_reload: bool = False) -> None:
        pre = DataPreprocessor(dataset_name=self.dataset_name, config_path=self.config_path)
        pre.process_and_save_data(force_reload=force_reload)

    def load_and_normalize(self, save_scaler: bool = True) -> Dict[str, Tuple]:
        self.data_loader = DataLoader(dataset_name=self.dataset_name, config_path=self.config_path, scaler_type=self.scaler_type)
        self.data_loader.load_data()
        self.data_loader.normalize(fit=True, save_scaler=save_scaler)
        return self.data_loader.get_data()

    def get_scaler(self):
        if self.data_loader is None:
            raise RuntimeError("Call load_and_normalize() first")
        return self.data_loader.get_scaler()

