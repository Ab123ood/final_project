import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import yaml
import os
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')
import sys
import os

# Add the project root to the Python path
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data.preprocessing import DataPreprocessor
# Set style



def main():

    dataset_name="CICIoT2023"
    print(f"Preprocessing {dataset_name} dataset...")
    
    # Initialize the preprocessor
    preprocessor = DataPreprocessor(
        dataset_name=dataset_name,
     
    )
    
    # Preprocess the data
    print("Loading and preprocessing data...")
    preprocessor.load_data()
    
    # Save processed data
    print("Saving processed data...")
    preprocessor.process_and_save_data()
    
    print("\nData preprocessing completed successfully!")
  

if __name__ == "__main__":
    main()
