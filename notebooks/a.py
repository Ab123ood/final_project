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
project_root = os.path.abspath(os.path.join(os.getcwd(), ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)
import yaml
from pathlib import Path

config_path = os.path.join(project_root, 'config', 'config.yaml')

# Now load the config
with open(config_path, 'r') as f:
    config = yaml.safe_load(f)



from src.utils.data_loader import DataLoader
from src.models.hybrid_model import HybridModel
# Load NSL-KDD dataset
loader = DataLoader(dataset_name="NSL-KDD", scaler_type="minmax") # UNSW-NB15 CICIoT2023 NSL-KDD

# Load and preprocess the data
loader.load_data()
loader.normalize()

# Get the processed data
data = loader.get_data('all')
train_data = data['train']
X_train, X_train_normal, y_train, y_train_binary = train_data

val_data = loader.get_data('val')
X_val,X_val_normal, y_val, y_val_binary = val_data["val"]
# Or get a specific split
test_data = loader.get_data('test')
X_test, X_test_normal, y_test, y_test_binary = test_data['test']


from src.models.hybrid_model import HybridModel
model_dir = "saved_hybrid_model"
hybrid_model = HybridModel()
hybrid_model.load('saved_hybrid_model')
anom_preds, attack_preds, scores = hybrid_model.predict_detailed(X_test)
metrics = hybrid_model.evaluate(X_test, y_test, y_test_binary)
hybrid_model.plot_training_curves()