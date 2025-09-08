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

print("Initializing Hybrid Model...")

hybrid_model = HybridModel()
hybrid_model.build(input_dim=X_train.shape[1], num_classes=len(np.unique(y_train)))
history = hybrid_model.train(
    X_train=X_train,
    y_train=y_train,
    X_train_normal=X_train_normal,
    X_val=X_val,
    X_val_normal=X_val_normal,
    y_val=y_val
)
model_dir = "saved_hybrid_model"
print(f"Saving model to {model_dir}...")
hybrid_model.save('saved_hybrid_model')

from pathlib import Path
import json 
print("Evaluating model...")
metrics = hybrid_model.evaluate(X_test, y_test, y_test_binary)


with open(f"{model_dir}/evaluation_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("Training completed successfully!")

hybrid_model.plot_training_curves() 