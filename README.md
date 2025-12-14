# IoT Cyber Attack Detection

This project implements a hybrid approach for detecting cyber attacks in IoT networks using Self-Organizing Maps (SOMs), Deep Belief Networks (DBNs), and Autoencoders, optimized with Particle Swarm Optimization (PSO). It supports multiple datasets including UNSW-NB15, CICIoT2023, and NSL-KDD.

## Project Structure

```
cyber-attack-detection-iot/
├── data/                    # Data directory
│   ├── UNSW-NB15/           # UNSW-NB15 dataset
│   │   ├── raw/             # Raw data files
│   │   ├── processed/       # Processed data files
│   │   └── results/         # Results and outputs
│   ├── CICIoT2023/          # CICIoT2023 dataset
│   │   ├── raw/
│   │   ├── processed/
│   │   └── results/
│   └── NSL-KDD/             # NSL-KDD dataset
│       ├── raw/
│       ├── processed/
│       └── results/
├── config/                  # Configuration files
│   ├── config.yaml          # Main configuration
│   └── datasets.yaml        # Dataset-specific configurations
├── models/                  # Trained models
│   ├── som/                 # SOM models
│   ├── dbn/                 # DBN models
│   ├── autoencoder/         # Autoencoder models
│   └── hybrid/              # Hybrid models
├── notebooks/               # Jupyter notebooks for analysis
├── src/                     # Source code
│   ├── data/                # Data processing
│   │   └── preprocessing.py
│   ├── models/              # Model implementations
│   │   ├── som_model.py
│   │   ├── dbn_model.py
│   │   ├── autoencoder.py
│   │   └── hybrid_model.py
│   ├── optimization/        # Optimization algorithms
│   │   └── pso_optimizer.py
│   └── utils/               # Utility functions
│       └── dataset_loader.py
├── requirements.txt         # Python dependencies
└── README.md                # This file
```

## Setup

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd cyber-attack-detection-iot
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: .\venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Prepare Your Data

Place your dataset files in the appropriate directories:
- `data/UNSW-NB15/raw/`
- `data/CICIoT2023/raw/`
- `data/NSL-KDD/raw/`

### 2. Configure the Project

Edit the configuration files in the `config/` directory:
- `config.yaml`: Main configuration
- `datasets.yaml`: Dataset-specific settings

### 3. Preprocess the Data

```bash
python -m src.data.preprocess --dataset UNSW-NB15
```

### 4. Train the Model

```bash
python -m src.train --dataset UNSW-NB15
```

### 5. Evaluate the Model

```bash
python -m src.evaluate --dataset UNSW-NB15
```

### 6. (Optional) Optimize Hyperparameters with PSO

The `HybridModel.optimize_with_pso` helper wraps a Particle Swarm Optimization loop
to tune SOM, autoencoder, and DBN hyperparameters against a validation set. You can
define custom search ranges using `ParameterRange` in `src/optimization/pso_optimizer.py`
or rely on the defaults that derive from `config/config.yaml`.

## Supported Datasets

1. **UNSW-NB15**: A network intrusion dataset containing modern attack behaviors
2. **CICIoT2023**: A comprehensive IoT dataset with various attack scenarios
3. **NSL-KDD**: An improved version of the KDD Cup 99 dataset

## Configuration

### `config/datasets.yaml`

This file contains dataset-specific configurations including:
- File paths
- Target column names
- Feature types (numeric/categorical)
- Preprocessing options

Example:
```yaml
UNSW-NB15:
  train_file: "UNSW_NB15_training-set.csv"
  test_file: "UNSW_NB15_testing-set.csv"
  target_column: "label"
  numeric_columns: ["dur", "sbytes", "dbytes"]
  categorical_columns: ["proto", "service", "state"]
```

## Contributing

1. Fork the repository
2. Create a new branch
3. Make your changes
4. Submit a pull request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
# final_project
# final_project
