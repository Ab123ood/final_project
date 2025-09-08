import argparse
import os
import sys

# Ensure project root in path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data.preprocessing import DataPreprocessor


def main():
    parser = argparse.ArgumentParser(description='Unified preprocessing CLI')
    parser.add_argument('--dataset', type=str, required=True,
                        choices=['NSL-KDD', 'UNSW-NB15', 'CICIoT2023'],
                        help='Dataset to preprocess')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to config.yaml (optional)')
    parser.add_argument('--force-reload', action='store_true',
                        help='Force reload from raw data')

    args = parser.parse_args()

    preprocessor = DataPreprocessor(
        dataset_name=args.dataset,
        config_path=args.config,
    )

    preprocessor.process_and_save_data(force_reload=args.force_reload)


if __name__ == '__main__':
    main()

