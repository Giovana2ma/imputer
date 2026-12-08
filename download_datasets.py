
import os
import pandas as pd
from ucimlrepo import fetch_ucirepo
import yaml
import sys

# Define configuration manually if yaml fails or to be robust
DATASETS_CONFIG = {
    'spectf_heart': 96,
    'wdbc': 17,
    'australian_credit': 143,
    'ionosphere': 52,
    'statlog_heart': 145,
    'sonar': 151,
    'yeast': 110,
    'spambase': 94,
    'german_credit': 144,
    'default_credit': 350
}

def load_config_ids():
    try:
        with open("config/datasets_config.yaml", 'r') as f:
            config = yaml.safe_load(f)
            return {name: cfg['id'] for name, cfg in config['datasets'].items()}
    except Exception as e:
        print(f"Warning: Could not load config.yaml ({e}). Using hardcoded IDs.")
        return DATASETS_CONFIG

def download_datasets():
    datasets_dir = "datasets"
    os.makedirs(datasets_dir, exist_ok=True)
    
    datasets_map = load_config_ids()
    
    print(f"Found {len(datasets_map)} datasets in configuration.")
    
    for name, uci_id in datasets_map.items():
        feature_file = os.path.join(datasets_dir, f"{name}_features.csv")
        target_file = os.path.join(datasets_dir, f"{name}_targets.csv")
        
        if os.path.exists(feature_file) and os.path.exists(target_file):
            print(f"Skipping {name} (already exists).")
            continue
            
        print(f"Downloading {name} (ID: {uci_id})...")
        try:
            dataset = fetch_ucirepo(id=uci_id)
            
            X = dataset.data.features
            y = dataset.data.targets
            
            if X is None or y is None:
                print(f"Error: {name} returned None for features or targets.")
                continue

            # Save to CSV
            X.to_csv(feature_file, index=False)
            y.to_csv(target_file, index=False)
            
            print(f"Successfully saved {name}.")
            
        except Exception as e:
            print(f"Failed to download/save {name}: {e}")

if __name__ == "__main__":
    download_datasets()
