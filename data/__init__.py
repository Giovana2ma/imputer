"""
Data utilities for handling datasets and missing data generation.
"""

from .missingness import generate_missing_data, create_mcar, create_mar, create_mnar
from .dataset_loader import load_dataset_configs, load_and_preprocess_dataset, create_binarize_lambda
import numpy as np
from sklearn.preprocessing import StandardScaler

# Cache configs
_DATASET_CONFIGS = None

def load_dataset(dataset_name, dataset_type=None):
    global _DATASET_CONFIGS
    if _DATASET_CONFIGS is None:
        try:
            _DATASET_CONFIGS = load_dataset_configs()
        except FileNotFoundError:
             # Fallback if config is not found in default path
             _DATASET_CONFIGS = load_dataset_configs("config/datasets_config.yaml")

    if dataset_name not in _DATASET_CONFIGS:
         # Try matching loose names or raise error
         raise ValueError(f"Dataset {dataset_name} not found in configuration.")
    
    config = _DATASET_CONFIGS[dataset_name]
    X, y = load_and_preprocess_dataset(dataset_name, config, verbose=False)
    
    # Feature names are not returned by current loader, generate generic ones
    feature_names = [f"feat_{i}" for i in range(X.shape[1])]
    
    return X, y, feature_names

def normalize_data(X, method='standard'):
    if method == 'standard':
        scaler = StandardScaler()
        X_new = scaler.fit_transform(X)
        return X_new, scaler
    return X, None

__all__ = [
    'generate_missing_data',
    'create_mcar',
    'create_mar',
    'create_mnar',
    'load_dataset_configs',
    'load_and_preprocess_dataset',
    'create_binarize_lambda',
    'load_dataset',
    'normalize_data'
]
