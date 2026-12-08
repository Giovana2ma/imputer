
import sys
import os
import pandas as pd
import numpy as np
from data.dataset_loader import load_and_preprocess_dataset, load_dataset_configs
from sklearn.preprocessing import StandardScaler

def analyze_datasets():
    configs = load_dataset_configs("config/datasets_config.yaml")
    
    results = []
    
    for name, config in configs.items():
        try:
            print(f"Loading {name}...")
            # Note: We replaced StandardScaler with MinMaxScaler in dataset_loader.py recently.
            # But the results analyzed (from 2026-01-22 01:45) were using StandardScaler.
            # So the current load_and_preprocess_dataset uses MinMaxScaler.
            # To understand the OLD results, I should probably check the raw data stats.
            
            # Using verbose=False to avoid noise
            X, y = load_and_preprocess_dataset(name, config, verbose=False)
            
            # Since load_and_preprocess_dataset now returns MinMaxScaled data, 
            # I can't easily reproduce the exact state of StandardScaler without modification.
            # However, I can look at the shape and maybe skewness if I could access raw data.
            # But X is already processed.
            
            # Let's just look at X statistics (currently MinMax)
            # Maybe I can infer something.
            
            n_samples, n_features = X.shape
            
            # Estimate intrinsic dimensionality or correlation
            corr_matrix = np.corrcoef(X.T)
            # Remove diagonal
            np.fill_diagonal(corr_matrix, 0)
            avg_corr = np.mean(np.abs(corr_matrix))
            max_corr = np.max(np.abs(corr_matrix))
            
            # Check Skewness? (Not easy on numpy array without pandas/scipy)
            # Just simple stats
            
            results.append({
                "dataset": name,
                "samples": n_samples,
                "features": n_features,
                "avg_abs_corr": avg_corr,
                "max_abs_corr": max_corr
            })
            
        except Exception as e:
            print(f"Error loading {name}: {e}")

    df = pd.DataFrame(results)
    print("\nDataset Characteristics:")
    print(df.sort_values("dataset"))

if __name__ == "__main__":
    analyze_datasets()
