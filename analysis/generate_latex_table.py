
import numpy as np
import pandas as pd
from data.dataset_loader import load_dataset_configs, load_and_preprocess_dataset

def generate_latex_table():
    config_path = "config/datasets_config.yaml"
    configs = load_dataset_configs(config_path)
    
    rows = []
    
    print("Loading datasets to gather statistics...")
    for key, config in configs.items():
        try:
            # Load dataset to get exact number of samples and features after preprocessing
            X, y = load_and_preprocess_dataset(key, config, verbose=False)
            
            pretty_name = config['name']
            n_samples = X.shape[0]
            n_features = X.shape[1]
            
            rows.append((pretty_name, n_samples, n_features))
            print(f"Processed {pretty_name}")
        except Exception as e:
            print(f"Error processing {key}: {e}")

    # Generate LaTeX
    print("\n\n% LaTeX Table")
    print("\\begin{table}[ht]")
    print("\\centering")
    print("\\caption{Dataset Characteristics}")
    print("\\label{tab:datasets}")
    print("\\begin{tabular}{lcc}")
    print("\\hline")
    print("\\textbf{Dataset} & \\textbf{Instances} & \\textbf{Features} \\\\")
    print("\\hline")
    
    for name, samples, features in rows:
        print(f"{name} & {samples} & {features} \\\\")
        
    print("\\hline")
    print("\\end{tabular}")
    print("\\end{table}")

if __name__ == "__main__":
    generate_latex_table()
