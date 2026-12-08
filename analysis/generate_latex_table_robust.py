
import os
import pandas as pd
import re

def parse_config_names():
    # Manual parsing of yaml to avoid import errors
    names = {}
    current_key = None
    with open("config/datasets_config.yaml", "r") as f:
        for line in f:
            line = line.strip()
            if line.endswith(":") and not line.startswith("id") and not line.startswith("name") and not line.startswith("description") and not line.startswith("datasets"):
                current_key = line[:-1]
            elif line.startswith("name:"):
                name = line.split("name:")[1].strip().strip('"')
                if current_key:
                    names[current_key] = name
    return names

def generate_table():
    names = parse_config_names()
    data_dir = "datasets"
    
    rows = []
    
    # We will look for {key}_features.csv for keys in names
    # Or just iterate over files and match keys?
    # Better to iterate over keys in config to keep order if possible, or sorted.
    
    sorted_keys = sorted(names.keys())
    
    for key in sorted_keys:
        feature_file = os.path.join(data_dir, f"{key}_features.csv")
        target_file = os.path.join(data_dir, f"{key}_targets.csv")
        
        if os.path.exists(feature_file):
            try:
                df = pd.read_csv(feature_file)
                n_samples, n_features = df.shape
                
                # Check for one-hot encoding needs?
                # The user likely wants the *raw* number of features or processed?
                # Usually raw unless specified. But dataset_loader does encoding.
                # However, without running the full loader, I can only report what is in CSV.
                # Usually `_features.csv` contains numeric + encoded or just numeric?
                # Let's inspect columns of one file later if needed.
                # For now assume CSV columns count.
                
                pretty_name = names.get(key, key)
                rows.append((pretty_name, n_samples, n_features))
            except Exception as e:
                print(f"Error reading {key}: {e}")
        else:
             # Try checking if there is a single file dataset?
             pass

    print("% LaTeX Table")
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
    generate_table()
