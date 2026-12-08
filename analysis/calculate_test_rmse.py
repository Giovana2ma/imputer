
import sys
import os
import json
import numpy as np
import pandas as pd
# import yaml # Broken env
import torch
import warnings
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from joblib import Parallel, delayed
from sklearn.base import clone

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))

# Import imputers directly to avoid data.__init__ issue
from imputers.simple import MeanImputer, MedianImputer
from imputers.knn_imputer import KNNImputerWrapper
from imputers.mice_imputer import MICEImputerWrapper
from imputers.svd_imputer import SVDImputerWrapper
from evaluation.metrics import rmse
from gp.primitives import setup_primitives
from deap import gp, creator, base

# --- Bypass data.__init__ by implementing locally ---

def local_create_mcar(X: np.ndarray, missing_rate: float, seed: int = None):
    if seed is not None:
        np.random.seed(seed)
    X_missing = X.astype(float).copy()
    n_samples, n_features = X.shape
    mask = np.random.rand(n_samples, n_features) < missing_rate
    X_missing[mask] = np.nan
    return X_missing, mask

def local_generate_missing_data(X, mechanism='MCAR', missing_rate=0.1, seed=None, **kwargs):
    if mechanism == 'MCAR':
        return local_create_mcar(X, missing_rate, seed)
    raise NotImplementedError("Only MCAR supported locally")

# --- Manual Config Parser ---
def parse_dataset_config_manual(path="config/datasets_config.yaml"):
    configs = {}
    current_key = None
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'): continue
            
            if line.endswith(':') and not line.startswith('datasets'):
                 key = line[:-1]
                 if key not in ['id', 'name', 'description', 'binarize_type', 'binarize_value']:
                     current_key = key
                     configs[current_key] = {}
            elif ':' in line and current_key:
                k, v = line.split(':', 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                # Handle types
                if v.isdigit(): v = int(v)
                elif v.replace('.', '', 1).isdigit(): v = float(v)
                
                # Check for comments
                if '#' in str(v): v = str(v).split('#')[0].strip()
                
                configs[current_key][k] = v
    return configs

# --- Local Loader ---

def create_binarize_lambda(binarize_type: str, value):
    if binarize_type == 'equal':
        return lambda s: (s == value).astype(int)
    elif binarize_type == 'greater':
        return lambda s: (s > value).astype(int)
    return lambda s: s

def local_load_and_preprocess_dataset(dataset_name, config, verbose=False, data_dir="datasets", normalize=False):
    # Try local only
    features_path = Path(data_dir) / f"{dataset_name}_features.csv"
    targets_path = Path(data_dir) / f"{dataset_name}_targets.csv"
    
    if features_path.exists() and targets_path.exists():
        X_df = pd.read_csv(features_path)
        y_df = pd.read_csv(targets_path)
        y = y_df.values.ravel()
        
        X_numeric = X_df.select_dtypes(include=[np.number])
        X_categorical = X_df.select_dtypes(exclude=[np.number])
        
        # Binarize
        val = config.get('binarize_value', 1)
        # Handle type of val from manual parser (might be string "M" or int 1)
        # If original was int, parser made it int. If string, string.
        
        b_type = config.get('binarize_type', 'equal')
        bin_func = create_binarize_lambda(b_type, val)
        y_binary = bin_func(y)
        
        X_combined = pd.concat([X_numeric, X_categorical], axis=1)
        mask = ~(X_combined.isna().any(axis=1) | np.isnan(y_binary))
        X_clean = X_combined[mask]
        y_clean = y_binary[mask]

        if X_categorical.shape[1] > 0:
             encoder = OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore')
             X_cat_encoded = encoder.fit_transform(X_clean[X_categorical.columns])
             X_num_array = X_clean[X_numeric.columns].values
             X_combined_array = np.hstack([X_num_array, X_cat_encoded])
        else:
             X_combined_array = X_clean[X_numeric.columns].values
             
        if normalize:
            scaler = StandardScaler()
            X_transformed = scaler.fit_transform(X_combined_array)
        else:
            X_transformed = X_combined_array
            
        return X_transformed, y_clean
    else:
        raise FileNotFoundError(f"Local files for {dataset_name} not found.")

# Setup DEAP
if not hasattr(creator, "FitnessMin"):
    creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
if not hasattr(creator, "Individual"):
    creator.create("Individual", list, fitness=creator.FitnessMin)

def _get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def _to_tensor(x, device):
    if isinstance(x, np.ndarray):
        return torch.from_numpy(x).float().to(device)
    return torch.tensor(x, dtype=torch.float32, device=device)

def _run_imputers_split(base_imputers, X_missing, train_idx, test_idx):
    X_train = X_missing[train_idx]
    X_test = X_missing[test_idx]
    
    full_outputs = {}
    
    for name, imputer in base_imputers.items():
        try:
            # Re-instantiate or clone to ensure clean state
            if name == 'mean': curr_imputer = MeanImputer()
            elif name == 'median': curr_imputer = MedianImputer()
            elif name == 'knn_5': curr_imputer = KNNImputerWrapper(n_neighbors=5)
            elif name == 'knn_10': curr_imputer = KNNImputerWrapper(n_neighbors=10)
            elif name == 'mice': curr_imputer = MICEImputerWrapper(max_iter=10, random_state=42)
            elif name == 'svd': curr_imputer = SVDImputerWrapper(rank=10)
            else: curr_imputer = clone(imputer)

            if hasattr(curr_imputer, 'fit_transform') and hasattr(curr_imputer, 'transform'):
                X_train_imputed = curr_imputer.fit_transform(X_train)
                X_test_imputed = curr_imputer.transform(X_test)
            else:
                curr_imputer.fit(X_train)
                X_train_imputed = curr_imputer.transform(X_train)
                X_test_imputed = curr_imputer.transform(X_test)
            
            output = np.zeros_like(X_missing)
            output[train_idx] = X_train_imputed
            output[test_idx] = X_test_imputed
            full_outputs[name] = output
        except Exception as e:
            # print(f"  Imputer {name} failed: {e}")
            pass
            
    return full_outputs

def process_group(group_key, entries, dataset_config):
    dataset, missing_ratio = group_key
    device = _get_device()
    results_list = []

    try:
        # 1. Load Raw Data
        X, y = local_load_and_preprocess_dataset(dataset, dataset_config, verbose=False, data_dir="datasets", normalize=False)
        
        # 2. Generate Missing Data (Seed 42)
        X_missing, _ = local_generate_missing_data(
            X.copy(),
            mechanism='MCAR',
            missing_rate=missing_ratio,
            seed=42
        )
        
        # 3. Split (Seed 42)
        indices = np.arange(X.shape[0])
        train_idx, test_idx = train_test_split(indices, test_size=0.2, random_state=42)
        
        # 4. Normalize (Fit on Train Missing)
        scaler = StandardScaler()
        scaler.fit(X_missing[train_idx])
        
        X_norm = scaler.transform(X)
        X_missing_norm = scaler.transform(X_missing)
        
        # 5. Base Imputers
        base_imputers = {
            'mean': MeanImputer(),
            'median': MedianImputer(),
            'knn_5': KNNImputerWrapper(n_neighbors=5),
            'knn_10': KNNImputerWrapper(n_neighbors=10),
            'mice': MICEImputerWrapper(max_iter=10, random_state=42),
            'svd': SVDImputerWrapper(rank=10),
        }
        
        # 6. Run Imputers
        # print(f"Running base imputers for {dataset} {missing_ratio}...", file=sys.stderr)
        imputer_outputs = _run_imputers_split(base_imputers, X_missing_norm, train_idx, test_idx)
        
        X_test = X_missing_norm[test_idx]
        y_test_true = X_norm[test_idx]
        
        # Extract Test Outputs and convert to Tensor ONCE
        imputer_outputs_test = {k: v[test_idx] for k, v in imputer_outputs.items()}
        imputer_outputs_tensors = {k: _to_tensor(v, device) for k, v in imputer_outputs_test.items()}
        
        # Setup Primitive Set
        dummy_config = {
            'functions': {
                'binary_ops': ['+', '-', '*', '/', 'min', 'max', 'pow', 'avg'],
                'unary_ops': ['sqrt', 'log', 'exp', 'abs'],
                'ternary_ops': ['if_then_else']
            }
        }
        pset = setup_primitives(dummy_config, base_imputers)

        for entry in entries:
            seed = entry['seed']
            program_strings = entry['program']
            
            try:
                # Compile
                trees = [gp.PrimitiveTree.from_string(s, pset) for s in program_strings]
                compiled_funcs = [gp.compile(t, pset) for t in trees]
                
                n_samples_test, n_features = X_test.shape
                X_test_imputed = np.zeros_like(X_test)
                
                for feature_idx, func in enumerate(compiled_funcs):
                    # Prepare arguments (Tensors)
                    args = []
                    for term_name in pset.arguments:
                        if term_name in imputer_outputs_tensors:
                            # Select column and keep it 1D tensor
                            args.append(imputer_outputs_tensors[term_name][:, feature_idx])
                        else:
                            args.append(torch.zeros(n_samples_test, device=device))
                    
                    try:
                        pred = func(*args)
                        
                        if isinstance(pred, torch.Tensor):
                            pred = pred.detach().cpu().numpy()
                        elif np.isscalar(pred): # Can happen if constant terminal
                            pred = np.full(n_samples_test, pred)
                            
                        # Ensure shape
                        if pred.ndim == 0:
                             pred = np.full(n_samples_test, pred)
                            
                        X_test_imputed[:, feature_idx] = pred
                    except Exception as e:
                        # print(f"Error evaluating feature {feature_idx}: {e}", file=sys.stderr)
                        pass

                # Restore observed
                mask = ~np.isnan(X_test)
                X_test_imputed[mask] = X_test[mask]
                
                # RMSE
                mask_test = np.isnan(X_test)
                score = np.nan
                if np.any(mask_test):
                    score = rmse(y_test_true[mask_test], X_test_imputed[mask_test])
                
                results_list.append(f"{dataset},{missing_ratio},{seed},{score}")
                
            except Exception as e:
                # print(f"Error seed {seed}: {e}", file=sys.stderr)
                results_list.append(f"{dataset},{missing_ratio},{seed},NaN")

    except Exception as e:
        print(f"Error group {group_key}: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc(file=sys.stderr)
        
    return results_list

def calculate_test_rmse():
    json_path = "results/gp_seed_experiment/gp_programs_20260125_021216.json"
    
    with open(json_path, 'r') as f:
        results = json.load(f)
    
    dataset_configs = parse_dataset_config_manual("config/datasets_config.yaml")

    # Group by (dataset, missing_ratio)
    groups = {}
    for key, entry in results.items():
        group_key = (entry['dataset'], entry['missing_ratio'])
        if group_key not in groups:
            groups[group_key] = []
        groups[group_key].append(entry)
        
    print("dataset,missing_ratio,seed,test_rmse")
    
    # Run sequentially for visibility and debugging
    # Open file for appending results immediately
    with open('test_rmse_results_incremental.csv', 'w') as f_out:
        f_out.write("dataset,missing_ratio,seed,test_rmse\n")
        
        for key in sorted(groups.keys()):
            entries = groups[key]
            config = dataset_configs[key[0]]
            
            print(f"Processing {key}...", file=sys.stderr)
            results = process_group(key, entries, config)
            
            for line in results:
                print(line) # to stdout
                f_out.write(line + "\n")
                f_out.flush()

    # Original Parallel code commented out
    # all_results = Parallel(n_jobs=1)(
    #     delayed(process_group)(key, entries, dataset_configs[key[0]]) 
    #     for key, entries in groups.items()
    # )
    
    # for group_res in all_results:
    #     for line in group_res:
    #         print(line)

if __name__ == "__main__":
    calculate_test_rmse()
