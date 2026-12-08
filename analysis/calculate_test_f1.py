import pandas as pd
import numpy as np
import os
import sys
import json
import logging
import re
import traceback
from tqdm import tqdm
import torch
import os

# Disable CUDA to avoid OOM in parallel execution and tensor conversion errors
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from deap import gp, creator, base

# Add workspace root to path
sys.path.append(os.getcwd())

# Import wrappers
from imputers.knn_imputer import KNNImputerWrapper
from imputers.mice_imputer import MICEImputerWrapper
from imputers.svd_imputer import SVDImputerWrapper
# Import GP components
from gp.operators import protected_div, protected_log, protected_sqrt, if_then_else, safe_add, safe_sub, safe_mul, safe_abs, safe_min, safe_max, average

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

# --- GP Setup ---
def get_base_pset(imputer_names):
    pset = gp.PrimitiveSet("MAIN", len(imputer_names))
    pset.addPrimitive(safe_add, 2, name="add")
    pset.addPrimitive(safe_sub, 2, name="sub")
    pset.addPrimitive(safe_mul, 2, name="mul")
    pset.addPrimitive(protected_div, 2, name="div")
    pset.addPrimitive(safe_max, 2, name="max")
    pset.addPrimitive(safe_min, 2, name="min")
    pset.addPrimitive(protected_log, 1, name="log")
    pset.addPrimitive(protected_sqrt, 1, name="sqrt")
    pset.addPrimitive(safe_abs, 1, name="abs")
    pset.addPrimitive(np.tanh, 1, name="tanh")
    pset.addPrimitive(if_then_else, 3, name="if_then_else")
    pset.addPrimitive(average, 2, name="avg")
    
    # Rename arguments
    for i, name in enumerate(imputer_names):
        pset.renameArguments(**{f'ARG{i}': name})
    return pset

# Initialize DEAP classes if not exists
if not hasattr(creator, "FitnessMin"):
    creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
if not hasattr(creator, "Individual"):
    creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMin)

def parse_dataset_config_manual(config_path):
    datasets = {}
    current_dataset = None
    with open(config_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'): continue
            if line.endswith(':'):
                key = line[:-1]
                if key not in ['datasets', 'training']:
                    current_dataset = key
                    datasets[current_dataset] = {}
            elif current_dataset and ':' in line:
                key, value = line.split(':', 1)
                datasets[current_dataset][key.strip()] = value.strip().replace('"','')
    return datasets

def load_dataset(name):
    path = f"datasets/{name}.csv" 
    features_path = f"datasets/{name}_features.csv"
    targets_path = f"datasets/{name}_targets.csv"
    
    X, y = None, None
    # Priority: Features/Targets split files
    if os.path.exists(features_path) and os.path.exists(targets_path):
        try:
            X_df = pd.read_csv(features_path)
            y_df = pd.read_csv(targets_path)
            
            if y_df.shape[1] == 1:
                y_raw = y_df.iloc[:, 0].values
            else:
                 y_raw = y_df.values.ravel()

            if y_df.select_dtypes(include=['object', 'string', 'category']).shape[1] > 0:
                 le = LabelEncoder()
                 y = le.fit_transform(y_raw)
            elif isinstance(y_raw[0], str):
                 le = LabelEncoder()
                 y = le.fit_transform(y_raw)
            else:
                 y = y_raw
            
            X_num = X_df.select_dtypes(include=[np.number])
            X_cat = X_df.select_dtypes(exclude=[np.number])
            
            if not X_cat.empty:
                enc = OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore')
                X_cat_enc = enc.fit_transform(X_cat)
                X = np.hstack([X_num.values, X_cat_enc]) if not X_num.empty else X_cat_enc
            else:
                X = X_num.values
                
        except Exception as e:
            logger.error(f"Error loading split files for {name}: {e}")
            pass

    # Fallback to single file
    if X is None and os.path.exists(path):
        try:
            df = pd.read_csv(path)
            X_raw = df.iloc[:, :-1]
            y_raw = df.iloc[:, -1].values
            
            if isinstance(y_raw[0], str):
                le = LabelEncoder()
                y = le.fit_transform(y_raw)
            else:
                y = y_raw
                
            X_num = X_raw.select_dtypes(include=[np.number])
            X_cat = X_raw.select_dtypes(exclude=[np.number])
            
            if not X_cat.empty:
                enc = OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore')
                X_cat_enc = enc.fit_transform(X_cat)
                X = np.hstack([X_num.values, X_cat_enc]) if not X_num.empty else X_cat_enc
            else:
                X = X_num.values
        except Exception as e:
            logger.error(f"Error loading single file for {name}: {e}")
            pass
            
    if X is None:
        logger.error(f"Failed to load dataset {name}")

    return X, y

def introduce_missingness(X, ratio, seed):
    rng = np.random.RandomState(seed)
    mask = rng.rand(*X.shape) < ratio
    X_missing = X.copy()
    X_missing[mask] = np.nan
    return X_missing, mask

def get_baseline_params(optuna_csv_path):
    df = pd.read_csv(optuna_csv_path)
    # Deduplicate: get best per (dataset, ratio, imputer)
    best_results = []
    metric_col = 'fitness' if 'fitness' in df.columns else 'value'
    
    grouped = df.groupby(['dataset', 'missing_ratio', 'imputer'])
    for (dataset, ratio, imputer), group in grouped:
        best_row = group.loc[group[metric_col].idxmin()]
        best_results.append(best_row)
    return best_results

def get_all_gp_programs(gp_data):
    # Depending on structure, either list or dict
    if isinstance(gp_data, dict):
        entries = list(gp_data.values())
    else:
        entries = gp_data
        
    valid_entries = []
    for entry in entries:
        d = entry.get('dataset') or entry.get('dataset_name')
        r = entry.get('missing_ratio')
        # We don't strictly need fitness to run the program, but good to check validity
        if d is None or r is None: continue
        valid_entries.append(entry)
        
    return valid_entries

def evaluate_downstream(X_imp, y_train, X_test_imp, y_test, dataset_name="unknown"):
    try:
        clf = LogisticRegression(max_iter=5000, random_state=42, n_jobs=1, solver='lbfgs')
        # Check for NaNs
        if np.isnan(X_imp).any():
            logger.error(f"NaNs in Train for {dataset_name}. Count: {np.isnan(X_imp).sum()}")
            return np.nan
        if np.isnan(X_test_imp).any():
             logger.error(f"NaNs in Test for {dataset_name}. Count: {np.isnan(X_test_imp).sum()}")
             return np.nan

        clf.fit(X_imp, y_train)
        preds = clf.predict(X_test_imp)
        avg_type = 'macro' if len(np.unique(y_train)) > 2 else 'binary'
        return f1_score(y_test, preds, average=avg_type)
    except Exception as e:
        logger.error(f"Evaluation failed for {dataset_name}: {e}")
        traceback.print_exc()
        return np.nan

# --- Task Processors ---

def process_baseline_task(config, dataset_name, ratio, datasets_map):
    try:
        X, y = load_dataset(dataset_name)
        if X is None: return None
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        X_train_miss, _ = introduce_missingness(X_train_scaled, ratio, seed=42)
        X_test_miss, _ = introduce_missingness(X_test_scaled, ratio, seed=42)
        
        imputer_name = config['imputer']
        
        imp = None
        if imputer_name == 'knn':
            k = int(config['n_neighbors']) if pd.notna(config['n_neighbors']) else 5
            w = config['weights'] if pd.notna(config['weights']) else 'uniform'
            m = config['metric'] if pd.notna(config['metric']) else 'nan_euclidean'
            imp = KNNImputer(n_neighbors=k, weights=w, metric=m)
        elif imputer_name == 'mice':
            nf_val = config.get('n_nearest_features')
            nf = int(nf_val) if pd.notna(nf_val) else None
            max_iter = int(config['max_iter']) if pd.notna(config.get('max_iter')) else 10
            tol = float(config['tol']) if pd.notna(config.get('tol')) else 1e-3
            imp = IterativeImputer(max_iter=max_iter, tol=tol, 
                                 imputation_order=config.get('imputation_order', 'ascending'), 
                                 initial_strategy=config.get('initial_strategy', 'mean'),
                                 n_nearest_features=nf, random_state=42)
        elif imputer_name == 'svd':
            rank = int(config['rank']) if pd.notna(config.get('rank')) else 5
            imp = SVDImputerWrapper(rank=rank, max_iter=100, tol=1e-4)
        elif imputer_name == 'mean':
            imp = SimpleImputer(strategy='mean')
        elif imputer_name == 'median':
            imp = SimpleImputer(strategy='median')
        else: # Simple/others
            imp = SimpleImputer(strategy='mean')

        imp.fit(X_train_miss)
        # Re-fit/transform pattern depends on imputer.
        # Standard: fit on train, transform train/test
        X_train_fill = imp.transform(X_train_miss)
        X_test_fill = imp.transform(X_test_miss)
        
        score = evaluate_downstream(X_train_fill, y_train, X_test_fill, y_test, dataset_name)
        
        return {
            'dataset': dataset_name, 'missing_ratio': ratio, 'method': imputer_name,
            'seed': 'optuna', 'f1_score': score
        }
    except Exception as e:
        logger.error(f"Baseline error {dataset_name} {imputer_name}: {e}")
        traceback.print_exc()
        return None

def process_gp_task(entry, dataset_name, ratio, datasets_map):
    try:
        X, y = load_dataset(dataset_name)
        if X is None: return None
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        X_train_miss, _ = introduce_missingness(X_train_scaled, ratio, seed=42)
        X_test_miss, _ = introduce_missingness(X_test_scaled, ratio, seed=42)
        
        program_list = entry.get('program') or entry.get('individual')
        if not program_list: return None
        
        # Identify required imputers
        # Add regex search for knn_X, mice, svd etc
        full_prog_str = " ".join(program_list)
        
        regex_imps = re.findall(r'(knn_\d+|mice|svd|missforest|mean|median)', full_prog_str)
        required = set(regex_imps)
        if not required: 
            required.add('mean')

        outputs_train = {}
        outputs_test = {}
        
        def get_imp(name):
            if 'knn' in name:
                parts = name.split('_')
                k = int(parts[1]) if len(parts)>1 and parts[1].isdigit() else 5
                return KNNImputer(n_neighbors=k)
            if 'mice' in name:
                return IterativeImputer(max_iter=10, random_state=42)
            if 'svd' in name:
                return SVDImputerWrapper(rank=5) 
            if name == 'mean': return SimpleImputer(strategy='mean')
            if name == 'median': return SimpleImputer(strategy='median')
            return SimpleImputer(strategy='mean')

        for name in required:
            imp = get_imp(name)
            imp.fit(X_train_miss)
            outputs_train[name] = imp.transform(X_train_miss)
            outputs_test[name] = imp.transform(X_test_miss)

        required_sorted = sorted(list(required))
        pset = get_base_pset(required_sorted)
        
        X_train_final = X_train_miss.copy()
        X_test_final = X_test_miss.copy()
        
        for i, tree_str in enumerate(program_list):
            if i >= X_train.shape[1]: break
            
            expr = gp.PrimitiveTree.from_string(tree_str, pset)
            func = gp.compile(expr, pset)
            
            args_train = [outputs_train[name][:, i] for name in required_sorted]
            args_test = [outputs_test[name][:, i] for name in required_sorted]
            
            pred_train = func(*args_train)
            pred_test = func(*args_test)
            
            if isinstance(pred_train, torch.Tensor): pred_train = pred_train.detach().cpu().numpy()
            if isinstance(pred_test, torch.Tensor): pred_test = pred_test.detach().cpu().numpy()
            
            if np.isscalar(pred_train): pred_train = np.full(X_train.shape[0], pred_train)
            if np.isscalar(pred_test): pred_test = np.full(X_test.shape[0], pred_test)
            
            mask_tr = np.isnan(X_train_final[:, i])
            X_train_final[mask_tr, i] = pred_train[mask_tr]
            
            mask_te = np.isnan(X_test_final[:, i])
            X_test_final[mask_te, i] = pred_test[mask_te]

        score = evaluate_downstream(X_train_final, y_train, X_test_final, y_test, dataset_name)
        
        return {
            'dataset': dataset_name, 'missing_ratio': ratio, 'method': 'GP',
            'seed': entry.get('seed'), 'f1_score': score
        }
            
    except Exception as e:
        logger.error(f"GP error {dataset_name}: {e}")
        traceback.print_exc()
        return None

def main():
    optuna_file = 'results/optuna_optimization/all_optimization_results_20260125_000720.csv'
    gp_json_file = 'results/gp_seed_experiment/gp_programs_20260125_021240.json'
    datasets_yaml = 'config/datasets_config.yaml'
    
    print(f"Reading GP data from {gp_json_file}...")
    with open(gp_json_file, 'r') as f:
        gp_data = json.load(f)
        
    print(f"Reading Optuna data from {optuna_file}...")
    baseline_configs = get_baseline_params(optuna_file)
    datasets_map = parse_dataset_config_manual(datasets_yaml)
    
    # Baselines
    from collections import defaultdict
    baselines_by_data = defaultdict(list)
    for b in baseline_configs:
        baselines_by_data[(b['dataset'], b['missing_ratio'])].append(b)
        
    baseline_tasks = []
    for (d_name, ratio), configs in baselines_by_data.items():
        for config in configs:
            baseline_tasks.append((config, d_name, ratio, datasets_map))
            
    print(f"Running {len(baseline_tasks)} Baseline tasks...")
    baseline_results = Parallel(n_jobs=-1)(
        delayed(process_baseline_task)(c, d, r, m) for c, d, r, m in tqdm(baseline_tasks)
    )

    # Add Mean/Median tasks
    simple_tasks = []
    for (d_name, ratio) in baselines_by_data.keys():
        simple_tasks.append(({'imputer': 'mean'}, d_name, ratio, datasets_map))
        simple_tasks.append(({'imputer': 'median'}, d_name, ratio, datasets_map))
        
    print(f"Running {len(simple_tasks)} Simple Imputer tasks...")
    simple_results = Parallel(n_jobs=-1)(
        delayed(process_baseline_task)(c, d, r, m) for c, d, r, m in tqdm(simple_tasks)
    )
    
    # GP - Select Best Individuals
    gp_entries = get_all_gp_programs(gp_data)
    print(f"Found {len(gp_entries)} GP individuals (all seeds).")

    gp_tasks = []
    for entry in gp_entries:
        d_name = entry.get('dataset') or entry.get('dataset_name')
        ratio = entry.get('missing_ratio')
        if d_name and ratio is not None:
             gp_tasks.append((entry, d_name, ratio, datasets_map))
             
    print(f"Running {len(gp_tasks)} GP tasks...")
    # Reduce n_jobs if GP compilation is heavy or memory intensive
    gp_results = Parallel(n_jobs=-1)(
         delayed(process_gp_task)(e, d, r, m) for e, d, r, m in tqdm(gp_tasks)
    )
    
    final_results = [r for r in baseline_results if r] + [r for r in simple_results if r] + [r for r in gp_results if r]
    
    df_res = pd.DataFrame(final_results)
    print("Results summary per method:")
    if not df_res.empty:
        print(df_res['method'].value_counts())
        
    df_res.to_csv('test_f1_results.csv', index=False)
    print("Saved test_f1_results.csv")

if __name__ == "__main__":
    main()
