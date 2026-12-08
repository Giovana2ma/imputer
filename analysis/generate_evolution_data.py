
import sys
import os
import json
import yaml
import pickle
import argparse
import numpy as np
import torch
import pandas as pd
from pathlib import Path
from deap import gp, creator, base
from datetime import datetime
from sklearn.model_selection import train_test_split

# Adicionar diretório pai ao path
sys.path.append(str(Path(__file__).parent.parent))

from data.dataset_loader import load_and_preprocess_dataset, load_dataset_configs
from data.missingness import generate_missing_data
from imputers.simple import MeanImputer, MedianImputer
from imputers.knn_imputer import KNNImputerWrapper
from imputers.mice_imputer import MICEImputerWrapper
from imputers.svd_imputer import SVDImputerWrapper
from gp.primitives import setup_primitives
from gp.utils import generate_imputer_outputs
from evaluation.metrics import rmse

# Configurar DEAP
if not hasattr(creator, "FitnessMin"):
    creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
if not hasattr(creator, "MultiTreeIndividual"):
    creator.create("MultiTreeIndividual", list, fitness=creator.FitnessMin)

def to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return x

def load_evolution_data(pkl_path):
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    return data

def evaluate_individual_on_split(compiled_trees, X_missing, imputer_outputs, mask, X_original):
    # Predict
    X_imputed = np.zeros_like(X_missing)
    
    # Arguments for GP are columns from imputer_outputs
    # pset.arguments are ['mean', 'median', ...]
    # We assume standard order or dict-based access if we were using DEAP's eval function
    # But here we manually execute the functions
    
    # We need to know the mapping of arguments. 
    # In setup_primitives: pset.addArgument(InputType, name)
    # The compiled function expects arguments in order of definition?
    # Usually: generic primitives use *args.
    # Wait, DEAP's lambdify/compile creates a function that takes arguments matching pset.arguments.
    
    # The keys in imputer_outputs must match pset arguments order
    # 'mean', 'median', 'knn_5', 'knn_10', 'mice', 'svd' matches keys in base_imputers
    
    # Let's verify pset arg order by inspecting created pset (later)
    pass

def process_dataset_config(dataset_name, missing_ratio, seeds, results_dir, config_path):
    print(f"Processing {dataset_name} (Miss: {missing_ratio})")
    
    # 1. Load Data
    dataset_configs = load_dataset_configs("config/datasets_config.yaml")
    dataset_config = dataset_configs[dataset_name]
    X_original, _ = load_and_preprocess_dataset(dataset_name, dataset_config, verbose=False, data_dir='datasets')
    
    # 2. Generate Missing (Seed 42)
    X_missing, mask = generate_missing_data(
        X_original.copy(), mechanism='MCAR', missing_rate=missing_ratio, seed=42
    )
    
    # 3. Base Imputers (Train on Full X_missing)
    base_imputers = {
        'mean': MeanImputer(),
        'median': MedianImputer(),
        'knn_5': KNNImputerWrapper(n_neighbors=5),
        'knn_10': KNNImputerWrapper(n_neighbors=10),
        'mice': MICEImputerWrapper(max_iter=10, random_state=42),
        'svd': SVDImputerWrapper(rank=10),
    }
    
    # Fit Base Imputers
    fitted_imputers = {}
    for name, imp in base_imputers.items():
        try:
            imp.fit(X_missing)
            fitted_imputers[name] = imp
        except:
             pass
    
    imputer_outputs = generate_imputer_outputs(fitted_imputers, X_missing)
    
    # 4. Split Train/Test (Seed 42)
    indices = np.arange(X_original.shape[0])
    train_idx, test_idx = train_test_split(indices, test_size=0.2, random_state=42)
    
    X_train_orig = X_original[train_idx]
    X_test_orig = X_original[test_idx]
    
    X_train_miss = X_missing[train_idx]
    X_test_miss = X_missing[test_idx]
    
    mask_train = mask[train_idx]
    mask_test = mask[test_idx]
    
    imputer_outputs_train = {k: v[train_idx] for k, v in imputer_outputs.items()}
    imputer_outputs_test = {k: v[test_idx] for k, v in imputer_outputs.items()}
    
    # 5. Calculate Baselines RMSE on Test
    baselines_rmse = {}
    for name, out in imputer_outputs_test.items():
        if np.any(mask_test):
             val = rmse(X_test_orig[mask_test], out[mask_test])
             baselines_rmse[name] = val
        else:
             baselines_rmse[name] = 0.0
             
    # 6. Setup Primitives (for compilation)
    with open(config_path, 'r') as f:
        gp_config = yaml.safe_load(f)
    pset = setup_primitives(gp_config, imputer_outputs)
    arg_names = pset.arguments # This is important
    
    results = {}
    
    for seed in seeds:
        print(f"  Seed {seed}...")
        # Find pickle file
        # Pattern: evolution_{dataset}_miss{ratio}_seed{seed}_*.pkl
        # We need to find the specific file
        pattern = f"evolution_{dataset_name}_miss{missing_ratio}_seed{seed}_*.pkl"
        files = list(Path(results_dir).glob(pattern))
        if not files:
            print(f"    File not found for seed {seed}")
            continue
            
        # Pick the most recent one if multiple
        files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
        pkl_file = files[0]
        
        try:
            evolution_data = load_evolution_data(pkl_file)
        except Exception as e:
            print(f"    Error loading pickle: {e}")
            continue
            
        gen_train_rmse = []
        gen_test_rmse = []
        
        # Evolution data is a list of dicts: [{'generation': 0, 'individuals': [...]}, ...]
        # OR: earlier we saw it as a list where first element is gen 0. 
        # Actually in the run_gp_with_seed snippet: 'evolution_history': gp.evolution_history_
        # gp.evolution_history_ is appended each generation.
        
        for gen_info in evolution_data:
            if not isinstance(gen_info, dict) or 'individuals' not in gen_info:
                continue
                
            # Find best individual in this generation
            # Best is min fitness
            individuals = gen_info['individuals']
            best_ind = min(individuals, key=lambda x: x['fitness'])
            
            # Compile
            program_strings = best_ind['programs']
            compiled_funcs = []
            
            try:
                for tree_str in program_strings:
                    tree = gp.PrimitiveTree.from_string(tree_str, pset)
                    func = gp.compile(tree, pset)
                    compiled_funcs.append(func)
                    
                # Evaluate on Train
                # Prepare args
                train_args = [imputer_outputs_train[name] for name in arg_names]
                # We need column vectors for each feature if we process feature by feature
                # BUT the GP predicts ONE feature at a time (MultiTree)
                # Compiled func: func(*args) where args are COLUMNS for one feature.
                # Wait, setup_primitives defines args as: InputType (array)
                # GPImputer predicts column j using tree j.
                # The tree expects arguments corresponding to the j-th column of the inputs?
                # No, standard GP uses the same tree structure.
                # imputer_outputs[name] is (N, D).
                # compiled_funcs[j] is for feature j.
                # It expects args: input1[:, j], input2[:, j]...
                
                # Check metrics.py/rmse implementation or gp_imputer.py:
                # In gp_imputer.py: X_imputed[:, i] = func(*[imputer_outputs[name][:, i] for name in self.pset.arguments])
                
                # TRAIN RMSE
                train_rmse_val = 0
                # We can calculate RMSE on 'mask_train'. 
                # Note: The 'fitness' in logbook is likely the sum of RMSEs or Mean RMSE?
                # Usually we sum them. Or avg. It depends on `fitness.py`.
                # Assuming RMSE per column, aggregated.
                # Let's compute global RMSE for simplicity (on all missing values)
                
                # Calculate prediction matrix
                X_pred_train = np.zeros_like(X_train_miss)
                for i, func in enumerate(compiled_funcs):
                    col_args = [imputer_outputs_train[name][:, i] for name in arg_names]
                    res = func(*col_args)
                    X_pred_train[:, i] = to_numpy(res)
                    
                if np.any(mask_train):
                    t_rmse = rmse(X_train_orig[mask_train], X_pred_train[mask_train])
                    gen_train_rmse.append(t_rmse)
                else:
                    gen_train_rmse.append(0.0)
                    
                # TEST RMSE
                X_pred_test = np.zeros_like(X_test_miss)
                for i, func in enumerate(compiled_funcs):
                    col_args = [imputer_outputs_test[name][:, i] for name in arg_names]
                    res = func(*col_args)
                    X_pred_test[:, i] = to_numpy(res)
                    
                if np.any(mask_test):
                    te_rmse = rmse(X_test_orig[mask_test], X_pred_test[mask_test])
                    gen_test_rmse.append(te_rmse)
                else:
                    gen_test_rmse.append(0.0)
                    
            except Exception as e:
                print(f"Error evaluating gen: {e}")
                gen_train_rmse.append(np.nan)
                gen_test_rmse.append(np.nan)

        results[seed] = {
            'train': gen_train_rmse,
            'test': gen_test_rmse
        }
        
    return {
        'baselines': baselines_rmse,
        'curves': results
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results/gp_seed_experiment")
    parser.add_argument("--output", default="evolution_curves.json")
    args = parser.parse_args()
    
    datasets = [
        "australian_credit", "ionosphere", "sonar", "spectf_heart", 
        "statlog_heart", "wdbc", "german_credit", "default_credit",
        "spambase", "yeast" # Assuming these are the 10
    ]
    ratios = [0.1, 0.2, 0.3]
    seeds = [48, 101, 202, 404, 505, 606, 707, 808, 909, 1001]
    
    # Check which ones exist
    final_data = {}
    
    for dataset in datasets:
        final_data[dataset] = {}
        for ratio in ratios:
            # Check if we have logs
            pattern = f"evolution_{dataset}_miss{ratio}_seed*_*.pkl"
            if not list(Path(args.results_dir).glob(pattern)):
                continue
                
            data = process_dataset_config(dataset, ratio, seeds, args.results_dir, "config/gp_config_classifier.yaml")
            final_data[dataset][ratio] = data
            
    with open(args.output, 'w') as f:
        json.dump(final_data, f, indent=2)
        
if __name__ == "__main__":
    main()
