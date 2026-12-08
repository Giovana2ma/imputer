
import os
import sys
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from deap import gp
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from data.dataset_loader import load_and_preprocess_dataset, load_dataset_configs
from data.missingness import generate_missing_data
from imputers.simple import MeanImputer, MedianImputer
from imputers.knn_imputer import KNNImputerWrapper
from imputers.mice_imputer import MICEImputerWrapper
from imputers.svd_imputer import SVDImputerWrapper
from gp.primitives import setup_primitives
from gp.operators import (
    protected_div, protected_sqrt, protected_log, protected_exp, protected_pow,
    safe_min, safe_max, safe_abs, if_then_else,
    safe_add, safe_sub, safe_mul, majority_vote, average, binary_step
)

def rebuild_gp_function(program_str, pset):
    """Rebuilds a compiled function from a string representation using a specific PrimitiveSet."""
    tree = gp.PrimitiveTree.from_string(program_str, pset)
    return gp.compile(tree, pset)

def apply_gp_imputer(best_program_strs, X_test, base_imputers_outputs):
    """
    Applies the GP model (list of program strings) to the test data.
    
    Args:
        best_program_strs: List of strings, one per feature.
        X_test: Data to impute (used mainly for shape and restoring known values).
        base_imputers_outputs: Dictionary with outputs of base imputers on X_test.
        
    Returns:
        X_imputed: The imputed dataset.
    """
    n_features = len(best_program_strs)
    n_samples = X_test.shape[0]
    
    # Setup PrimitiveSet to match the one used during training
    # The order of arguments in the pset depends on `imputer_outputs.keys()`.
    # Warning: The order MUST be the same as used during training.
    # In `optimize_gp_params.py`, `base_imputers_opt` dictionary controls the order.
    # It was defined as:
    # base_imputers_opt = {
    #     'mean': ..., 'knn_5': ..., 'knn_10': ..., 'median': ..., 'svd': ..., 'mice': ...
    # }
    
    imputer_keys = list(base_imputers_outputs.keys())
    pset = gp.PrimitiveSet("MAIN", len(imputer_keys))
    for i, imp_name in enumerate(imputer_keys):
        pset.renameArguments(**{f'ARG{i}': imp_name})
        
    # Add primitives (all possible ones to ensure parsing works)
    pset.addPrimitive(safe_add, 2, name='add')
    pset.addPrimitive(safe_sub, 2, name='sub')
    pset.addPrimitive(safe_mul, 2, name='mul')
    pset.addPrimitive(protected_div, 2, name='div')
    pset.addPrimitive(safe_min, 2, name='min')
    pset.addPrimitive(safe_max, 2, name='max')
    pset.addPrimitive(average, 2, name='avg')
    pset.addPrimitive(binary_step, 1, name='step')
    
    X_imputed = np.zeros_like(X_test, dtype=float)
    
    for feature_idx, prog_str in enumerate(best_program_strs):
        try:
            func = rebuild_gp_function(prog_str, pset)
            
            # Prepare arguments
            # Inputs to function are arrays (N_samples,)
            args = [base_imputers_outputs[name][:, feature_idx] for name in imputer_keys]
            
            prediction = func(*args)
            
            # Handle scalars
            if not isinstance(prediction, np.ndarray):
                prediction = np.full(n_samples, prediction)
                
            X_imputed[:, feature_idx] = prediction
            
        except Exception as e:
            print(f"Error rebuilding/executing tree for feature {feature_idx}: {e}")
            # Fallback to mean if fails
            X_imputed[:, feature_idx] = base_imputers_outputs['mean'][:, feature_idx]

    # Restore known values
    mask = ~np.isnan(X_test)
    X_imputed[mask] = X_test[mask]
    
    return X_imputed

def main():
    results_dir = Path("results/gp_optimization")
    if not results_dir.exists():
        results_dir = Path("results/gp_optimization_teste") # Fallback
    
    if not results_dir.exists():
        print(f"Directory {results_dir} does not exist.")
        return

    # 1. Identify Datasets and Ratios
    yaml_files = list(results_dir.glob("best_params_*.yaml"))
    
    if not yaml_files:
        print(f"No results found in {results_dir}")
        return

    # Group by dataset
    datasets_found = set()
    for f in yaml_files:
        parts = f.name.split('_')
        # Format: best_params_gp_{dataset}_miss{ratio}_fold{fold}_{timestamp}.yaml
        
        # Heuristic to parse dataset name
        try:
            miss_idx = [i for i, p in enumerate(parts) if p.startswith('miss')][0]
            dataset_name = "_".join(parts[3:miss_idx]) # skipping best_params_gp
            datasets_found.add(dataset_name)
        except:
             continue
             
    print(f"Datasets found: {datasets_found}")
    
    ratios = [0.1, 0.2, 0.3]
    
    # Base Imputers Definition (Must match optimize_gp_params.py)
    base_imputers_def = {
        'mean': MeanImputer(),
        'knn_5': KNNImputerWrapper(n_neighbors=5),
        'knn_10': KNNImputerWrapper(n_neighbors=10),
        'median': MedianImputer(),
        'svd': SVDImputerWrapper(rank=10),
        'mice': MICEImputerWrapper(max_iter=10, random_state=42)
    }

    # Load all configs once
    try:
        all_configs = load_dataset_configs()
    except Exception as e:
        print(f"Error loading configs: {e}")
        return

    sns.set_style("whitegrid")
    
    # Create plots directory if it doesn't exist
    plots_dir = Path("analysis/plots")
    plots_dir.mkdir(parents=True, exist_ok=True)

    for dataset_name in datasets_found:
        print(f"\nProcessing Dataset: {dataset_name}")
        
        try:
            # Load Original Data
            if dataset_name not in all_configs:
                print(f"  Config for {dataset_name} not found. Skipping.")
                continue
                
            dataset_config = all_configs[dataset_name]
            X_original_raw, _ = load_and_preprocess_dataset(dataset_name, dataset_config, verbose=False, normalize=False)
            X_original_raw = X_original_raw.astype(float)
            
            n_features = X_original_raw.shape[1]
            feature_names = [f"Feature {i}" for i in range(n_features)]
            
            # Dictionary to store full imputed datasets for each ratio
            # Key: ratio, Value: X_imputed_full
            imputed_datasets = {}
            
            valid_ratios = []

            for ratio in ratios:
                ratio_int = int(ratio * 100)
                print(f"  Ratio: {ratio} ({ratio_int}%)")
                
                # Reconstruct Full Dataset for this ratio by combining folds
                X_imputed_full = np.zeros_like(X_original_raw)
                
                # Generate Missing Data (to get same folds)
                X_missing_generated, _ = generate_missing_data(X_original_raw.copy(), 'MCAR', ratio, seed=42)
                
                skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
                # y is needed for StratifiedKFold
                _, y = load_and_preprocess_dataset(dataset_name, dataset_config, verbose=False, normalize=False) # Reload y
                
                folds_processed = 0
                
                for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X_missing_generated, y)):
                    # Find YAML for this fold
                    # Pattern: best_params_gp_{dataset_name}_miss{ratio_int}_fold{fold_idx}_*.yaml
                    pattern = f"best_params_gp_{dataset_name}_miss{ratio_int}_fold{fold_idx}_*.yaml"
                    matches = list(results_dir.glob(pattern))
                    
                    if not matches:
                        print(f"    Missing results for Fold {fold_idx}")
                        continue
                    
                    # Take the latest one
                    matches.sort(key=os.path.getmtime, reverse=True)
                    yaml_path = matches[0]
                    
                    with open(yaml_path, 'r') as f:
                        res = yaml.safe_load(f)
                        
                    best_programs = res.get('best_program_str')
                    if not best_programs:
                        best_programs = res.get('best_individual')
                        
                    if not best_programs:
                        print(f"    No program string or best_individual in {yaml_path}")
                        continue
                        
                    # Prepare Data for this Fold
                    X_train = X_missing_generated[train_idx]
                    X_test = X_missing_generated[test_idx]
                    
                    # Standard Scaler (Fit on Train, Transform Test)
                    scaler = StandardScaler()
                    X_train_norm = scaler.fit_transform(X_train)
                    X_test_norm = scaler.transform(X_test)
                    
                    # Prepare Base Imputers Outputs for TEST
                    # Fit on Train
                    outputs_test = {}
                    for name, imp in base_imputers_def.items():
                        imp.fit(X_train_norm)
                        outputs_test[name] = imp.transform(X_test_norm)
                        
                    # Add aliases for compatibility with different valid/legacy names
                    if 'knn_5' in outputs_test:
                        outputs_test['knn'] = outputs_test['knn_5']
                        
                    # Apply GP Imputer
                    X_test_imputed_norm = apply_gp_imputer(best_programs, X_test_norm, outputs_test)
                    
                    # Inverse Transform to get back original scale
                    X_test_imputed = scaler.inverse_transform(X_test_imputed_norm)
                    
                    # Store in Full Array
                    X_imputed_full[test_idx] = X_test_imputed
                    
                    folds_processed += 1
                
                if folds_processed == 5:
                    imputed_datasets[ratio] = X_imputed_full
                    valid_ratios.append(ratio)
                else:
                    print(f"    Incomplete folds for ratio {ratio}. Skipping.")

            # --- PLOTTING ---
            print(f"  Generating plots for {dataset_name}...")
            
            n_cols = 3
            n_rows = (n_features + n_cols - 1) // n_cols
            
            # Using subplots
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
            if n_features == 1:
                axes = np.array([axes])
            axes = axes.flatten()
            
            colors = {0.1: 'blue', 0.2: 'green', 0.3: 'red'}
            
            for i in range(n_features):
                ax = axes[i]
                
                # Plot Original Density
                try:
                    sns.kdeplot(X_original_raw[:, i], ax=ax, color='black', fill=True, alpha=0.1, label='Original', linewidth=2)
                except Exception as e_plot:
                    print(f"    Could not plot kde for feature {i}: {e_plot}")
                    # Try histogram if kde fails (e.g. constant data)
                    ax.hist(X_original_raw[:, i], color='black', alpha=0.1, label='Original', density=True)

                # Plot Imputed Densities
                for r in valid_ratios:
                    if r in imputed_datasets:
                        X_imp = imputed_datasets[r]
                        label = f'GP {int(r*100)}%'
                        try:
                            sns.kdeplot(X_imp[:, i], ax=ax, color=colors[r], label=label, linestyle='--')
                        except:
                             ax.hist(X_imp[:, i], color=colors[r], label=label, density=True, histtype='step', linestyle='--')
                
                ax.set_title(f"Feature {i}")
                ax.legend()
            
            # Hide unused subplots
            for i in range(n_features, len(axes)):
                axes[i].axis('off')

            plt.tight_layout()
            plot_path = plots_dir / f"histograms_gp_{dataset_name}.png"
            plt.savefig(plot_path)
            print(f"  Saved plot to {plot_path}")
            plt.close()

        except Exception as e:
            print(f"Error processing {dataset_name}: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    main()
