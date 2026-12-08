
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
from sklearn.metrics import mean_squared_error

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from data.dataset_loader import load_and_preprocess_dataset, load_dataset_configs
from data.missingness import generate_missing_data
from imputers.simple import MeanImputer, MedianImputer
from imputers.knn_imputer import KNNImputerWrapper
from imputers.mice_imputer import MICEImputerWrapper
from imputers.svd_imputer import SVDImputerWrapper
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
    n_features = len(best_program_strs)
    n_samples = X_test.shape[0]
    
    imputer_keys = list(base_imputers_outputs.keys())
    pset = gp.PrimitiveSet("MAIN", len(imputer_keys))
    for i, imp_name in enumerate(imputer_keys):
        pset.renameArguments(**{f'ARG{i}': imp_name})
        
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
            args = [base_imputers_outputs[name][:, feature_idx] for name in imputer_keys]
            prediction = func(*args)
            
            if not isinstance(prediction, np.ndarray):
                prediction = np.full(n_samples, prediction)
                
            X_imputed[:, feature_idx] = prediction
        except Exception as e:
            # Fallback
            X_imputed[:, feature_idx] = base_imputers_outputs['mean'][:, feature_idx]

    mask = ~np.isnan(X_test)
    X_imputed[mask] = X_test[mask]
    
    return X_imputed

def main():
    results_dir = Path("results/gp_optimization")
    if not results_dir.exists():
        results_dir = Path("results/gp_optimization_teste") 
    
    if not results_dir.exists():
        print(f"Directory {results_dir} does not exist.")
        return

    # Filter only australian_credit
    target_dataset = 'australian_credit'
    print(f"Processing Dataset: {target_dataset}")
    
    try:
        all_configs = load_dataset_configs()
        if target_dataset not in all_configs:
            print("Config not found")
            return
        dataset_config = all_configs[target_dataset]
    except Exception as e:
        print(f"Error loading configs: {e}")
        return

    ratios = [0.1, 0.3]
    
    # Imputers used for GP inputs (must match training keys)
    gp_input_imputers_def = {
        'mean': MeanImputer(),
        'knn_5': KNNImputerWrapper(n_neighbors=5),
        'knn_10': KNNImputerWrapper(n_neighbors=10),
        'median': MedianImputer(),
        'svd': SVDImputerWrapper(rank=10),
        'mice': MICEImputerWrapper(max_iter=10, random_state=42)
    }
    
    # Mapping for Baselines visualization
    # key in gp_input_imputers_def -> Display Name
    baselines_to_plot = {
        'mean': 'MEAN',
        'median': 'MEDIAN',
        'knn_5': 'KNN',
        'mice': 'MICE',
        'svd': 'SVD'
    }
    
    all_methods = list(baselines_to_plot.values()) + ['GP']

    sns.set_style("whitegrid")
    plots_dir = Path("analysis/plots")
    plots_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Load Original Data
        X_original_raw, _ = load_and_preprocess_dataset(target_dataset, dataset_config, verbose=False, normalize=False)
        X_original_raw = X_original_raw.astype(float)
        
        n_features = X_original_raw.shape[1]
        
        # Structure: results[ratio][feature_idx][method] = [rmse_fold0, rmse_fold1, ...]
        results = {r: {f: {m: [] for m in all_methods} for f in range(n_features)} for r in ratios}
        
        for ratio in ratios:
            ratio_int = int(ratio * 100)
            print(f"  Ratio: {ratio} ({ratio_int}%)")
            
            # Recreate missing data and splits
            X_missing_generated, _ = generate_missing_data(X_original_raw.copy(), 'MCAR', ratio, seed=42)
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            _, y = load_and_preprocess_dataset(target_dataset, dataset_config, verbose=False, normalize=False)

            for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X_missing_generated, y)):
                # --- Prepare Data ---
                X_train = X_missing_generated[train_idx]
                X_test = X_missing_generated[test_idx]
                X_test_true = X_original_raw[test_idx]
                
                scaler = StandardScaler()
                X_train_norm = scaler.fit_transform(X_train) 
                X_test_norm = scaler.transform(X_test)
                
                # --- Run Base Imputers (for GP inputs AND Baseline evaluation) ---
                outputs_test_norm = {} # keyed by 'mean', 'knn_5' etc
                
                for key, imp in gp_input_imputers_def.items():
                    try:
                        # Clone/Reset imputer? Wrapper usually resets on fit? assuming yes or safe enough
                        imp.fit(X_train_norm)
                        outputs_test_norm[key] = imp.transform(X_test_norm)
                        
                        # Evaluate Baseline if it is in our plot list
                        if key in baselines_to_plot:
                            method_name = baselines_to_plot[key]
                            X_test_imp_base = scaler.inverse_transform(outputs_test_norm[key])
                            
                            for f in range(n_features):
                                mask_f = np.isnan(X_test[:, f])
                                if np.sum(mask_f) > 0:
                                    mse = mean_squared_error(X_test_true[mask_f, f], X_test_imp_base[mask_f, f])
                                    results[ratio][f][method_name].append(np.sqrt(mse))
                    except Exception as e:
                         print(f"Error in base imputer {key} fold {fold_idx}: {e}")

                # --- Run GP ---
                pattern = f"best_params_gp_{target_dataset}_miss{ratio_int}_fold{fold_idx}_*.yaml"
                matches = list(results_dir.glob(pattern))
                if matches:
                    matches.sort(key=os.path.getmtime, reverse=True)
                    yaml_path = matches[0]
                    with open(yaml_path, 'r') as f:
                        res = yaml.safe_load(f)
                    best_programs = res.get('best_program_str') or res.get('best_individual')
                    
                    if best_programs:
                         try:
                            # Apply GP
                            # Add alias if needed for GP reconstruction (e.g. if code uses 'knn' but we have 'knn_5')
                            # The apply_gp_imputer uses keys from outputs_test_norm.
                            
                            X_test_gp_norm = apply_gp_imputer(best_programs, X_test_norm, outputs_test_norm)
                            X_test_gp = scaler.inverse_transform(X_test_gp_norm)
                            
                            for f in range(n_features):
                                mask_f = np.isnan(X_test[:, f])
                                if np.sum(mask_f) > 0:
                                    mse = mean_squared_error(X_test_true[mask_f, f], X_test_gp[mask_f, f])
                                    results[ratio][f]['GP'].append(np.sqrt(mse))
                         except Exception as e:
                             print(f"GP application error fold {fold_idx}: {e}")

        # --- PLOTTING ---
        print(f"  Generating combined boxplots for {target_dataset}...")
        
        # Selected features as requested: 1, 8, 10, 11 (in col columns) and Missing Rates in rows
        features_of_interest = [1, 8, 10, 11]
        n_rows = len(ratios) # 3 missing rates
        n_cols = len(features_of_interest) # 4 features
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 6))
        # Ensure axes is 2D array even if dimensions are 1
        if n_rows == 1: axes = np.expand_dims(axes, axis=0)
        if n_cols == 1: axes = np.expand_dims(axes, axis=1)

        for r_idx, ratio in enumerate(ratios):
            ratio_int = int(ratio * 100)
            
            for c_idx, f_idx in enumerate(features_of_interest):
                ax = axes[r_idx, c_idx]
                
                # Prepare values
                data_to_plot = []
                labels_list = []
                
                for method in all_methods:
                    vals = results[ratio][f_idx][method]
                    data_to_plot.append(vals if vals else [])
                    labels_list.append(method)
                
                # Plot
                bplot = ax.boxplot(data_to_plot, tick_labels=labels_list, patch_artist=True,
                                   medianprops=dict(color='black'))
                
                # Colors
                colors = ['lightblue'] * len(baselines_to_plot) + ['salmon']
                for patch, color in zip(bplot['boxes'], colors):
                    patch.set_facecolor(color)
                
                ax.grid(True, linestyle='--', alpha=0.7)
                ax.tick_params(axis='both', which='major', labelsize=8)
                
                # Titles and Labels
                # Title only on top row
                if r_idx == 0:
                    ax.set_title(f"Feature {f_idx}", fontsize=10, fontweight='bold')
                
                # Y Label only on first column, indicating missing rate
                if c_idx == 0:
                    ax.set_ylabel(f"RMSE (Miss {ratio_int}%)", fontsize=9, fontweight='bold')
                    
                # X Labels only on bottom row
                if r_idx == n_rows - 1:
                    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
                else:
                    # Hide x tick labels for inner rows to reduce clutter
                    ax.set_xticklabels([])

        plt.tight_layout()
        plot_path = plots_dir / f"rmse_boxplots_{target_dataset}_combined_features.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"  Saved plot to {plot_path}")
        plt.close()

    except Exception as e:
        print(f"Error details: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
