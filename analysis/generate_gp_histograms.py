import os
import sys
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from glob import glob
from deap import gp
from copy import deepcopy

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from gp.gp_imputer import GPImputer
from gp.primitives import setup_primitives
from data.missingness import generate_missing_data
from data.dataset_loader import load_and_preprocess_dataset, load_dataset_configs
from imputers.simple import MeanImputer, MedianImputer
from imputers.knn_imputer import KNNImputerWrapper
from imputers.mice_imputer import MICEImputerWrapper
from imputers.svd_imputer import SVDImputerWrapper
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

def load_best_gp_model(yaml_path, X_train_sample):
    """
    Reconstructs a GPImputer model from the saved YAML configuration and best individual string.
    Needs a sample X (X_train_sample) to setup primitives.
    """
    with open(yaml_path, 'r') as f:
        result_data = yaml.safe_load(f)
        
    best_params = result_data['best_params']
    best_program_str = result_data.get('best_program_str')
    if not best_program_str:
        best_program_str = result_data.get('best_individual')
    
    if not best_program_str:
        print(f"No best_program_str found in {yaml_path}")
        return None
    
    # Load base config
    with open("config/gp_config_classifier.yaml", 'r') as f:
        base_config = yaml.safe_load(f)

    # Simplified config update (similar to optimize_gp_params.py)
    # We just need enough config to setup primitives and context
    # Note: We manually insert the params into the config structure
    # This might be tricky if structure is complex. 
    # For now, let's trust that setup_primitives depends mostly on 'functions' which might be in base_config,
    # and enabled/disabled by best_params.
    # We'll just pass the base_config updated with params if possible, 
    # but strictly speaking we only need the PrimitiveSet to match.
    
    # Let's try to update config with best_params for critical sections
    config = deepcopy(base_config)
    
    # Map optuna params back to config (Simplified version of update_config from optimizer)
    # We really only care about primitives here.
    # Assuming the primitives used in the best individual are available in the default setup 
    # if we don't explicitly disable them.
    # A safer bet is to assume the standard primitive set was used.
    
    gp_model = GPImputer(config=config)
    
    # Mock initialization of primitives
    # We need dummy imputer_outputs to setup primitives. 
    # The keys must match what was used during training.
    # We add 'knn' for backward compatibility with older result files
    base_imputer_names = ['mean', 'knn', 'knn_5', 'knn_10', 'median', 'svd', 'mice']
    dummy_outputs = {k: X_train_sample for k in base_imputer_names}
    
    gp_model.imputer_outputs_ = dummy_outputs
    gp_model.n_features_ = X_train_sample.shape[1]
    
    # Setup Primitives
    gp_model.pset = setup_primitives(config, dummy_outputs)
    
    # Initialize toolbox (required for compilation in transform)
    gp_model._create_multitree_toolbox()
    
    # Parse individual
    individual = []
    for tree_str in best_program_str:
        tree = gp.PrimitiveTree.from_string(tree_str, gp_model.pset)
        individual.append(tree)
        
    gp_model.best_individual_ = individual
    
    return gp_model

def get_base_imputers():
    return {
        'mean': MeanImputer(),
        'knn_5': KNNImputerWrapper(n_neighbors=5),
        'knn_10': KNNImputerWrapper(n_neighbors=10),
        'median': MedianImputer(),
        'svd': SVDImputerWrapper(rank=10),
        'mice': MICEImputerWrapper(max_iter=10, random_state=42)
    }

def process_dataset(dataset_name, missing_ratio, results_dir, dataset_config):
    print(f"Processing {dataset_name} run with {int(missing_ratio*100)}% missing...")
    
    # 1. Load Data
    X, y = load_and_preprocess_dataset(dataset_name, dataset_config, verbose=False, normalize=False)
    X = X.astype(float)
    feature_names = [f"Feature {i}" for i in range(X.shape[1])]
    try:
        df_orig = pd.read_csv(f"datasets/{dataset_name}_features.csv")
        if df_orig.shape[1] == X.shape[1]:
            feature_names = df_orig.columns.tolist()
    except:
        pass

    # 2. Generate Missing Data (Fixed Seed 42 matches experiment)
    X_missing_full, _ = generate_missing_data(X.copy(), 'MCAR', missing_ratio, seed=42)
    
    # We will accumulate predictions from all 5 folds for the ENTIRE dataset
    # And then take the average.
    # Shape: (n_folds, n_samples, n_features)
    all_fold_predictions = np.zeros((5, X.shape[0], X.shape[1]))
    
    # We also need to know which fold served as training for the base imputers?
    # Actually, we will replicate the experiment: 
    # For Fold i:
    #   Reconstruct Split -> Train/Test
    #   Fit Base Imputers on Train
    #   Transform Full Dataset using Base Imputers
    #   Apply GP Model i on Full Dataset
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    scaler = StandardScaler()
    
    valid_folds = 0
    
    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X_missing_full, y)):
        # Locate YAML file
        pattern = os.path.join(results_dir, f"best_params_gp_{dataset_name}_miss{int(missing_ratio*100)}_fold{fold_idx}_*.yaml")
        files = glob(pattern)
        if not files:
            print(f"  Warning: No result file found for Fold {fold_idx}")
            continue
            
        # Pick latest if multiple
        files.sort()
        yaml_path = files[-1]
        
        # Prepare Data for this Fold (Normalization setup)
        X_train = X_missing_full[train_idx]
        
        scaler.fit(X_train)
        X_full_norm = scaler.transform(X_missing_full)
        X_train_norm = scaler.transform(X_train)
        
        # Load GP Model
        try:
            gp_model = load_best_gp_model(yaml_path, X_train_norm)
            if gp_model is None: continue
        except Exception as e:
            print(f"  Error loading model for Fold {fold_idx}: {e}")
            continue
            
        # Fit Base Imputers
        base_imputers = get_base_imputers()
        outputs_full = {}
        
        # print(f"  Fold {fold_idx}: Preparing imputers...")
        for name, imp in base_imputers.items():
            if hasattr(imp, 'fit_transform'):
                imp.fit_transform(X_train_norm) # Just fit
                out = imp.transform(X_full_norm)
            else:
                imp.fit(X_train_norm)
                out = imp.transform(X_full_norm)
            outputs_full[name] = out
            if name == 'knn_5':
                outputs_full['knn'] = out # Alias for legacy models
        
        # Predict on Full Dataset
        # Note: GPImputer.transform returns the dataset with missing values filled
        # We pass X_full_norm (which has NaNs)
        X_full_imputed = gp_model.transform(X_full_norm, imputer_outputs=outputs_full)
        
        # Denormalize?
        # The GP predictions are in normalized space.
        # We should store them in normalized space or original?
        # The user wants histograms. Original scale is better.
        X_full_imputed_orig = scaler.inverse_transform(X_full_imputed)
        
        all_fold_predictions[fold_idx] = X_full_imputed_orig
        valid_folds += 1

    if valid_folds == 0:
        print("No valid folds processed.")
        return

    # Average predictions (Ensemble)
    # We take mean across the fold dimension
    final_imputed = np.mean(all_fold_predictions[:valid_folds], axis=0)
    
    # Plotting
    plot_histograms(X, X_missing_full, final_imputed, feature_names, dataset_name, missing_ratio)

def plot_histograms(X_true, X_missing, X_imputed, feature_names, dataset_path, ratio):
    """
    Plots histograms comparing Original vs Imputed values.
    Saves one plot per feature.
    """
    output_dir = Path(f"analysis/plots/gp_histograms/{dataset_path}/{int(ratio*100)}%")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    n_features = X_true.shape[1]
    
    for i in range(n_features):
        feat_name = feature_names[i]
        
        # Identify masks
        mask_missing = np.isnan(X_missing[:, i])
        
        if np.sum(mask_missing) == 0:
            continue # No missing values for this feature
            
        # Values
        true_values = X_true[mask_missing, i] # True values of missing entries
        imputed_values = X_imputed[mask_missing, i] # Imputed values for entries that were missing
        
        # Also full distribution
        full_true = X_true[:, i]
        full_imputed = X_imputed[:, i]
        
        plt.figure(figsize=(12, 6))
        
        # Subplot 1: Full Distribution Overlay
        plt.subplot(1, 2, 1)
        sns.kdeplot(full_true, label='Original Data', fill=True, color='blue', alpha=0.3)
        sns.kdeplot(full_imputed, label='GP Imputed (Full)', fill=True, color='red', alpha=0.3)
        plt.title(f'{feat_name} - Full Distribution')
        plt.legend()
        
        # Subplot 2: Imputed vs True Missing Values Only (Zoom in on accuracy)
        plt.subplot(1, 2, 2)
        plt.hist(true_values, bins=20, alpha=0.5, label='True Values (Hidden)', color='blue', density=True)
        plt.hist(imputed_values, bins=20, alpha=0.5, label='Imputed Values', color='red', density=True)
        sns.kdeplot(true_values, color='blue', linestyle='--')
        sns.kdeplot(imputed_values, color='red', linestyle='--')
        plt.title(f'{feat_name} - Imputed Entries Only')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(output_dir / f"{feat_name.replace(' ','_')}_hist.png")
        plt.close()
        
    print(f"  Plots saved to {output_dir}")

def main():
    results_dir = "results/gp_optimization"
    datasets_config_path = "config/datasets_config.yaml"
    dataset_configs = load_dataset_configs(datasets_config_path)

    # Explicit target list based on `ls` output
    datasets = ['australian_credit', 'default_credit', 'german_credit', 'ionosphere', 'sonar', 'spambase', 'spectf_heart', 'statlog_heart', 'wdbc', 'yeast']
    ratios = [0.1, 0.2, 0.3]
    
    for dataset in datasets:
        if dataset not in dataset_configs:
            print(f"Skipping {dataset} (not in config)")
            continue
            
        for ratio in ratios:
            # Check if we have results
            pattern = os.path.join(results_dir, f"best_params_gp_{dataset}_miss{int(ratio*100)}_fold*.yaml")
            if glob(pattern):
                process_dataset(dataset, ratio, results_dir, dataset_configs[dataset])

if __name__ == "__main__":
    main()
