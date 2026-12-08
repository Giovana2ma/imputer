
import matplotlib.pyplot as plt
import seaborn as sns
import json
import numpy as np
import pandas as pd
from pathlib import Path

def plot_curves():
    # Load data
    with open('evolution_curves.json', 'r') as f:
        data = json.load(f)
        
    datasets = [
        "australian_credit", "ionosphere", "sonar", "spectf_heart", 
        "statlog_heart", "wdbc", "german_credit", "default_credit",
        "spambase", "yeast"
    ]
    ratios = ["0.1", "0.2", "0.3"] # JSON keys are strings
    
    # Setup plot
    fig, axes = plt.subplots(10, 3, figsize=(15, 30), sharex=False, sharey=False)
    plt.subplots_adjust(hspace=0.4, wspace=0.3)
    
    # Colors
    colors = {
        'GP Train': 'blue',
        'GP Test': 'red',
        'mean': 'green',
        'median': 'orange',
        'knn_5': 'purple',
        'mice': 'brown',
        'svd': 'gray'
    }
    
    for i, dataset in enumerate(datasets):
        for j, ratio_float in enumerate([0.1, 0.2, 0.3]):
            ratio = str(ratio_float)
            ax = axes[i, j]
            
            if dataset not in data or ratio not in data[dataset]:
                ax.text(0.5, 0.5, 'No Data', ha='center')
                continue
                
            dataset_data = data[dataset][ratio]
            curves = dataset_data['curves']
            baselines = dataset_data['baselines'] 
            # baselines in json is just one dict? 
            # Wait, in generate_evolution_data.py, baselines_rmse is one dict per seed?
            # No, look at generate_evolution_data.py:
            # "baselines_rmse[name] = val" inside process_dataset_config?
            # Wait, process_dataset_config logic:
            # It loads ONE split? No, it takes `seeds`.
            # But wait. In `generate_evolution_data.py`:
            # `for seed in seeds:` loop iterates.
            # BUT `baselines_rmse` is calculated OUTSIDE the seed loop?
            # checking generate_evolution_data.py again...
            # The split (train/test) logic uses `random_state=42`.
            # And `generate_missing_data` uses `random_state=seed`? 
            # In generate_evolution_data.py:
            #   X_missing, mask = generate_missing_data(X_original, ratio, random_state=42)  <-- FIXED SEED 42
            #   train_test_split(..., random_state=42)
            # So the missing mask is always the same? And split always the same?
            #
            # The script iterates `for seed in seeds:` to find `evolution_...seed{seed}...pkl`.
            # This implies the experiments had different seeds for GP initialization but presumably SAME data split?
            # If `gp_seed_experiment` used the same data split for all GP seeds, then baselines are constant (only depend on data split).
            # Checking `generate_evolution_data.py`:
            # Lines 95-108: Split is done with fixed random_state=42.
            # Line 101: `generate_imputer_outputs` call is before split? No, after `generate_missing_data`.
            # So yes, baselines are constant for this visualization setup.
            
            # 1. Plot GP Curves (Avg +/- Std)
            train_curves = []
            test_curves = []
            min_len = 1000
            
            for seed_val, res in curves.items():
                tr = res['train']
                te = res['test']
                # Handle nans
                tr = [x if not np.isnan(x) else np.nan for x in tr]
                te = [x if not np.isnan(x) else np.nan for x in te]
                
                if len(tr) < min_len: min_len = len(tr)
                train_curves.append(tr)
                test_curves.append(te)
            
            # Trim to min len
            train_curves = [c[:min_len] for c in train_curves]
            test_curves = [c[:min_len] for c in test_curves]
            
            train_arr = np.array(train_curves)
            test_arr = np.array(test_curves)
            
            generations = np.arange(min_len)
            
            # Plot Mean + Shade
            train_mean = np.nanmean(train_arr, axis=0)
            train_std = np.nanstd(train_arr, axis=0)
            test_mean = np.nanmean(test_arr, axis=0)
            test_std = np.nanstd(test_arr, axis=0)
            
            ax.plot(generations, train_mean, label='GP Train', color=colors['GP Train'])
            # ax.fill_between(generations, train_mean-train_std, train_mean+train_std, alpha=0.2, color=colors['GP Train'])
            
            ax.plot(generations, test_mean, label='GP Test', color=colors['GP Test'])
            # ax.fill_between(generations, test_mean-test_std, test_mean+test_std, alpha=0.2, color=colors['GP Test'])

            # Log scale
            ax.set_yscale('log')
            
            # 2. Plot Baselines
            # baselines is a dict {method: rmse}
            for name, val in baselines.items():
                color = colors.get(name, 'black')
                ax.axhline(y=val, linestyle='--', color=color, label=name if name not in ['mean', 'median', 'knn_5', 'mice', 'svd'] else name) 
                # Simplify legend?
            
            ax.set_title(f"{dataset} (Miss: {ratio})")
            if i == 9: ax.set_xlabel("Generation")
            if j == 0: ax.set_ylabel("RMSE")
            
            # Scale Y axis to focus on data (ignore large outliers if any)
            # ax.set_ylim(0, max(np.nanmax(test_mean)*1.5, np.nanmax(train_mean)*1.5))
            
    # Single legend for the whole figure? Or per plot?
    # Per plot is too much.
    # Create a custom legend at the top or bottom
    handles, labels = axes[0,0].get_legend_handles_labels()
    # Filter unique
    by_label = dict(zip(labels, handles))
    fig.legend(by_label.values(), by_label.keys(), loc='upper center', ncol=5, bbox_to_anchor=(0.5, 0.92))
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.88)
    plt.savefig('gp_evolution_curves_matrix.png', dpi=300)
    print("Saved gp_evolution_curves_matrix.png")

if __name__ == "__main__":
    plot_curves()
