
import re
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import pickle
from pathlib import Path
import sys

# Add deap to path if needed or just use current env
try:
    import deap
except ImportError:
    print("DEAP not found. Please install it.")
    sys.exit(1)

def load_logbooks(filepath):
    with open(filepath, 'rb') as f:
        return pickle.load(f)

def parse_key(key):
    # key format: "{dataset}_miss{missing_ratio}_seed{seed}"
    parts = key.split('_miss')
    if len(parts) != 2:
        return None
    dataset = parts[0]
    rest = parts[1]
    
    parts2 = rest.split('_seed')
    if len(parts2) != 2:
        return None
        
    try:
        missing_ratio = float(parts2[0])
        # Normalize missing ratio key to match log parsing
        missing_ratio = round(missing_ratio, 1)
        seed = int(parts2[1])
    except ValueError:
        return None
    
    return dataset, missing_ratio, seed

def parse_experiment_log(log_path):
    """
    Parses the full experiment log to extract:
    - Train curve (Raw Metric w/o Parsimony)
    - Val curve (Val Score)
    - Final Test RMSE
    
    Returns:
        nested dict: results[dataset][missing_ratio] = list of run_data
        where run_data is {'seed': int, 'train': [], 'val': [], 'test': float}
    """
    results = {}
    
    current_dataset = None
    current_missing = None
    current_seed = None
    current_run_data = None
    
    rgx_dataset = re.compile(r"DATASET: (\w+)")
    rgx_missing = re.compile(r"Missing ratio: ([\d\.]+)%")
    rgx_seed = re.compile(r"Executando GP com SEED=(\d+)")
    
    # Gen 0: Best Fitness = 0.789706 | Val Score = 0.625155 | Raw Metric (w/o Parsimony) = 0.745706
    rgx_gen = re.compile(r"Gen \d+:.*Val Score = ([\d\.]+).*Raw Metric \(w/o Parsimony\) = ([\d\.]+)")
    # Pattern for results at end of seed
    rgx_result = re.compile(r"RMSE Final \(Teste\): ([\d\.]+)")

    with open(log_path, 'r') as f:
        for line in f:
            # Check dataset
            m_dataset = rgx_dataset.search(line)
            if m_dataset:
                current_dataset = m_dataset.group(1).strip()
                if current_dataset not in results:
                    results[current_dataset] = {}
                continue
                
            # Check missing
            m_missing = rgx_missing.search(line)
            if m_missing:
                val_str = m_missing.group(1).strip()
                current_missing = round(float(val_str) / 100.0, 1)
                if current_dataset and current_missing not in results[current_dataset]:
                    results[current_dataset][current_missing] = []
                continue
                
            # Check seed - starts a new run
            m_seed = rgx_seed.search(line)
            if m_seed:
                current_seed = int(m_seed.group(1).strip())
                current_run_data = {
                    'seed': current_seed,
                    'train': [],
                    'val': [],
                    'test': None
                }
                if current_dataset and current_missing is not None:
                    results[current_dataset][current_missing].append(current_run_data)
                continue
            
            # Check Gen stats
            m_gen = rgx_gen.search(line)
            if m_gen and current_run_data is not None:
                val_score = float(m_gen.group(1))
                raw_train = float(m_gen.group(2))
                current_run_data['val'].append(val_score)
                current_run_data['train'].append(raw_train)
                continue
                
            # Check Final Result
            m_result = rgx_result.search(line)
            if m_result and current_run_data is not None:
                current_run_data['test'] = float(m_result.group(1))
                continue
                
    return results

def load_baseline_results(csv_path):
    """
    Loads baseline optimization results and finds the best fitness (RMSE)
    for each dataset, missing ratio AND imputer.
    """
    baselines = {}
    try:
        df = pd.read_csv(csv_path)
        
        # Normalize column names if necessary (e.g. trim whitespace)
        df.columns = df.columns.str.strip()
        
        # Group by dataset, missing_ratio, imputer
        # Assuming 'imputer' column exists based on header inspection
        if 'imputer' not in df.columns:
            print("Error: 'imputer' column not found in baseline CSV.")
            return {}

        grouped = df.groupby(['dataset', 'missing_ratio', 'imputer'])
        
        for (dataset, ratio, imputer), group in grouped:
            best_fitness = group['fitness'].min()
            
            if dataset not in baselines:
                baselines[dataset] = {}
            if ratio not in baselines[dataset]:
                baselines[dataset][ratio] = {}
            
            # Store best fitness per imputer
            # Helper to normalize imputer name if needed
            baselines[dataset][ratio][imputer] = best_fitness
            
    except Exception as e:
        print(f"Error loading baselines: {e}")
        
    return baselines

def plot_curves(results, baselines=None, output_file='gp_experiment_curves.png'):
    # Datasets and ratios
    datasets = sorted(results.keys())
    missing_ratios = [0.1, 0.2, 0.3]
    
    n_datasets = len(datasets)
    
    if n_datasets == 0:
        print("No data found.")
        return

    if n_datasets > 10:
        print(f"Warning: {n_datasets} datasets found, showing first 10.")
        datasets = datasets[:10]
        n_datasets = 10
        
    fig, axes = plt.subplots(n_datasets, 3, figsize=(15, 3*n_datasets), squeeze=False)
    
    for i, dataset in enumerate(datasets):
        for j, ratio in enumerate(missing_ratios):
            ax = axes[i, j]
            
            runs = results.get(dataset, {}).get(ratio, [])
            baseline_vals = baselines.get(dataset, {}).get(ratio, {}) if baselines else {}
            
            if not runs and not baseline_vals:
                ax.text(0.5, 0.5, 'No Data', ha='center', va='center')
                ax.set_title(f"{dataset} {ratio}", fontsize='small')
                continue
            
            # Aggregate curves
            if runs:
                all_train = []
                all_val = []
                test_values = []
                
                # Find min length of generations to align average
                lens = [len(r['train']) for r in runs if len(r['train']) > 0]
                if lens:
                    min_len = min(lens)
                    for r in runs:
                        if len(r['train']) >= min_len:
                            all_train.append(r['train'][:min_len])
                            all_val.append(r['val'][:min_len])
                        if r['test'] is not None:
                            test_values.append(r['test'])
                    
                    all_train = np.array(all_train)
                    all_val = np.array(all_val)
                    
                    mean_train = np.mean(all_train, axis=0)
                    mean_val = np.mean(all_val, axis=0)
                    
                    gens = range(min_len)
                    
                    # Plot on Same Axis
                    ax.plot(gens, mean_train, label='Train (Raw)', color='blue', alpha=0.9, linewidth=1.5)
                    ax.plot(gens, mean_val, label='Val Score', color='green', alpha=0.9, linewidth=1.5)
                    
                    if test_values:
                        mean_test = np.mean(test_values)
                        ax.axhline(y=mean_test, color='red', linestyle='--', alpha=0.9, label='GP Test')

            # Plot Baselines
            imputer_styles = {
                'knn': {'color': 'orange', 'linestyle': '-.'},
                'mice': {'color': 'purple', 'linestyle': '-.'},
                'svd': {'color': 'brown', 'linestyle': '-.'},
                'simple': {'color': 'gray', 'linestyle': ':'}
            }

            for imp_name, val in baseline_vals.items():
                key_norm = imp_name.lower()
                style = {'color': 'black', 'linestyle': ':'}
                
                for k, s in imputer_styles.items():
                    if k in key_norm:
                        style = s
                        break
                        
                label = f'{imp_name}'
                # Make labels shorter for legend
                label = label.replace('Imputer', '').strip()
                
                ax.axhline(y=val, color=style['color'], linestyle=style['linestyle'], linewidth=1.5, alpha=0.7, label=label)

            # Labels
            if i == n_datasets - 1:
                ax.set_xlabel('Gen')
            if j == 0:
                ax.set_ylabel('RMSE')
            
            # Legend
            if i==0 and j==0:
                 lines, labels = ax.get_legend_handles_labels()
                 # Deduplicate legend
                 by_label = dict(zip(labels, lines))
                 ax.legend(by_label.values(), by_label.keys(), loc='best', fontsize='x-small')

            ax.set_title(f"{dataset} {ratio}", fontsize='small')
            ax.tick_params(axis='both', which='major', labelsize=8)
            ax.grid(True, linestyle=':', alpha=0.6)
            
    plt.tight_layout()
    plt.savefig(output_file, dpi=150)
    print(f"Plot saved to {output_file}")

if __name__ == "__main__":
    logs_file_path = 'logs/experimento_rmse.log'
    baselines_csv_path = 'results/optuna_optimization/all_optimization_results_20260124_214034.csv'
    
    if not Path(logs_file_path).exists():
        print(f"Log file not found: {logs_file_path}")
        sys.exit(1)
    
    print("Parsing full experiment log...")
    results = parse_experiment_log(logs_file_path)
    
    baselines = {}
    if Path(baselines_csv_path).exists():
        print("Loading baseline results...")
        baselines = load_baseline_results(baselines_csv_path)
    else:
        print("Baseline CSV not found.")
        
    print(f"Extracted results for {len(results)} datasets.")
    
    plot_curves(results, baselines)
