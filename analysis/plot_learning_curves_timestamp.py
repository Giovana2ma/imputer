import pandas as pd
import matplotlib.pyplot as plt
import argparse
from pathlib import Path
import sys
import numpy as np
import yaml
import glob

import re

def parse_gp_test_scores(log_file):
    """
    Parse GP test scores from the experiment log file.
    Returns a dictionary: {(dataset, ratio): [score1, score2, ...]}
    """
    scores = {}
    current_dataset = None
    current_ratio = None
    
    print(f"Parsing test scores from {log_file}...")
    try:
        with open(log_file, 'r') as f:
            for line in f:
                line = line.strip()
                
                # Match Dataset: "DATASET: spectf_heart"
                # Some logs might have decorative lines, so be strict
                m_dataset = re.search(r"^DATASET:\s+(\w+)", line)
                if m_dataset:
                    current_dataset = m_dataset.group(1)
                    continue
                    
                # Match Ratio: "Missing ratio: 10.0%"
                m_ratio = re.search(r"Missing ratio:\s+([\d.]+)%", line)
                if m_ratio:
                    current_ratio = float(m_ratio.group(1)) / 100.0
                    continue
                
                # Match Score: "Score Final (Teste):        0.634157"
                m_score = re.search(r"Score Final \(Teste\):\s+([\d.]+)", line)
                if m_score and current_dataset is not None and current_ratio is not None:
                    score = float(m_score.group(1))
                    
                    key = (current_dataset, current_ratio)
                    if key not in scores:
                        scores[key] = []
                    scores[key].append(score)
    except FileNotFoundError:
        print(f"Warning: Log file {log_file} not found. GP test scores will not be plotted.")
    
    return scores

def load_baselines(optuna_dir):
    """
    Load baseline results from Optuna best_params YAML files.
    Returns a dictionary structure:
    {
        (dataset_name, missing_ratio): {
            'imputer_name': test_score,
            ...
        }
    }
    """
    baselines = {}
    files = glob.glob(str(Path(optuna_dir) / "best_params_*.yaml"))
    
    print(f"Scanning {len(files)} baseline files in {optuna_dir}...")
    
    # Store all runs first to select best by validation score
    # Structure: {(dataset, ratio, imputer): [(val_score, test_score, filename), ...]}
    runs = {}
    
    for f_path in files:
        try:
            with open(f_path, 'r') as f:
                # Use unsafe_load to handle numpy scalars if present
                data = yaml.unsafe_load(f)
                
            dataset = data.get('dataset')
            # Handle missing_ratio float precision issues if necessary
            ratio = float(data.get('missing_ratio'))
            imputer = data.get('imputer')
            
            # Try to get validation score (best_f1_score or best_fitness)
            val_score = data.get('best_f1_score')
            if val_score is None:
                val_score = data.get('best_fitness')
                
            test_score = data.get('test_score')
            
            if dataset and imputer and val_score is not None and test_score is not None:
                key = (dataset, ratio, imputer)
                if key not in runs:
                    runs[key] = []
                runs[key].append((val_score, test_score, f_path))
                
        except Exception as e:
            print(f"Warning: Failed to load {f_path}: {e}")
            continue

    # Select best run per (dataset, ratio, imputer) based on validation score
    for (dataset, ratio, imputer), run_list in runs.items():
        # Assume maximization of score (F1)
        # Verify if values are clearly errors (very low)? No, trust the values.
        best_run = max(run_list, key=lambda x: x[0])
        best_test_score = float(best_run[1]) # Ensure it's a python float
        
        if (dataset, ratio) not in baselines:
            baselines[(dataset, ratio)] = {}
        
        baselines[(dataset, ratio)][imputer] = best_test_score

    return baselines

def plot_learning_curves(timestamp, results_dir='results/gp_seed_experiment', optuna_dir='results/optuna_optimization', log_file='logs/experimento_rmse.log'):
    results_path = Path(results_dir)
    file_path = results_path / f"learning_curves_{timestamp}.csv"
    
    if not file_path.exists():
        print(f"Error: File {file_path} not found.")
        sys.exit(1)
        
    print(f"Loading data from {file_path}...")
    df = pd.read_csv(file_path)
    
    # Load baselines
    baselines = load_baselines(optuna_dir)
    
    # Load GP Test Scores
    gp_test_scores = parse_gp_test_scores(log_file)
    
    # Create output directory
    output_dir = Path(f"analysis/plots/{timestamp}_aggregated")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Group by dataset and missing ratio (the high level scenarios)
    scenarios = df.groupby(['dataset', 'missing_ratio'])
    
    print(f"Found {len(scenarios)} scenarios to aggregate and plot.")
    
    for (dataset, ratio), group in scenarios:
        # Determine the maximum generation reached by ANY seed in this scenario
        max_gen = group['generation'].max()
        all_generations = np.arange(max_gen + 1)
        
        # We need to normalize/pad each seed's run to the max_gen
        # so we can average them properly (forward fill last known value)
        padded_runs = []
        
        seeds = group.groupby('seed')
        for seed, seed_data in seeds:
            # Set generation as index
            seed_data = seed_data.set_index('generation')
            # Reindex to full range, forward filling values
            # This assumes that if a run stopped early, its fitness remains constant
            seed_data = seed_data.reindex(all_generations).ffill()
            seed_data['generation'] = seed_data.index
            seed_data = seed_data.reset_index(drop=True)
            seed_data['seed'] = seed
            padded_runs.append(seed_data)
            
        # Combine all padded runs
        combined_group = pd.concat(padded_runs)
        
        # Now calculate statistics per generation
        gen_stats = combined_group.groupby('generation')[['train_fitness_best', 'val_fitness_best']].agg(['mean', 'std', 'count', 'min', 'max'])
        
        # Prepare plotting data
        generations = gen_stats.index
        
        train_mean = gen_stats['train_fitness_best']['mean']
        train_std = gen_stats['train_fitness_best']['std'].fillna(0) # handle single seed case
        
        val_mean = gen_stats['val_fitness_best']['mean']
        val_std = gen_stats['val_fitness_best']['std'].fillna(0)
        
        # Plot
        plt.figure(figsize=(12, 7))
        
        # Train
        plt.plot(generations, train_mean, label='GP Train Fitness (Mean)', color='blue')
        plt.fill_between(generations, train_mean - train_std, train_mean + train_std, color='blue', alpha=0.15)
        
        # Val
        plt.plot(generations, val_mean, label='GP Validation Fitness (Mean)', color='orange')
        plt.fill_between(generations, val_mean - val_std, val_mean + val_std, color='orange', alpha=0.15)
        
        # Plot GP Test Score (Best Only)
        if (dataset, ratio) in gp_test_scores:
            scores = gp_test_scores[(dataset, ratio)]
            # Assuming minimization for RMSE/NRMSE
            best_test = np.min(scores)
            
            plt.axhline(y=best_test, color='black', linestyle='-.', label=f'Best GP Test Score ({best_test:.4f})', alpha=0.9, linewidth=2)

        # Plot Baselines
        current_baselines = baselines.get((dataset, ratio), {})
        colors = {'knn': 'green', 'mice': 'red', 'svd': 'purple', 'missforest': 'brown'}
        
        print(f"Baselines for {dataset} {ratio}: {current_baselines}")
        
        for imputer, score in current_baselines.items():
            color = colors.get(imputer.lower(), 'gray')
            plt.axhline(y=score, linestyle='--', color=color, label=f'{imputer.upper()} Baseline ({score:.4f})', alpha=0.8)
        
        plt.title(f"Aggregated Learning Curve vs Baselines (Mean of {len(seeds)} Seeds)\nDataset: {dataset}, Missing: {ratio}")
        plt.xlabel("Generation")
        plt.ylabel("Fitness (F1-Score / NRMSE)")
        plt.legend(loc='best')
        plt.grid(True, linestyle='--', alpha=0.7)
        
        # Save plot
        plot_filename = f"agg_curve_{dataset}_miss{ratio}.png"
        save_path = output_dir / plot_filename
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Saved {save_path} (Max Gen: {max_gen}, Seeds: {len(seeds)})")

    print(f"\nAll aggregated plots saved to {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot aggregated learning curves from GP experiment logs")
    parser.add_argument("timestamp", type=str, help="Timestamp ID of the experiment (e.g., 20260126_043650)")
    parser.add_argument("--dir", type=str, default="results/gp_seed_experiment", help="Results directory")
    parser.add_argument("--optuna_dir", type=str, default="results/optuna_optimization", help="Optuna results directory")
    parser.add_argument("--log_file", type=str, default="logs/experimento_rmse.log", help="Path to experiment log file")
    
    args = parser.parse_args()
    
    plot_learning_curves(args.timestamp, args.dir, args.optuna_dir, args.log_file)
