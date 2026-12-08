"""
Script para analisar o RMSE por variável do melhor indivíduo gerado pelo GP.
Plotar um gráfico de barras comparando o RMSE de cada feature.
"""

import sys
import os
import json
import yaml
import pickle
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from deap import gp, creator, base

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

def load_results(results_file):
    """Carrega o arquivo JSON de resultados."""
    with open(results_file, 'r') as f:
        return json.load(f)

def recreate_environment_and_evaluate(result_entry, config_path, datasets_config_path, data_dir='datasets', default_dataset=None, default_missing=None, default_seed=None):
    """
    Recria o ambiente do experimento e avalia o indivíduo salvo.
    """
    # Tentar extrair do JSON, senão usar defaults
    dataset_name = result_entry.get('dataset', default_dataset)
    
    if 'missing_ratio' in result_entry:
        missing_ratio = float(result_entry['missing_ratio'])
    elif default_missing is not None:
        missing_ratio = float(default_missing)
    else:
        missing_ratio = None
        
    if 'seed' in result_entry:
        seed = int(result_entry['seed'])
    elif default_seed is not None:
        seed = int(default_seed)
    else:
        seed = None # Será extraído da chave se possível, ou erro
        
    if dataset_name is None or missing_ratio is None:
        raise ValueError("Dataset name ou missing ratio não encontrados no JSON e não fornecidos como argumentos.")

    program_strings = result_entry['program']
    
    print(f"Analisando: Dataset={dataset_name}, Missing={missing_ratio}, Seed={seed}")
    
    # 1. Carregar Dataset
    dataset_configs = load_dataset_configs(datasets_config_path)
    if dataset_name not in dataset_configs:
        raise ValueError(f"Dataset {dataset_name} não encontrado.")
    
    dataset_config = dataset_configs[dataset_name]
    X_original, _ = load_and_preprocess_dataset(dataset_name, dataset_config, verbose=False, data_dir=data_dir)
    feature_names = dataset_config.get('feature_names')
    if feature_names is None:
        feature_names = [f"Feat {i}" for i in range(X_original.shape[1])]
    
    # 2. Gerar Missing Data (Mesma seed usada no experimento)
    X_missing, mask = generate_missing_data(
        X_original.copy(),
        mechanism='MCAR', 
        missing_rate=missing_ratio,
        seed=42 # IMPORTANTE: Seed do missingness é fixa no experimento (42), a seed variável é do GP
    )
    
    # 3. Base Imputers
    # Note: Isso deve corresponder exatamente ao que foi usado no experimento
    base_imputers = {
        'mean': MeanImputer(),
        'median': MedianImputer(),
        'knn_5': KNNImputerWrapper(n_neighbors=5),
        'knn_10': KNNImputerWrapper(n_neighbors=10),
        'mice': MICEImputerWrapper(max_iter=10, random_state=42),
        'svd': SVDImputerWrapper(rank=10),
        # 'mode': ModeImputerWrapper(),
    }
    
    # Fit base imputers
    print("Treinando imputadores base...")
    fitted_imputers = {}
    for name, imp in base_imputers.items():
        try:
            imp.fit(X_missing) # Fit on missing data
            fitted_imputers[name] = imp
        except Exception as e:
            print(f"Imputer {name} failed: {e}")
            
    # Generate outputs
    imputer_outputs = generate_imputer_outputs(fitted_imputers, X_missing)
    
    # 4. Setup GP Primitives
    with open(config_path, 'r') as f:
        gp_config = yaml.safe_load(f)
        
    pset = setup_primitives(gp_config, imputer_outputs)
    
    # 5. Compile Individual
    # Precisamos configurar o creator caso não esteja configurado
    if not hasattr(creator, "FitnessMin"):
        creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
    if not hasattr(creator, "MultiTreeIndividual"):
        creator.create("MultiTreeIndividual", list, fitness=creator.FitnessMin)
        
    compiled_trees = []
    for tree_str in program_strings:
        tree = gp.PrimitiveTree.from_string(tree_str, pset)
        func = gp.compile(tree, pset)
        compiled_trees.append((func, tree))
        
    # 6. Evaluate and Calculate RMSE per Variable
    print("Calculando previsões...")
    X_imputed = np.zeros_like(X_missing)
    variable_rmses = []
    
    for i, (func, tree) in enumerate(compiled_trees):
        # Prepare arguments
        args = [imputer_outputs[name][:, i] for name in pset.arguments]
        
        # Predict
        pred = func(*args)
        if not isinstance(pred, np.ndarray):
            pred = np.full(X_missing.shape[0], pred)
            
        # Store prediction
        X_imputed[:, i] = pred
        
        # Calculate RMSE for this variable (only on missing values)
        col_mask = mask[:, i]
        if np.any(col_mask):
            true_vals = X_original[col_mask, i]
            pred_vals = pred[col_mask]
            
            # Undo normalization if data was normalized? 
            # Assuming data loaded is already processed/normalized as in experiment.
            # RMSE is calculated on values as they are given to GP.

            val_rmse = rmse(true_vals, pred_vals)
            variable_rmses.append(val_rmse)
        else:
            variable_rmses.append(0.0) # No missing values in this column
            
    return feature_names, variable_rmses, dataset_name, missing_ratio, seed, X_imputed, mask


def plot_variable_rmse(feature_names, rmses, dataset_name, missing_ratio, seed, output_dir, show=False):
    """Plota o gráfico de barras."""
    plt.figure(figsize=(12, 6))
    
    # Create DataFrame for plotting
    df_plot = pd.DataFrame({
        'Feature': feature_names,
        'RMSE': rmses
    })
    
    # NÃO ORDENAR - MANTER ORDEM NATURAL
    # if len(feature_names) > 30:
    #     print(f"Muitas features ({len(feature_names)}). Mostrando as 30 com maior RMSE.")
    #     df_plot = df_plot.nlargest(30, 'RMSE')
    
    sns.scatterplot(data=df_plot, x='Feature', y='RMSE')
    
    plt.yscale('log')  # Escala logarítmica
    plt.ylabel('RMSE (log scale)')
    
    plt.title(f'RMSE por Variável - {dataset_name} (Missing: {missing_ratio*100}%, Seed: {seed})')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    if show:
        plt.show()
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = Path(output_dir) / f"rmse_per_variable_{dataset_name}_{seed}_{timestamp}.png"
        plt.savefig(filename)
        print(f"Gráfico salvo em: {filename}")
        plt.close()


def plot_dataset_subplots(dataset_name, results_by_missing, output_dir, show=False):
    """
    Plota subplots para cada missing ratio de um dataset.
    results_by_missing: dict {ratio: (feature_names, rmses, seed)}
    """
    ratios = sorted(results_by_missing.keys())
    n_plots = len(ratios)
    
    if n_plots == 0:
        return

    fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 6), sharey=True)
    if n_plots == 1:
        axes = [axes]
        
    for i, ratio in enumerate(ratios):
        ax = axes[i]
        feature_names, rmses, seed = results_by_missing[ratio]
        
        df_plot = pd.DataFrame({
            'Feature': feature_names,
            'RMSE': rmses
        })
        
        # NÃO ORDENAR - MANTER ORDEM NATURAL
        # if len(feature_names) > 30:
        #     df_plot = df_plot.nlargest(30, 'RMSE')
            
        sns.scatterplot(data=df_plot, x='Feature', y='RMSE', ax=ax)
        ax.set_yscale('log')
        ax.set_title(f'Missing: {ratio*100}% (Best Seed: {seed})')
        ax.set_xticklabels(ax.get_xticklabels(), rotation=90)
        ax.set_xlabel('')
        if i == 0:
            ax.set_ylabel('RMSE (log)')
        else:
            ax.set_ylabel('')

    plt.suptitle(f'RMSE por Variável - {dataset_name}', fontsize=16)
    plt.tight_layout()
    
    if show:
        plt.show()
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = output_dir / f"rmse_subplots_{dataset_name}_{timestamp}.png"
        plt.savefig(filename)
        print(f"Gráfico salvo em: {filename}")
        plt.close()


def process_all_results(results_file, config_path, output_dir, show=False):
    results = load_results(results_file)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Processando todos os datasets...")
    
    # Agrupar por dataset e missing ratio
    # Estrutura esperada: datasets[dataset_name][missing_ratio] = list of entries
    datasets_data = {}
    
    for key, entry in results.items():
        d_name = entry.get('dataset')
        m_ratio = entry.get('missing_ratio')
        
        if d_name is None:
            # Tentar extrair da chave se estiver no formato novo
            # Formato: name_miss0.1_seed42
            parts = key.split('_miss')
            if len(parts) == 2:
                d_name = parts[0]
        
        if m_ratio is None:
            parts = key.split('_miss')
            if len(parts) == 2:
                m_ratio_str = parts[1].split('_seed')[0]
                try:
                    m_ratio = float(m_ratio_str)
                except:
                    pass
        
        if d_name and m_ratio is not None:
            if d_name not in datasets_data:
                datasets_data[d_name] = {}
            if m_ratio not in datasets_data[d_name]:
                datasets_data[d_name][m_ratio] = []
            datasets_data[d_name][m_ratio].append(entry)
        else:
            print(f"Ignorando chave {key} - metadados incompletos.")
    
    # Processar cada dataset
    for d_name, ratios_data in datasets_data.items():
        print(f"\nProcessando Dataset: {d_name}")
        results_for_plot = {} # {ratio: (feat_names, rmses, seed)}
        
        for ratio, entries in ratios_data.items():
            # Encontrar a melhor seed (menor fitness)
            best_entry = min(entries, key=lambda x: x.get('fitness', 1e10))
            best_seed = best_entry.get('seed')
            
            print(f"  Missing Ratio: {ratio} (Best Seed: {best_seed}, Fitness: {best_entry.get('fitness')})")
            
            try:
                feat_names, rmses, _, _, _, _, _ = recreate_environment_and_evaluate(
                    best_entry, config_path, "config/datasets_config.yaml",
                    default_dataset=d_name, default_missing=ratio, default_seed=best_seed
                )
                results_for_plot[ratio] = (feat_names, rmses, best_seed)
            except Exception as e:
                print(f"    Erro ao avaliar: {e}")
        
        # Plotar subplots para este dataset
        plot_dataset_subplots(d_name, results_for_plot, output_dir, show=show)

def plot_histograms_with_rmse(results_file, config_path, output_dir, show=False):
    """
    Plota histogramas de cada feature com o RMSE anotado para cada taxa de missing.
    """
    from matplotlib.offsetbox import AnchoredText
    
    results = load_results(results_file)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Agrupar resultados por dataset
    datasets_data = {}
    for key, entry in results.items():
        d_name = entry.get('dataset')
        m_ratio = entry.get('missing_ratio')
        
        # Lógica de fallback para nomes (copiada de process_all_results)
        if d_name is None:
            parts = key.split('_miss')
            if len(parts) == 2:
                d_name = parts[0]
        if m_ratio is None:
            parts = key.split('_miss')
            if len(parts) == 2:
                m_ratio_str = parts[1].split('_seed')[0]
                try: m_ratio = float(m_ratio_str)
                except: pass
                
        if d_name and m_ratio is not None:
            if d_name not in datasets_data:
                datasets_data[d_name] = {}
            if m_ratio not in datasets_data[d_name]:
                datasets_data[d_name][m_ratio] = []
            datasets_data[d_name][m_ratio].append(entry)
            
    # 2. Processar cada dataset
    dataset_configs = load_dataset_configs("config/datasets_config.yaml")

    for d_name, ratios_data in datasets_data.items():
        print(f"\nGerando histogramas para: {d_name}")
        
        # Carregar dados originais
        if d_name not in dataset_configs:
            print(f"Configuração para {d_name} não encontrada.")
            continue
            
        dataset_config = dataset_configs[d_name]
        try:
            X_original, _ = load_and_preprocess_dataset(d_name, dataset_config, verbose=False, data_dir='datasets')
        except Exception as e:
            print(f"Erro ao carregar dataset {d_name}: {e}")
            continue
            
        n_features = X_original.shape[1]
        feature_names = dataset_config.get('feature_names')
        if not feature_names:
            feature_names = [f"Feat {i}" for i in range(n_features)]
            
        # Calcular RMSEs para todas as taxas disponíveis
        # rmse_map: {feature_index: {ratio: rmse_value}}
        rmse_map = {i: {} for i in range(n_features)}
        imputed_vals_map = {i: {} for i in range(n_features)}
        
        for ratio, entries in ratios_data.items():
            best_entry = min(entries, key=lambda x: x.get('fitness', 1e10))
            best_seed = best_entry.get('seed')
            print(f"  Calculando RMSEs para ratio {ratio}...")
            
            try:
                # Avalia para pegar RMSE de cada variável
                _, rmses, _, _, _, X_imp, mask = recreate_environment_and_evaluate(
                    best_entry, config_path, "config/datasets_config.yaml",
                    default_dataset=d_name, default_missing=ratio, default_seed=best_seed
                )
                
                for i, val in enumerate(rmses):
                    if i < n_features:
                        rmse_map[i][ratio] = val
                        # Guardar valores imputados (apenas os que eram missing)
                        col_mask = mask[:, i]
                        if np.any(col_mask):
                             imputed_vals_map[i][ratio] = X_imp[col_mask, i]
            except Exception as e:
                print(f"    Erro ratio {ratio}: {e}")

        # 3. Plotar Grid de Histogramas
        n_cols = 4
        n_rows = int(np.ceil(n_features / n_cols))
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
        axes = axes.flatten()
        
        # Cores para cada ratio
        ratio_colors = {0.1: 'orange', 0.2: 'green', 0.3: 'red'}
        # Fallback colors if ratios are different
        fallback_colors = ['orange', 'green', 'red', 'purple', 'brown']
        sorted_all_ratios = sorted({r for r_map in rmse_map.values() for r in r_map.keys()})
        color_map = {}
        for idx, r in enumerate(sorted_all_ratios):
             color_map[r] = ratio_colors.get(r, fallback_colors[idx % len(fallback_colors)])
        
        for i in range(n_features):
            ax = axes[i]
            
            # Histograma Original
            data_col = X_original[:, i]
            
            # Calcular densidade máxima dos dados originais para fixar limite Y
            # Isso evita que picos de imputação constante "esmaguem" o gráfico original
            hist_counts, _ = np.histogram(data_col[~np.isnan(data_col)], bins='auto', density=True)
            max_density_orig = hist_counts.max() if len(hist_counts) > 0 else 1.0
            
            sns.histplot(data_col, kde=True, ax=ax, color='skyblue', label='Original', stat='density', alpha=0.4)
            ax.set_title(feature_names[i])
            
            # Limitar eixo Y para garantir que o original seja visível
            # Multiplicamos por um fator (ex: 1.5) para dar folga, mas sem deixar escalar infinitamente
            ax.set_ylim(0, max_density_orig * 2.0)
            
            # Plotar Imputed Values
            sorted_ratios = sorted(rmse_map[i].keys())
            for r in sorted_ratios:
                if r in imputed_vals_map[i]:
                    vals = imputed_vals_map[i][r]
                    if len(vals) > 0:
                        sns.kdeplot(vals, ax=ax, color=color_map[r], label=f'Imp {int(r*100)}%', warn_singular=False)

            # Texto com RMSEs
            text_str = "RMSE:\n"
            if not sorted_ratios:
                text_str += "N/A"
            else:
                for r in sorted_ratios:
                    val = rmse_map[i][r]
                    text_str += f"{int(r*100)}%: {val:.4f}\n"
            
            # Adicionar caixa de texto
            at = AnchoredText(text_str, prop=dict(size=9), frameon=True, loc='upper right')
            at.patch.set_boxstyle("round,pad=0.,rounding_size=0.2")
            ax.add_artist(at)
            
            ax.legend(loc='upper left', fontsize='small')
            
        # Remover eixos extras
        for j in range(n_features, len(axes)):
            fig.delaxes(axes[j])
            
        plt.suptitle(f'Distribuição de Valores e RMSE por Variável - {d_name}', fontsize=16)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        
        if show:
            plt.show()
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = output_dir / f"histograms_rmse_{d_name}_{timestamp}.png"
            plt.savefig(filename)
            print(f"Salvo: {filename}")
            plt.close()

if __name__ == "__main__":
    from datetime import datetime
    
    parser = argparse.ArgumentParser(description="Analisa RMSE por variável de resultados GP")
    parser.add_argument("results_file", type=str, help="Caminho para arquivo .json com programas (gp_programs_*.json)")
    parser.add_argument("--config", type=str, default="config/gp_config_classifier.yaml", help="Path to GP config")
    parser.add_argument("--key", type=str, default=None, help="Chave específica do resultado para analisar (ex: spectf_heart_miss0.1_seed48).")
    parser.add_argument("--all", action="store_true", help="Processar TODOS os datasets encontrados no arquivo.")
    
    # Argumentos opcionais para sobrescrever/preencher metadados faltantes
    parser.add_argument("--dataset", type=str, default=None, help="Nome do dataset (manual override)")
    parser.add_argument("--missing", type=float, default=None, help="Missing ratio (manual override)")
    parser.add_argument("--seed", type=int, default=None, help="Seed (manual override)")
    
    args = parser.parse_args()
    
    results = load_results(args.results_file)
    
    output_dir = Path("results/gp_seed_experiment/rmse")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if args.all:
        process_all_results(args.results_file, args.config, output_dir)
            
    elif args.key:
        if args.key not in results:
             print(f"Chave {args.key} não encontrada.")
             print(f"Chaves disponíveis: {list(results.keys())[:5]}...")
             sys.exit(1)
        else:
            entry = results[args.key]
            
        feat_names, rmses, d_name, m_ratio, seed, _, _ = recreate_environment_and_evaluate(
            entry, args.config, "config/datasets_config.yaml",
            default_dataset=args.dataset, default_missing=args.missing, default_seed=args.seed
        )
        plot_variable_rmse(feat_names, rmses, d_name, m_ratio, seed, output_dir)
        
    else:
        # Analisar TODOS ou o PRIMEIRO? Vamos analisar o primeiro para exemplo
        print("Nenhuma chave especificada. Analisando a primeira entrada encontrada.")
        first_key = list(results.keys())[0]
        entry = results[first_key]
        
        # Tentar inferir seed da chave se for numérico (formato antigo)
        seed_arg = args.seed
        if seed_arg is None and first_key.isdigit():
            seed_arg = int(first_key)
            
        feat_names, rmses, d_name, m_ratio, seed, _, _ = recreate_environment_and_evaluate(
            entry, args.config, "config/datasets_config.yaml",
            default_dataset=args.dataset, default_missing=args.missing, default_seed=seed_arg
        )
        plot_variable_rmse(feat_names, rmses, d_name, m_ratio, seed, output_dir)

