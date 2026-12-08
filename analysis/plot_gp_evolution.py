"""
Script para plotar a evolução do RMSE médio das seeds ao longo das gerações.
Lê o arquivo fitness_per_generation_*.csv gerado pelo gp_seed_experiment.py.

Gera um gráfico por dataset, contendo curvas para cada taxa de missing (10%, 20%, 30%).
"""

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import argparse
from pathlib import Path
import numpy as np

def plot_evolution(csv_path, output_dir, baseline_csv=None, show=False):
    print(f"Lendo arquivo: {csv_path}")
    # Ler CSV
    df = pd.read_csv(csv_path)

    # Carregar baselines se fornecido
    df_baselines = None
    if baseline_csv:
        print(f"Lendo baselines: {baseline_csv}")
        df_baselines = pd.read_csv(baseline_csv)
        # Garantir que temos as colunas necessárias
        required_cols = {'dataset', 'missing_ratio', 'imputer', 'rmse'}
        if not required_cols.issubset(df_baselines.columns):
             print(f"Aviso: CSV de baselines não contém colunas necessárias: {required_cols}")
             df_baselines = None
        else:
             # Selecionar o melhor RMSE para cada configuração
             df_baselines = df_baselines.groupby(['dataset', 'missing_ratio', 'imputer'])['rmse'].min().reset_index()

    
    # Calcular o MELHOR fitness (mínimo) por geração para cada execução

    # Agrupar por: metadados + generation
    # Queremos o min(fitness) de todos os indíviduos naquela geração/seed/dataset/missing
    print("Calculando melhor fitness por geração...")
    df_best = df.groupby(['dataset', 'missing_ratio', 'seed', 'generation'])['fitness'].min().reset_index()
    
    # Agora temos uma curva por seed.
    # Queremos agrupar por dataset e missing_ratio para calcular média e std das seeds
    
    unique_datasets = df_best['dataset'].unique()
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Configurar estilo
    sns.set_style("whitegrid")
    
    for dataset in unique_datasets:
        print(f"Gerando gráfico para: {dataset}")
        
        df_dataset = df_best[df_best['dataset'] == dataset]
        unique_ratios = sorted(df_dataset['missing_ratio'].unique())
        n_ratios = len(unique_ratios)

        # Criar subplots por missing ratio
        fig, axes = plt.subplots(1, n_ratios, figsize=(6 * n_ratios, 6), sharey=False)
        if n_ratios == 1:
            axes = [axes]
        
        # Obter cores para consistência
        palette = sns.color_palette("viridis", n_ratios)

        # Preparar estilos de baseline (comuns a todos os subplots deste dataset)
        imputer_style_map = {}
        dataset_baselines = pd.DataFrame()
        if df_baselines is not None:
             dataset_baselines = df_baselines[df_baselines['dataset'] == dataset]
             unique_imputers = sorted(dataset_baselines['imputer'].unique()) if not dataset_baselines.empty else []
             linestyles = ['--', '-.', ':', (0, (3, 1, 1, 1)), (0, (5, 1))]
             imputer_style_map = {imp: linestyles[i % len(linestyles)] for i, imp in enumerate(unique_imputers)}

        for i, ratio in enumerate(unique_ratios):
            ax = axes[i]
            color = palette[i]
            
            # Filtra dados apenas para esse subplot
            df_subset = df_dataset[df_dataset['missing_ratio'] == ratio]
            
            # Plot GP
            sns.lineplot(
                data=df_subset,
                x='generation',
                y='fitness',
                color=color,
                errorbar='sd', # Desvio padrão
                ax=ax,
                label='GP Evolution'
            )
            
            # Plot Baselines
            if not dataset_baselines.empty:
                ratio_baselines = dataset_baselines[dataset_baselines['missing_ratio'] == ratio]
                for _, row in ratio_baselines.iterrows():
                    imp = row['imputer']
                    val = row['rmse']
                    style = imputer_style_map.get(imp, '--')
                    ax.axhline(y=val, color='gray', linestyle=style, alpha=0.7, label=imp)

            ax.set_title(f'Missing Ratio: {ratio}')
            ax.set_xlabel('Geração')
            if i == 0:
                ax.set_ylabel('RMSE (Melhor Indivíduo) - Log Scale')
            else:
                 ax.set_ylabel('')

            ax.set_yscale('log')
            ax.legend()

        plt.suptitle(f'Evolução do RMSE Médio - {dataset}')
        
        if show:
            plt.show()
        else:
            filename = output_dir / f"evolution_rmse_{dataset}.png"
            plt.tight_layout()
            plt.savefig(filename)
            print(f"Salvo: {filename}")
            plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plota evolução do GP a partir do CSV de fitness.")
    parser.add_argument("csv_file", type=str, help="Caminho para o arquivo fitness_per_generation_*.csv")
    parser.add_argument("--output", type=str, default="results/gp_seed_experiment/plots", help="Diretório de saída")
    parser.add_argument("--baseline", type=str, default="results/optuna_optimization/all.csv", help="Caminho para o CSV de baselines (optuna results)")
    
    args = parser.parse_args()
    
    plot_evolution(args.csv_file, args.output, args.baseline)
