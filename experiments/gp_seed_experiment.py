"""
Script para executar GP com múltiplas seeds.

Executa o GP múltiplas vezes variando as seeds e salva os resultados
para análise posterior.
"""

import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import pickle
import json
from datetime import datetime
from typing import Dict, List
import yaml
from joblib import Parallel, delayed

from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler

# Suppress ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from gp.gp_imputer import GPImputer
from imputers.simple import MeanImputer, MedianImputer
from imputers.knn_imputer import KNNImputerWrapper
from imputers.mice_imputer import MICEImputerWrapper
from imputers.svd_imputer import  SVDImputerWrapper
from imputers.categorical_imputers import ModeImputerWrapper
from imputers.missforest_imputer import MissForestImputerWrapper
from data.missingness import generate_missing_data
from data.dataset_loader import load_dataset_configs, load_and_preprocess_dataset
from evaluation.metrics import rmse


class GPSeedExperiment:
    """Classe para experimentos de GP com diferentes seeds."""
    
    def __init__(
        self,
        config_path: str = "config/gp_config.yaml",
        datasets_config_path: str = "config/datasets_config.yaml",
        results_dir: str = "results/gp_seed_experiment",
        data_dir: str = "datasets"
    ):
        """
        Inicializa o experimento.
        
        Args:
            config_path: Caminho para configuração do GP
            datasets_config_path: Caminho para configuração dos datasets
            results_dir: Diretório para salvar resultados
            data_dir: Diretório para carregar datasets locais
        """
        self.config_path = config_path
        self.datasets_config_path = datasets_config_path
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir = data_dir
        
        # Carregar configurações de datasets
        self.dataset_configs = load_dataset_configs(datasets_config_path)
        
        self.all_runs = []
        
        # Timestamp fixo para a execução (para não criar múltiplos arquivos se salvar incrementalmente)
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    def _extract_all_fitnesses(self, evolution_history) -> Dict:
        """
        Extrai todas as fitness de todos os indivíduos em cada geração.
        
        Args:
            evolution_history: Histórico de evolução do GP (lista de gerações)
            
        Returns:
            Dict com fitness por geração: {gen: [fitness1, fitness2, ...]}
        """
        all_fitnesses = {}
        
        # evolution_history é uma lista onde cada elemento é uma geração
        if isinstance(evolution_history, list):
            for gen_idx, gen_data in enumerate(evolution_history):
                if isinstance(gen_data, dict) and 'individuals' in gen_data:
                    # Extrair fitness de cada indivíduo (já está no formato dict)
                    fitnesses = [ind['fitness'] for ind in gen_data['individuals'] 
                               if ind['fitness'] is not None]
                    all_fitnesses[gen_idx] = fitnesses
        
        return all_fitnesses
        
    def run_gp_on_fold(
        self,
        fold_idx: int,
        X_train: np.ndarray,
        X_test: np.ndarray,
        base_imputers: Dict,
        imputer_outputs: Dict,
        config: Dict,
        y_train_true: np.ndarray = None,
        y_test_true: np.ndarray = None,
        y_train_target: np.ndarray = None,
        y_test_target: np.ndarray = None
    ) -> Dict:
        """
        Executa GP em um Fold específico.
        
        Args:
            fold_idx: Índice do fold
            X_train: Dados de treino (já com missing/imputed/norm conforme necessário)
            X_test: Dados de teste
            base_imputers: Imputadores base (não usado diretamente aqui, mas preservado na assinatura se necessário)
            imputer_outputs: Saídas pré-calculadas dos imputadores base (Train+Test recombinadas ou separadas)
            config: Configuração do GP
            y_train_true: Valores verdadeiros treino (para fitness de imputação)
            y_test_true: Valores verdadeiros teste
            y_train_target: Labels treino classif
            y_test_target: Labels teste classif
            
        Returns:
            Dicionário com resultados
        """
        print(f"\n{'='*70}")
        print(f"Executando GP - FOLD {fold_idx}")
        print(f"{'='*70}")

        # Preparar outputs para este fold
        # imputer_outputs deve conter as chaves para 'train' e 'test' ou ser recortado aqui?
        # Vamos assumir que imputer_outputs veio completo (Train+Test alinhado com os indices originais)
        # OU vamos mudar a assinatura para receber imputer_outputs_train e imputer_outputs_test
        
        # Para simplificar e manter compatibilidade com o loop de CV que vou criar:
        # A função chamadora já deve passar os slices corretos
        
        # Mas espere, na assinatura anterior eu passava X (full) e outputs (full) e fazia split dentro.
        # Agora vou passar X_train, X_test.
        # Preciso que imputer_outputs também venha dividido.
        
        # Ajuste na assinatura: imputer_outputs_train e imputer_outputs_test
        pass 
    
    def run_gp_on_data(
        self,
        seed: int, # Mantido apenas para compatibilidade de log/config, mas fixo no CV
        X_train: np.ndarray, 
        X_test: np.ndarray,
        imputer_outputs_train: Dict,
        imputer_outputs_test: Dict,
        config: Dict,
        y_train_true: np.ndarray = None,
        y_test_true: np.ndarray = None,
        y_train_target: np.ndarray = None,
        y_test_target: np.ndarray = None
    ) -> Dict:
        
        # Atualizar seed na config
        config_copy = config.copy()
        config_copy['seed'] = seed
        
        # Criar e executar GP (usando TREINO como referência)
        gp = GPImputer(config=config_copy, original_dataset=y_train_true)
        
        import time
        start_time = time.time()
        # Fit no TREINO
        gp.fit(X_train, None, imputer_outputs=imputer_outputs_train, y_true=y_train_true, y_target=y_train_target)
        execution_time = time.time() - start_time
        
        # Calcular RMSE final no TESTE
        test_rmse = None
        if y_test_true is not None:
            try:
                # Gerar imputação final no TESTE
                X_test_imputed = gp.transform(X_test, imputer_outputs=imputer_outputs_test)
                # Calcular apenas nas posições que eram missing no teste
                # Assumindo que X_test tem NaNs onde é missing. Se já foi normalizado, certifique-se que NaNs foram preservados.
                mask_test = np.isnan(X_test)
                if np.any(mask_test):
                    test_rmse = rmse(y_test_true[mask_test], X_test_imputed[mask_test])
            except Exception as e:
                print(f"Erro ao calcular RMSE final (Teste): {e}")

        # Coletar resultados
        
        # Extract history curves
        train_fitness_history = gp.logbook_.select("min")
        val_fitness_history = gp.logbook_.select("val_fitness")
        
        result = {
            'seed': seed,
            'test_score': float(test_rmse) if test_rmse is not None else None,
            'metric_score': float(test_rmse) if test_rmse is not None else None, # General name
            'train_fitness': float(gp.best_fitness_),
            'val_fitness': float(gp.best_val_fitness_),
            'history_train_fitness': train_fitness_history,
            'history_val_fitness': val_fitness_history,
            'best_program': [str(tree) for tree in gp.best_individual_],
            'best_fitness': float(gp.best_fitness_),
            'execution_time': execution_time,
            'n_generations': len(gp.logbook_),
            'evolution_history': gp.evolution_history_,
            'logbook': gp.logbook_,
            'all_fitnesses': self._extract_all_fitnesses(gp.evolution_history_)
        }
        
        print(f"\nResultados:")
        print(f"  Melhor Fitness (Validação): {result['val_fitness']:.6f}")
        print(f"  Melhor Fitness (Treino):    {result['train_fitness']:.6f}")
        if result['test_score'] is not None:
            print(f"  Score Final (Teste):        {result['test_score']:.6f}")
        
        return result
    
    def _run_imputers_split(self, base_imputers, X_missing, train_idx, test_idx):
        # Deprecated: Logic moved to inside cross-validation loop
        pass


    def run_multiple_datasets_and_ratios(
        self,
        seeds: List[int],
        missing_ratios: List[float] = [0.1, 0.2, 0.3]
    ):
        """
        Executa GP para todos os datasets e múltiplas taxas de missing com 5-Fold CV.
        
        Args:
            seeds: Lista de seeds do GP (para inicialização aleatória dos indivíduos)
            missing_ratios: Lista de percentuais de missing values
        """
        print("="*70)
        print(f"EXPERIMENTO GP COMPLETO - 5-FOLD CROSS VALIDATION")
        print("="*70)
        print(f"\nDatasets: {list(self.dataset_configs.keys())}")
        print(f"Missing ratios: {[f'{r*100}%' for r in missing_ratios]}")
        print(f"Seeds do GP: {seeds}")
        total_executions = len(self.dataset_configs) * len(missing_ratios) * len(seeds) * 5 # 5 folds
        print(f"Total de execuções de GP previstas: {total_executions}")
        
        total_runs = 0
        
        # Configuração do GP
        with open(self.config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        # Iterar sobre todos os datasets
        for dataset_name in self.dataset_configs.keys():
            print(f"\n{'='*70}")
            print(f"DATASET: {dataset_name}")
            print(f"{'='*70}")
            
            try:
                # Carregar dataset Raw
                dataset_config = self.dataset_configs[dataset_name]
                X, y = load_and_preprocess_dataset(dataset_name, dataset_config, verbose=True, data_dir=self.data_dir, normalize=False)
                # Ensure X is float
                X = X.astype(float)
                print(f"Dataset carregado (Raw): X={X.shape}, y={y.shape}")
                
                # Iterar sobre taxas de missing
                for missing_ratio in missing_ratios:
                    print(f"\n  Missing ratio: {missing_ratio*100}%")
                    
                    # Introduzir missing values GLOBALMENTE (Seed 42)
                    X_missing_full, _ = generate_missing_data(
                        X.copy(),
                        mechanism='MCAR',
                        missing_rate=missing_ratio,
                        seed=42
                    )
                    
                    # --- 5-FOLD CV ---
                    # Usamos StratifiedKFold se for classificação (tem y targets discretos)
                    # Caso contrário poderíamos usar KFold
                    # O script original usava Stratified, vamos manter
                    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
                    
                    fold_results_summary = []

                    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X_missing_full, y)):
                        print(f"\n  --- FOLD {fold_idx + 1}/5 ---")
                        
                        # Split Dados
                        X_train_miss = X_missing_full[train_idx]
                        X_test_miss = X_missing_full[test_idx]
                        
                        X_train_true = X[train_idx]
                        X_test_true = X[test_idx]
                        
                        y_train = y[train_idx]
                        y_test = y[test_idx]
                        
                        # --- NORMALIZAÇÃO (Train-Only Fit) ---
                        scaler = StandardScaler()
                        scaler.fit(X_train_miss)
                        
                        X_train_miss_norm = scaler.transform(X_train_miss)
                        X_test_miss_norm = scaler.transform(X_test_miss)
                        X_train_true_norm = scaler.transform(X_train_true)
                        X_test_true_norm = scaler.transform(X_test_true)
                        
                        # Criar imputadores base
                        base_imputers = {
                            'mean': MeanImputer(),
                            'median': MedianImputer(),
                            'knn_5': KNNImputerWrapper(n_neighbors=5),
                            'knn_10': KNNImputerWrapper(n_neighbors=10),
                            'mice': MICEImputerWrapper(max_iter=10, random_state=42),
                            'svd': SVDImputerWrapper(rank=10),
                        }
                        
                        # Treinar imputadores base (Usando APENAS Treino deste fold)
                        # Gerar outputs para Treino e para Teste
                        print("    Treinando imputadores base...")
                        imputer_outputs_train = {}
                        imputer_outputs_test = {}
                        
                        for name, imputer in base_imputers.items():
                             # Fit no Treino
                             try:
                                 if hasattr(imputer, 'fit_transform') and hasattr(imputer, 'transform'):
                                     imputer_outputs_train[name] = imputer.fit_transform(X_train_miss_norm)
                                     imputer_outputs_test[name] = imputer.transform(X_test_miss_norm)
                                 else:
                                     imputer.fit(X_train_miss_norm)
                                     imputer_outputs_train[name] = imputer.transform(X_train_miss_norm)
                                     imputer_outputs_test[name] = imputer.transform(X_test_miss_norm)
                             except Exception as e:
                                 print(f"Warning: Imputer {name} failed: {e}")
                                 # Fill with zeros or mean if failed? Or skip?
                                 # Skip for now
                                 pass

                        # Executar GP para cada seed
                        for seed in seeds:
                            print(f"\n    Seed GP: {seed}")
                            
                            # Run GP on this fold data
                            result = self.run_gp_on_data(
                                seed=seed,
                                X_train=X_train_miss_norm,
                                X_test=X_test_miss_norm,
                                imputer_outputs_train=imputer_outputs_train,
                                imputer_outputs_test=imputer_outputs_test,
                                config=config,
                                y_train_true=X_train_true_norm, # Referência para fitness é o X normalizado
                                y_test_true=X_test_true_norm,
                                y_train_target=y_train,
                                y_test_target=y_test
                            )
                            
                            # Metadata
                            result['dataset'] = dataset_name
                            result['missing_ratio'] = missing_ratio
                            result['fold'] = fold_idx
                            
                            self.all_runs.append(result)
                            fold_results_summary.append(result['test_score'])
                            total_runs += 1
                            
                            print(f"    Progresso: {total_runs}/{total_executions}")
                            
                            # Salvar resultados incrementalmente
                            self.save_results(fold_idx=fold_idx)
                    
                    # Relatório do Dataset/Ratio
                    if fold_results_summary:
                        mean_score = np.nanmean([s for s in fold_results_summary if s is not None])
                        std_score = np.nanstd([s for s in fold_results_summary if s is not None])
                        print(f"\nRESUMO {dataset_name} ({missing_ratio*100}%): Mean {mean_score:.4f} (+/- {std_score:.4f})")

            except Exception as e:
                print(f"ERRO ao processar {dataset_name}: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        print("\n" + "="*70)
        print(f"CONCLUÍDO! {total_runs} execuções realizadas.")
        print("="*70)
    
    def run_multiple_seeds(
        self,
        seeds: List[int],
        dataset_name: str = 'statlog_heart',
        missing_ratio: float = 0.2
    ):
        """
        Executa GP com múltiplas seeds.
        
        Args:
            seeds: Lista de seeds a testar
            dataset_name: Nome do dataset (de datasets_config.yaml)
            missing_ratio: Percentual de missing values
        """
        print("="*70)
        print(f"EXPERIMENTO GP - {len(seeds)} SEEDS")
        print("="*70)
        print(f"\nDataset: {dataset_name}")
        print(f"Missing ratio: {missing_ratio*100}%")
        print(f"Seeds: {seeds}")
        
        # Carregar dataset usando dataset_loader
        if dataset_name not in self.dataset_configs:
            raise ValueError(f"Dataset {dataset_name} não encontrado em datasets_config.yaml")
        
        config = self.dataset_configs[dataset_name]
        # CHANGE: Load RAW data (normalize=False) to avoid data leakage
        X, y = load_and_preprocess_dataset(dataset_name, config, verbose=True, data_dir=self.data_dir, normalize=False)
        
        print(f"\nDataset carregado: X={X.shape}, y={y.shape}")
        
        # Introduzir missing values
        X_missing, _ = generate_missing_data(
            X.copy(),
            mechanism='MCAR',
            missing_rate=missing_ratio,
            seed=42
        )
        
        # --- DIVISÃO E NORMALIZAÇÃO ---
        # Obter índices de split (Seed 42 fixa)
        indices = np.arange(X.shape[0])
        train_idx, test_idx = train_test_split(indices, test_size=0.2, random_state=42)
        
        # Criar Scaler e ajustar no TREINO MISSING (Conjunto de Desenvolvimento)
        # O teste NÃO é usado para ajustar a normalização (Data Leakage prevention)
        scaler = StandardScaler()
        scaler.fit(X_missing[train_idx])
        
        # Transformar tudo
        # Nota: X (original) também deve ser transformado para cálculo de erro correto depois
        X_norm = scaler.transform(X)
        X_missing_norm = scaler.transform(X_missing)

        # Criar imputadores base
        print("\nCriando imputadores base...")
        base_imputers = {
                        'mean': MeanImputer(),
                        'median': MedianImputer(),
                        'knn_5': KNNImputerWrapper(n_neighbors=5),
                        'knn_10': KNNImputerWrapper(n_neighbors=10),
                        'mice': MICEImputerWrapper(max_iter=10, random_state=42),
                        'svd': SVDImputerWrapper(rank=10),
                        # 'mode': ModeImputerWrapper(),
                    }
        
        # Treinar imputadores (Split Correctness)
        print("Treinando imputadores base (com split correto)...")
        # Reuse existing method for split execution
        imputer_outputs = self._run_imputers_split(base_imputers, X_missing_norm, train_idx, test_idx)
        
        # Configuração do GP
        with open(self.config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        # Executar para cada seed
        for seed in seeds:
            result = self.run_gp_with_seed(
                seed=seed,
                X=X_missing_norm,
                base_imputers=base_imputers,
                imputer_outputs=imputer_outputs,
                config=config,
                y_true=X_norm,  # Usar dados originais NORMALIZADOS para fitness de imputação
                y_target=y  # Labels para classificação
            )
            
            result['dataset'] = dataset_name
            result['missing_ratio'] = missing_ratio
            self.all_runs.append(result)
        
        print("\n" + "="*70)
        print(f"Concluído! {len(seeds)} execuções realizadas.")
        print("="*70)
    
    def save_results(self, fold_idx: int = None):
        """Salva todos os resultados."""
        # Usar timestamp fixo da inicialização
        timestamp = self.timestamp
        fold_suffix = f"_fold{fold_idx}" if fold_idx is not None else ""
        
        # 1. Salvar resumo em CSV
        summary_data = []
        for run in self.all_runs:
            # Filter runs if fold_idx is specified (optional, or just save all accumulated so far)
            # If we want to save purely incremental, we might just save all_runs again (overwriting or new file)
            # Let's save everything collected so far to a new file with fold suffix to avoid overwrite issues during parallel exec?
            # Or just overwrite the same file if no suffix?
            
            # For safety, let's include fold in summary
            summary_data.append({
                'seed': run['seed'],
                'dataset': run['dataset'],
                'missing_ratio': run['missing_ratio'],
                'fold': run.get('fold', -1),
                'best_fitness': float(run['best_fitness']),
                'test_score': float(run['test_score']) if run.get('test_score') is not None else None,
                'execution_time': run['execution_time'],
                'n_generations': run['n_generations'],
                'n_trees': len(run['best_program']),
                'total_program_length': sum(len(tree) for tree in run['best_program'])
            })
        
        df_summary = pd.DataFrame(summary_data)
        csv_path = self.results_dir / f"gp_seeds_summary_{timestamp}{fold_suffix}.csv"
        df_summary.to_csv(csv_path, index=False)
        print(f"\nSalvo resumo: {csv_path}")
        
        # 2. Salvar programas completos
        programs_path = self.results_dir / f"gp_programs_{timestamp}{fold_suffix}.json"
        programs_data = {}
        for run in self.all_runs:
            key = f"{run['dataset']}_miss{run['missing_ratio']}_fold{run.get('fold', 'X')}_seed{run['seed']}"
            programs_data[key] = {
                'dataset': run['dataset'],
                'missing_ratio': run['missing_ratio'],
                'fold': run.get('fold'),
                'seed': run['seed'],
                'program': run['best_program'],
                'fitness': float(run['best_fitness'])
            }
        
        with open(programs_path, 'w') as f:
            json.dump(programs_data, f, indent=2)
        print(f"Salvo programas: {programs_path}")
        
        # 3. Salvar histórico de evolução e logbooks (apenas pickle)
        # Para evitar muitos arquivos pequenos, salvamos o acumulado num pkl grande ou um pkl por run?
        # O código original salvava um pkl por run para evolution history.
        # Vamos manter isso mas talvez seja melhor checar se já existe para não reescrever sempre?
        # Como all_runs cresce, vamos apenas salvar os novos? 
        # Simplificação: salvar o arquivo de logbooks acumulado com sufixo.
        
        logbooks_path = self.results_dir / f"logbooks_{timestamp}{fold_suffix}.pkl"
        logbooks = {}
        for run in self.all_runs:
            key = f"{run['dataset']}_miss{run['missing_ratio']}_fold{run.get('fold', 'X')}_seed{run['seed']}"
            logbooks[key] = run['logbook']
            
        with open(logbooks_path, 'wb') as f:
            pickle.dump(logbooks, f)

        return csv_path
        print(f"Salvo todas as fitness: {all_fitnesses_path}")
        
        # 6. Salvar fitness por geração em CSV (formato tidy para análise)
        fitness_records = []
        for run in self.all_runs:
            for gen, fitnesses in run['all_fitnesses'].items():
                for idx, fitness in enumerate(fitnesses):
                    fitness_records.append({
                        'dataset': run['dataset'],
                        'missing_ratio': run['missing_ratio'],
                        'seed': run['seed'],
                        'generation': gen,
                        'individual_idx': idx,
                        'fitness': fitness
                    })
        
        if fitness_records:
            df_fitness = pd.DataFrame(fitness_records)
            fitness_csv_path = self.results_dir / f"fitness_per_generation_{timestamp}.csv"
            df_fitness.to_csv(fitness_csv_path, index=False)
            print(f"Salvo fitness por geração: {fitness_csv_path}")

        # 7. Salvar Learning Curves em CSV separado (Train vs Validation comparison)
        curve_records = []
        for run in self.all_runs:
            train_hist = run.get('history_train_fitness', [])
            val_hist = run.get('history_val_fitness', [])
            
            # Use max length, though typically they should match
            n_gens = max(len(train_hist), len(val_hist))
            
            for gen in range(n_gens):
                train_val = train_hist[gen] if gen < len(train_hist) else None
                val_val = val_hist[gen] if gen < len(val_hist) else None
                
                curve_records.append({
                    'dataset': run['dataset'],
                    'missing_ratio': run['missing_ratio'],
                    'seed': run['seed'],
                    'generation': gen,
                    'train_fitness_best': train_val,
                    'val_fitness_best': val_val
                })
                
        if curve_records:
            df_curves = pd.DataFrame(curve_records)
            curves_csv_path = self.results_dir / f"learning_curves_{timestamp}.csv"
            df_curves.to_csv(curves_csv_path, index=False)
            print(f"Salvo learning curves: {curves_csv_path}")
        
        return csv_path


def main():
    """Função principal."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Experimento GP com múltiplas seeds')
    parser.add_argument(
        '--config',
        type=str,
        default='config/gp_config_classifier.yaml',
        help='Caminho para configuração do GP'
    )
    parser.add_argument(
        '--seeds',
        type=int,
        nargs='+',
        default=[42],
        help='Lista de seeds a testar (default: [42])'
    )
    parser.add_argument(
        '--dataset',
        type=str,
        default=None,
        help='Dataset específico (se None, roda todos)'
    )
    parser.add_argument(
        '--missing-ratio',
        type=float,
        default=None,
        help='Taxa de missing específica (se None, usa 0.1, 0.2, 0.3)'
    )
    parser.add_argument(
        '--missing-ratios',
        type=float,
        nargs='+',
        default=[0.1, 0.2, 0.3],
        help='Lista de taxas de missing (default: 10%%, 20%%, 30%%)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='results/gp_seed_experiment',
        help='Diretório para salvar resultados'
    )
    parser.add_argument(
        '--datasets-config',
        type=str,
        default='config/datasets_config.yaml',
        help='Caminho para arquivo de configuração dos datasets'
    )
    
    args = parser.parse_args()
    
    # Executar experimento
    experiment = GPSeedExperiment(
        config_path=args.config,
        datasets_config_path=args.datasets_config,
        results_dir=args.output_dir
    )
    
    # Decidir se roda um dataset específico ou todos
    if args.dataset is not None:
        print(f"\nFiltrando para dataset único: {args.dataset}")
        if args.dataset in experiment.dataset_configs:
            experiment.dataset_configs = {args.dataset: experiment.dataset_configs[args.dataset]}
        else:
            print(f"Erro: Dataset {args.dataset} não encontrado na configuração.")
            return

    # Definir missing ratios
    if args.missing_ratio is not None:
        missing_ratios = [args.missing_ratio]
    else:
        missing_ratios = args.missing_ratios

    # Executar (sempre via run_multiple_datasets_and_ratios que agora implementa CV)
    experiment.run_multiple_datasets_and_ratios(
        seeds=args.seeds,
        missing_ratios=missing_ratios
    )
    
    print("\nSalvando resultados finais...")
    # save_results agora espera fold_idx, se passar None ele salva o acumulado (se implementado assim)
    # ou podemos não chamar aqui se já salvamos incrementalmente.
    # Vamos chamar passando None para tentar salvar um consolidado se a logica permitir
    experiment.save_results(fold_idx=None)
    
    print("\n" + "="*70)
    print("EXPERIMENTO CONCLUÍDO!")
    print("="*70)
    print(f"\nResultados disponíveis em: {experiment.results_dir}")
    print(f"\nPara analisar os resultados, execute:")
    print(f"python analysis/gp_seed_analysis.py {csv_path}")


if __name__ == '__main__':
    main()
