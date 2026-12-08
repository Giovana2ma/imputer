"""
Otimização de hiperparâmetros do Algoritmo Genético (GP) usando Optuna.

Este script procura os melhores hiperparâmetros (tamanho da população, taxas de crossover/mutação,
profundidade da árvore, etc) para o imputador GP.
"""

import os
import sys
import yaml
import pickle
import warnings
import copy
import numpy as np
import pandas as pd
import optuna
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Tuple

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from optuna.pruners import MedianPruner

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from gp.gp_imputer import GPImputer
from imputers.simple import MeanImputer, MedianImputer
from imputers.knn_imputer import KNNImputerWrapper
from imputers.mice_imputer import MICEImputerWrapper
from imputers.svd_imputer import SVDImputerWrapper
from data.missingness import generate_missing_data
from data.dataset_loader import load_dataset_configs, load_and_preprocess_dataset
from evaluation.metrics import rmse, mae

warnings.filterwarnings('ignore')


class GPOptimizer:
    """Classe para otimização do GPImputer com Optuna."""
    
    def __init__(self, config_path: str = "config/gp_config_classifier.yaml", datasets_config_path: str = "config/datasets_config.yaml"):
        """
        Inicializa o otimizador.
        """
        print(f"Carregando configuração GP de: {config_path}")
        with open(config_path, 'r') as f:
            self.base_gp_config = yaml.safe_load(f)
            
        print(f"Carregando configuração Datasets de: {datasets_config_path}")
        self.dataset_configs = load_dataset_configs(datasets_config_path)
        
        self.results_dir = Path("results/gp_optimization_teste")
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir = "datasets"
        self.all_results = []

    def suggest_params(self, trial: optuna.Trial) -> Dict[str, Any]:
        """
        Define o espaço de busca dos hiperparâmetros do GP e retorna dicionário plano.
        """
        config = self.base_gp_config.get('optuna', {}).get('parameters', {})
        
        # Default parameters
        params_to_use = {
            "population_size": {"type": "int", "low": 50, "high": 300, "step": 50},
            "generations": {"type": "int", "low": 20, "high": 100, "step": 10},
            "crossover_rate": {"type": "float", "low": 0.5, "high": 0.95},
            "mutation_rate": {"type": "float", "low": 0.05, "high": 0.4},
            "max_depth": {"type": "int", "low": 3, "high": 8},
            "tournament_size": {"type": "int", "low": 2, "high": 7}
        }
        
        # Override with config if present
        params_to_use.update(config)
        
        suggested = {}
        
        for name, spec in params_to_use.items():
            if spec['type'] == 'int':
                suggested[name] = trial.suggest_int(name, spec['low'], spec['high'], step=spec.get('step', 1))
            elif spec['type'] == 'float':
                suggested[name] = trial.suggest_float(name, spec['low'], spec['high'])
            elif spec['type'] == 'categorical':
                suggested[name] = trial.suggest_categorical(name, spec['choices'])
        
        return suggested

    def update_config(self, base_config: Dict, flat_params: Dict) -> Dict:
        """Atualiza a configuração base com os parâmetros planos do Optuna."""
        new_config = copy.deepcopy(base_config)
        
        # Helper to safely set nested keys
        def set_nested(cfg, path, value):
            current = cfg
            for key in path[:-1]:
                if key not in current:
                    current[key] = {}
                current = current[key]
            current[path[-1]] = value
            
        # Helper to append to list if unique
        def append_unique(cfg, path, value):
            current = cfg
            for key in path[:-1]:
                current = current[key]
            if value not in current[path[-1]]:
                current[path[-1]].append(value)
                
        # Helper to remove from list if present
        def remove_if_present(cfg, path, value):
            current = cfg
            for key in path[:-1]:
                current = current[key]
            if value in current[path[-1]]:
                current[path[-1]].remove(value)

        # Mapping flat param names to config paths
        param_mapping = {
            "population_size": ["population", "size"],
            "generations": ["population", "generations"],
            "crossover_rate": ["evolution", "crossover_rate"],
            "mutation_rate": ["evolution", "mutation_rate"],
            "tournament_size": ["evolution", "tournament_size"],
            "max_depth": ["tree", "max_depth"],
            "vector_crossover_probability": ["evolution", "vector_crossover_probability"],
            "feature_selection_probability": ["evolution", "feature_selection_probability"],
            "feature_mutation_probability": ["evolution", "feature_mutation_probability"]
        }
        
        for flat_key, value in flat_params.items():
            if flat_key in param_mapping:
                set_nested(new_config, param_mapping[flat_key], value)
            
            # Handle Imputer Selection
            if flat_key.startswith("use_imp_"):
                imputer_name = flat_key.replace("use_", "") # e.g. imp_mean
                terminals_path = ["terminals", "imputers"]
                if value: # True
                    # Check if already in list (it might be from base config), if not add?
                    # Actually base config has a list. If we are toggling, we should start from empty or modify base?
                    # Safer: Only ensure it follows the flag.
                    # Note: We rely on base_config having all or none? 
                    # Better strategy: If any use_imp param is present, we might want to reset the list first?
                    # But we iterate one by one.
                    # Let's assume we maintain the base list but ensure consistency.
                    pass 
                else:
                    remove_if_present(new_config, terminals_path, imputer_name)
                    
            # Handle Function Selection
            if flat_key.startswith("use_"):
                func_name = flat_key.replace("use_", "")
                
                # Operator mapping for special chars
                op_mapping = {
                    "add": "+",
                    "sub": "-",
                    "mul": "*",
                    "div": "/"
                }
                
                config_op_name = op_mapping.get(func_name, func_name)

                # Check binary or unary
                if func_name in ["step"]:
                    unary_path = ["functions", "unary_ops"]
                    if not value: remove_if_present(new_config, unary_path, config_op_name)
                elif func_name in ["min", "max", "avg", "add", "sub", "mul", "div"]: # Binary ops optimized
                    binary_path = ["functions", "binary_ops"]
                    if not value: remove_if_present(new_config, binary_path, config_op_name)
                    
        return new_config

    def objective(
        self,
        trial: optuna.Trial,
        X_train_miss: np.ndarray,
        X_val_miss: np.ndarray,
        base_imputers_outputs_train: Dict,
        base_imputers_outputs_val: Dict,
        y_train_true: np.ndarray, # Original normalized used for fitness
        y_train_target: np.ndarray,
        y_val_target: np.ndarray
    ) -> float:
        """
        Função objetivo: Treina GP no Train e avalia no Validation.
        """
        params = self.suggest_params(trial)
        config = self.update_config(self.base_gp_config, params)
        
        # For Optimization, we might want to reduce computational cost
        # Optionally reduce population/gens if trial is meant to be quick?
        # For now, use suggested params directly.
        
        # Seed fixa para o GP dentro do trial para determinismo nos comparações
        config['seed'] = 42 + trial.number # Use different seed per trial
        
        # Ensure at least one binary operator is present to avoid DEAP errors
        if not config.get('functions', {}).get('binary_ops') and not config.get('functions', {}).get('unary_ops'):
             # If all ops disabled by bad luck, re-enable a default
             config.setdefault('functions', {})['binary_ops'] = ['+']

        # Criar GP
        gp = GPImputer(config=config, original_dataset=y_train_true)
        
        try:
            # Fit no Treino (Train-Opt)
            # base_imputers dictionary is needed by fit method signature but we provide outputs pre-computed
            # We can pass empty base_imputers dict if outputs are provided?
            # Looking at code, it iterates base_imputers. We need to pass dummy imputer objects 
            # or refactor GPImputer. Let's pass dummy imputers corresponding to outputs keys.
            
            dummy_imputers = {k: None for k in base_imputers_outputs_train.keys()}

            gp.fit(
                X_train_miss, 
                base_imputers=dummy_imputers, 
                imputer_outputs=base_imputers_outputs_train, 
                y_true=y_train_true, # Needed for fitness calc during training
                y_target=y_train_target
            )
            
            # Validation Fitness
            # A métrica retornada em gp.best_val_fitness_ é calculada internamente no fit
            # se validation data for suportado, ou podemos fazer manual
            
            # O GP atual espera que a validação seja feita internamente ou retornamos o best_fitness do treino?
            # Se usarmos o best_fitness_ (que é do treino), podemos ter overfitting de parâmetros.
            # O ideal é usar o X_val_miss para calcular uma fitness independente.
            
            # Transform validation set
            X_val_imputed = gp.transform(X_val_miss, imputer_outputs=base_imputers_outputs_val)
            
            # Se tivermos labels (classificação), usaremos acurácia/f1. Se regressão/imputação, RMSE.
            # A config do GP define o fitness.
            
            # Vamos usar a mesma métrica definida no GP config
            metric = gp.fitness_metric_ # 'nrmse' or 'f1_classifier'
            
            score_val = float('inf')
            
            if 'f1' in metric or 'accuracy' in metric:
                 # Classificação
                 from sklearn.ensemble import RandomForestClassifier
                 from sklearn.metrics import f1_score
                 
                 clf = RandomForestClassifier(random_state=42)
                 clf.fit(gp.transform(X_train_miss, imputer_outputs=base_imputers_outputs_train), y_train_target)
                 X_val_final = X_val_imputed
                 y_pred = clf.predict(X_val_final)
                 
                 # Optuna minimize -> return negative score or change direction
                 score_val = -f1_score(y_val_target, y_pred, average='weighted') # Maximizar F1
            else:
                # Imputação (RMSE/NRMSE)
                # Precisamos de X_val_true? A função objetivo não recebeu X_val_true.
                # Vamos assumir otimização baseada no val_fitness reportado pelo GP se ele fizesse split interno,
                # mas aqui estamos fazendo split externo.
                # Como não passei X_val_true, não consigo calcular RMSE real de validação (com ground truth).
                
                # Solução: A função deve receber X_val_true
                 raise ValueError("X_val_true not provided and metric is imputation error")

        except Exception as e:
            print(f"Trial failed: {e}")
            return float('inf')

        return score_val

    def objective_wrapper(self, trial, X_train, y_train, X_true_train, X_val, y_val, X_true_val, base_imputers, scaler):
        """Wrapper to prepare data and handle metrics."""
        
        # Gerar outputs dos imputadores base para Train e Val deste trial
        outputs_train = {}
        outputs_val = {}
        
        # Precompute base imputers for this split (Fixed for all trials in this split)
        # Note: This should ideally be outside objective to save time, but passing kwargs to objective is cleaner
        # Assuming base_imputers are already fitted on X_train outside.
        
        for name, imp in base_imputers.items():
            try:
                # Assuming imp is already fitted on X_train (Train-Opt)
                # If they were fitted on the larger X_train_fold, we might have leakage if we don't refit.
                # But refitting inside every trial is too slow.
                # Let's refit ONCE per OPTIMIZATION session (Fold split), passed as argument.
                pass
            except: pass
            
        params = self.suggest_params(trial)
        config = self.update_config(self.base_gp_config, params)
        config['seed'] = 42
        
        gp = GPImputer(config=config, original_dataset=X_true_train)
        
        # Dummy dict
        dummy_imps = {k: None for k in base_imputers.keys()}
        
        # Precisamos computar os outputs aqui se não vieram prontos.
        # Vamos assumir que virão prontos via partial ou lambda no optimize.
        return 0.0

    def save_fold_results(self, dataset_name, missing_ratio, fold_idx, study, test_score, gp_model=None):
        """Salva os resultados do fold."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        prefix = f"gp_{dataset_name}_miss{int(missing_ratio*100)}_fold{fold_idx}_{timestamp}"
        
        # 1. Best Params YAML
        results = {
            'dataset': dataset_name,
            'missing_ratio': float(missing_ratio),
            'fold': int(fold_idx),
            'imputer': 'gp',
            'test_score': float(test_score),
            'best_value': float(study.best_value),
            'best_params': study.best_params,
            'n_trials': len(study.trials),
            'timestamp': timestamp
        }
        
        # Add best individual info if available
        if gp_model is not None and hasattr(gp_model, 'best_individual_'):
             results['best_program_str'] = [str(tree) for tree in gp_model.best_individual_]
        
        yaml_path = self.results_dir / f"best_params_{prefix}.yaml"
        with open(yaml_path, 'w') as f:
            yaml.dump(results, f, default_flow_style=False)
            
        # Save Pickle of GP Model (contains individual)
        # if gp_model is not None:
        #      try:
        #          with open(self.results_dir / f"model_{prefix}.pkl", 'wb') as f:
        #              pickle.dump(gp_model, f)
        #      except Exception as e:
        #          print(f"Erro ao salvar pickle do modelo: {e}")

        # 2. Trials CSV
        # try:
        #     df_trials = study.trials_dataframe()
        #     csv_path = self.results_dir / f"trials_{prefix}.csv"
        #     df_trials.to_csv(csv_path, index=False)
        # except Exception as e:
        #     print(f"Erro ao salvar CSV de trials: {e}")

        # 3. Plots
        # try:
        #     fig1 = optuna.visualization.plot_optimization_history(study)
        #     fig1.write_html(self.results_dir / f"optimization_history_{prefix}.html")
            
        #     if len(study.trials) > 10:
        #         fig2 = optuna.visualization.plot_param_importances(study)
        #         fig2.write_html(self.results_dir / f"param_importance_{prefix}.html")
        # except Exception as e:
        #     # Plotly might not be installed or other issue
        #     pass
            
        print(f"  Resultados salvos em {self.results_dir}")

    def run_all(self, dataset_name=None, missing_ratio=None, n_trials=None):
        """Executa otimização para todos os datasets/ratios configurados ou específicos."""
        
        # Override n_trials from config if provided
        yaml_trials = self.base_gp_config.get('optuna', {}).get('n_trials', 20)
        n_trials = n_trials or yaml_trials

        datasets_to_run = [dataset_name] if dataset_name else self.dataset_configs.keys()
        
        # Default ratios to run -> assuming 10%, 20%, 30% if not specified
        ratios_to_run = [missing_ratio] if missing_ratio else [0.1, 0.2, 0.3]
        
        print(f"Datasets: {list(self.dataset_configs.keys())}")
        print(f"Ratios: {ratios_to_run}")
        
        for name in datasets_to_run:
            if name not in self.dataset_configs:
                print(f"Dataset {name} not found in config. Skipping.")
                continue
                
            for ratio in ratios_to_run:
                try:
                    self.optimize_dataset(name, ratio, n_trials)
                except Exception as e:
                    print(f"Error optimizing {name} ({ratio}): {e}")
                    import traceback
                    traceback.print_exc()

    def optimize_dataset(self, dataset_name, missing_ratio, n_trials=20):
        print(f"\n==================================================")
        print(f"Iniciando Otimização GP: {dataset_name} ({missing_ratio})")
        print(f"==================================================")
        
        # 1. Load Data
        config = self.dataset_configs[dataset_name]
        # Load raw data always for split sanity
        X, y = load_and_preprocess_dataset(dataset_name, config, verbose=False, data_dir=self.data_dir, normalize=False)
        X = X.astype(float)
        
        # 2. Missing
        X_missing_full, _ = generate_missing_data(X.copy(), 'MCAR', missing_ratio, seed=42)
        
        # 3. 5-Fold CV
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        results_summary = []
        
        for fold_idx, (train_full_idx, test_idx) in enumerate(skf.split(X_missing_full, y)):
            print(f"\n--- FOLD {fold_idx + 1}/5 ---")
            
            # Dados deste Fold
            X_train_full = X_missing_full[train_full_idx]
            X_test = X_missing_full[test_idx]
            y_train_full = y[train_full_idx]
            y_test = y[test_idx]
            X_true_train_full = X[train_full_idx]
            X_true_test = X[test_idx]
            
            # Normalização (Fit no Fold Train Full)
            scaler = StandardScaler()
            scaler.fit(X_train_full)
            X_train_full_norm = scaler.transform(X_train_full)
            X_test_norm = scaler.transform(X_test)
            X_true_train_full_norm = scaler.transform(X_true_train_full)
            X_true_test_norm = scaler.transform(X_true_test)
            
            # --- SPLIT INTERNO PARA OTUNA (Train/Val) ---
            # 80% Train, 20% Val (dentro do fold train)
            # Estratificar se for classificação para manter distribuição
            stratify_param = None
            metric_check = self.base_gp_config.get('fitness', {}).get('metric', '')
            if 'f1' in metric_check or 'accuracy' in metric_check:
                stratify_param = y_train_full

            X_opt_train, X_opt_val, y_opt_train, y_opt_val, train_opt_idx, val_opt_idx = train_test_split(
                X_train_full_norm, y_train_full, np.arange(len(X_train_full_norm)), 
                test_size=0.25, random_state=42, stratify=stratify_param
            )
            # True values correspondentes
            X_true_opt_train = X_true_train_full_norm[train_opt_idx]
            X_true_opt_val = X_true_train_full_norm[val_opt_idx]
            
            # Pre-treinar Base Imputers no Treino-Opt
            print("  Preparando Base Imputers (Opt)...")
            base_imputers_opt = {
                'mean': MeanImputer(),
                'knn_5': KNNImputerWrapper(n_neighbors=5),
                'knn_10': KNNImputerWrapper(n_neighbors=10),
                'median': MedianImputer(),
                'svd': SVDImputerWrapper(rank=10),
                'mice': MICEImputerWrapper(max_iter=10, random_state=42)
            }
            outputs_opt_train = {}
            outputs_opt_val = {}
            
            for name, imp in base_imputers_opt.items():
                if hasattr(imp, 'fit_transform'):
                    outputs_opt_train[name] = imp.fit_transform(X_opt_train)
                    outputs_opt_val[name] = imp.transform(X_opt_val)
                else:
                    imp.fit(X_opt_train)
                    outputs_opt_train[name] = imp.transform(X_opt_train)
                    outputs_opt_val[name] = imp.transform(X_opt_val)
            
            # --- OPTUNA STUDY ---
            print("  Executando Optuna...")
            study = optuna.create_study(direction="minimize")
            
            def objective_func(trial):
                params = self.suggest_params(trial)
                config = self.update_config(self.base_gp_config, params)
                
                # Dynamic seed per trial
                config['seed'] = 42 + trial.number
                
                # Check safeguards
                if not config.get('functions', {}).get('binary_ops') and not config.get('functions', {}).get('unary_ops'):
                     config.setdefault('functions', {})['binary_ops'] = ['+']

                # Criar GP
                gp = GPImputer(config=config, original_dataset=X_true_opt_train)
                
                try:
                    # Pass base_imputers_opt so GPImputer can regenerate outputs for corrupted data
                    # Use deepcopy to avoid side effects between trials 
                    gp.fit(
                        X_opt_train, 
                        base_imputers=copy.deepcopy(base_imputers_opt), 
                        imputer_outputs=outputs_opt_train,
                        y_true=X_true_opt_train,
                        y_target=y_opt_train
                    )
                    
                    # Eval on Val
                    X_val_imputed = gp.transform(X_opt_val, imputer_outputs=outputs_opt_val)
                    
                    # Avaliação (RMSE ou F1 dependendo da config)
                    metric = config.get('fitness', {}).get('metric', 'rmse')
                    
                    if 'f1' in metric or 'accuracy' in metric:
                         # Classificação
                         # Precisamos de um classificador externo para avaliar a qualidade da imputação
                         # Seguindo a lógica do config: "Usa F1-score do classificador como fitness"
                         # Se o GP treinou otimizando F1, o best_val_fitness_ dele já seria o F1 interno
                         # Mas para ser justo no Optuna, vamos treinar um classificador padrão no dataset imputado
                         
                         from sklearn.linear_model import LogisticRegression
                         from sklearn.metrics import f1_score
                         
                         # Usar parametros do config se possivel, ou default
                         clf = LogisticRegression(random_state=42, n_jobs=1, max_iter=1000, solver='liblinear')
                         clf.fit(gp.transform(X_opt_train, imputer_outputs=outputs_opt_train), y_opt_train)
                         
                         y_pred_val = clf.predict(X_val_imputed)
                         val_score = f1_score(y_opt_val, y_pred_val, average='weighted')
                         
                         # Optuna minimiza -> Inverter sinal
                         return -val_score
                    else:
                        # Imputação (RMSE) - Calculate only on missing values
                        mask_val = np.isnan(X_opt_val)
                        if np.any(mask_val):
                            val_score = rmse(X_true_opt_val[mask_val], X_val_imputed[mask_val])
                        else:
                            val_score = 0.0
                            
                        print(f"    Val Score (RMSE on missing): {val_score:.4f}")
                        return val_score

                except Exception as e:
                    print(f"Trial Error: {e}")
                    import traceback
                    traceback.print_exc()
                    return float('inf')
            
            # Set shorter timeout for trials if needed or pass parameter
            study.optimize(objective_func, n_trials=n_trials)
            
            print(f"  Best Val Score: {study.best_value:.4f}")
            print(f"  Best Params: {study.best_params}")
            
            # --- FINAL TEST ON FOLD ---
            print("  Treinando Modelo Final (Best Params)...")
            
            # Refit Base Imputers on Full Fold Train
            outputs_full_train = {}
            outputs_full_test = {}
            
            for name, imp in base_imputers_opt.items():
                # Re-instantiate/Clone to reset
                # imp = clone(imp) # Clone might not work for wrappers easily
                imp.fit(X_train_full_norm)
                outputs_full_train[name] = imp.transform(X_train_full_norm)
                outputs_full_test[name] = imp.transform(X_test_norm)
            
            # Config Final
            final_config = self.update_config(self.base_gp_config, study.best_params)
            final_config['seed'] = 42
            
            gp_final = GPImputer(config=final_config, original_dataset=X_true_train_full_norm)
            gp_final.fit(
                X_train_full_norm,
                base_imputers=copy.deepcopy(base_imputers_opt),
                imputer_outputs=outputs_full_train,
                y_true=X_true_train_full_norm,
                y_target=y_train_full
            )
            
            # Test Score Final
            metric = self.base_gp_config.get('fitness', {}).get('metric', 'rmse')
            
            X_test_final = gp_final.transform(X_test_norm, imputer_outputs=outputs_full_test)
            
            if 'f1' in metric or 'accuracy' in metric:
                 from sklearn.linear_model import LogisticRegression
                 from sklearn.metrics import f1_score
                 
                 clf = LogisticRegression(random_state=42, n_jobs=1, max_iter=1000, solver='liblinear')
                 # Treinar no Full Fold Train imputado
                 clf.fit(gp_final.transform(X_train_full_norm, imputer_outputs=outputs_full_train), y_train_full)
                 
                 y_pred_test = clf.predict(X_test_final)
                 test_score = f1_score(y_test, y_pred_test, average='weighted')
                 print(f"  Fold Test Score (F1): {test_score:.4f}")
            else:
                 mask_test = np.isnan(X_test_norm)
                 if np.any(mask_test):
                     test_score = rmse(X_true_test_norm[mask_test], X_test_final[mask_test])
                 else:
                     test_score = 0.0
                 print(f"  Fold Test Score (RMSE on missing): {test_score:.4f}")
            
            results_summary.append({
                'fold': fold_idx,
                'val_score': -study.best_value if 'f1' in metric else study.best_value, # Desinverter se for F1
                'test_score': float(test_score),
                'best_params': study.best_params
            })
            
            # Save Fold Results
            self.save_fold_results(dataset_name, missing_ratio, fold_idx, study, test_score, gp_model=gp_final)
            
        return results_summary


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default=None, help='Dataset específico (default: todos)')
    parser.add_argument('--ratio', type=float, default=None, help='Missing Ratio específico (default: [0.1, 0.2, 0.3])')
    parser.add_argument('--trials', type=int, default=None, help='Número de trials (override do config)')
    parser.add_argument('--config', type=str, default='config/gp_config_classifier.yaml', help='Path to GP Config')
    
    args = parser.parse_args()
    
    opt = GPOptimizer(config_path=args.config)
    
    # Run all or specific
    opt.run_all(args.dataset, args.ratio, args.trials)

if __name__ == '__main__':
    main()
