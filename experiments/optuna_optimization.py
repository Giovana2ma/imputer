"""
Otimização de hiperparâmetros de imputadores usando Optuna.

Este script otimiza os hiperparâmetros dos imputadores (KNN, MICE, MissForest, SVD)
usando Optuna, avaliando a qualidade da imputação através do F1-score de um classificador.
"""

import os
import sys
import yaml
import pickle
import warnings
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd
import optuna
from optuna.pruners import MedianPruner
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import get_scorer
from sklearn.model_selection import cross_val_score, StratifiedKFold, train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from imputers.knn_imputer import KNNImputerWrapper
from imputers.mice_imputer import MICEImputerWrapper
from imputers.missforest_imputer import MissForestImputerWrapper
from imputers.svd_imputer import SVDImputerWrapper
from data.missingness import generate_missing_data
from data.dataset_loader import load_dataset_configs, load_and_preprocess_dataset
from evaluation.metrics import rmse, mae

warnings.filterwarnings('ignore')


class OptunaImputer:
    """Classe para otimização de imputadores com Optuna."""
    
    def __init__(self, config_path: str, datasets_config_path: str = "config/datasets_config.yaml"):
        """
        Inicializa o otimizador.
        
        Args:
            config_path: Caminho para o arquivo de configuração YAML do Optuna
            datasets_config_path: Caminho para o arquivo de configuração dos datasets
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.results_dir = Path(self.config['results']['output_dir'])
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        # Carregar configurações de datasets
        self.dataset_configs = load_dataset_configs(datasets_config_path)
        
        self.all_results = []
        
    def load_dataset(self, dataset_name: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Carrega um dataset usando o dataset_loader.
        
        Args:
            dataset_name: Nome do dataset
            
        Returns:
            X, y: Features e target
        """
        if dataset_name not in self.dataset_configs:
            raise ValueError(f"Dataset {dataset_name} não encontrado em datasets_config.yaml")
        
        config = self.dataset_configs[dataset_name]
        # Carregar SEM normalizar para evitar data leakage
        X, y = load_and_preprocess_dataset(dataset_name, config, verbose=False, normalize=False)
        
        return X, y
    
    def create_classifier(self) -> Any:
        """Cria o classificador baseado na configuração."""
        clf_config = self.config['classifier']
        clf_type = clf_config['type']
        params = clf_config.get('params', {})
        
        # Mapeamento de tipos para classes
        classifier_map = {
            'random_forest': RandomForestClassifier,
            'logistic_regression': LogisticRegression,
            'svm': SVC,
            'decision_tree': DecisionTreeClassifier,
            'knn': KNeighborsClassifier
        }
        
        if clf_type not in classifier_map:
            raise ValueError(f"Unknown classifier type: {clf_type}")
        
        return classifier_map[clf_type](**params)
    
    def suggest_params(self, trial: optuna.Trial, imputer_name: str) -> Dict[str, Any]:
        """
        Sugere hiperparâmetros para um trial usando Optuna.
        
        Args:
            trial: Trial do Optuna
            imputer_name: Nome do imputador
            
        Returns:
            Dicionário com os parâmetros sugeridos
        """
        params_config = self.config['imputers'][imputer_name]['params']
        params = {}
        
        for param_name, param_spec in params_config.items():
            param_type = param_spec['type']
            
            if param_type == 'int':
                params[param_name] = trial.suggest_int(
                    param_name,
                    param_spec['low'],
                    param_spec['high'],
                    step=param_spec.get('step', 1)
                )
            elif param_type == 'float':
                params[param_name] = trial.suggest_float(
                    param_name,
                    param_spec['low'],
                    param_spec['high']
                )
            elif param_type == 'loguniform':
                params[param_name] = trial.suggest_float(
                    param_name,
                    float(param_spec['low']),
                    float(param_spec['high']),
                    log=True
                )
            elif param_type == 'categorical':
                params[param_name] = trial.suggest_categorical(
                    param_name,
                    param_spec['choices']
                )
            else:
                raise ValueError(f"Unknown parameter type: {param_type}")
        
        return params
    
    def create_imputer(self, imputer_name: str, params: Dict[str, Any]) -> Any:
        """
        Cria um imputador com os parâmetros especificados.
        
        Args:
            imputer_name: Nome do imputador
            params: Parâmetros do imputador
            
        Returns:
            Instância do imputador
        """
        # Tenta pegar random_state de vários lugares ou usa default 42
        try:
            random_state = self.config.get('random_state', 
                           self.config.get('missingness', {}).get('random_state', 
                           self.config.get('cross_validation', {}).get('random_state', 42)))
        except:
            random_state = 42
        
        if imputer_name == 'knn':
            return KNNImputerWrapper(**params)
        
        elif imputer_name == 'mice':
            return MICEImputerWrapper(**params, random_state=random_state)
        
        elif imputer_name == 'missforest':
            return MissForestImputerWrapper(**params, random_state=random_state)
        
        elif imputer_name == 'svd':
            return SVDImputerWrapper(**params)
        
        else:
            raise ValueError(f"Unknown imputer: {imputer_name}")
    
    def objective(
        self,
        trial: optuna.Trial,
        imputer_name: str,
        X_missing: np.ndarray,
        y: np.ndarray,
        X_true: np.ndarray = None,
        X_val_missing: np.ndarray = None,
        y_val: np.ndarray = None,
        X_val_true: np.ndarray = None
    ) -> float:
        """
        Função objetivo para otimização.
        
        Args:
            trial: Trial do Optuna
            imputer_name: Nome do imputador
            X_missing: Features com missing values (TRAIN)
            y: Target (TRAIN)
            X_true: Features originais (TRAIN)
            X_val_missing: Features com missing values (VALIDATION)
            y_val: Target (VALIDATION)
            X_val_true: Features originais (VALIDATION)
            
        Returns:
            Score calculado na validação
        """
        # Sugerir parâmetros
        params = self.suggest_params(trial, imputer_name)
        
        # Criar imputador
        try:
            imputer = self.create_imputer(imputer_name, params)
        except Exception as e:
            print(f"Error creating imputer: {e}")
            return 0.0 if self.config['optuna']['direction'] == 'maximize' else 1e9
        
        # Treinar (Fit) no conjunto de Treino apenas
        try:
            X_imputed = imputer.fit_transform(X_missing)
        except Exception as e:
            print(f"Error during imputation (fit_transform): {e}")
            return 0.0 if self.config['optuna']['direction'] == 'maximize' else 1e9
            
        # Imputar Validação
        if X_val_missing is not None:
             try:
                X_val_imputed = imputer.transform(X_val_missing)
             except Exception as e:
                print(f"Error during imputation (transform validation): {e}")
                return 0.0 if self.config['optuna']['direction'] == 'maximize' else 1e9
        else:
             # Se não houver validação, retornamos erro (pois a estratégia mudou)
              return 0.0 if self.config['optuna']['direction'] == 'maximize' else 1e9

            
        # Verificar qual métrica usar
        metric_config = self.config['classifier']['metric']
        score_val = 0.0
        
        # --- CALCULAR SCORE (Validation) ---
        if metric_config in ['rmse', 'mae']:
            if X_val_true is None:
                raise ValueError("X_val_true required for imputation metrics")
                
            # Calcular erro apenas nos valores missing da validação
            mask = np.isnan(X_val_missing)
            if not np.any(mask):
                score_val = 0.0
            else:
                y_true_part = X_val_true[mask]
                y_pred_part = X_val_imputed[mask]
                
                if metric_config == 'rmse':
                    score_val = rmse(y_true_part, y_pred_part)
                elif metric_config == 'mae':
                    score_val = mae(y_true_part, y_pred_part)

            # --- CALCULAR SCORE (Train) ---
            score_train = 0.0
            if X_true is not None:
                mask_train = np.isnan(X_missing)
                if np.any(mask_train):
                    y_true_train = X_true[mask_train]
                    y_pred_train = X_imputed[mask_train]
                    if metric_config == 'rmse':
                        score_train = rmse(y_true_train, y_pred_train)
                    elif metric_config == 'mae':
                        score_train = mae(y_true_train, y_pred_train)
        
        else:
            # Caso contrário, usar classificador
            
            # Criar classificador
            classifier = self.create_classifier()
            
            # Treinar classificador no TRAIN imputado
            classifier.fit(X_imputed, y)
             
            # Avaliar na VALIDAÇÃO imputada
            scorer = get_scorer(metric_config)
            score_val = scorer(classifier, X_val_imputed, y_val)

            # Avaliar no TREINO imputado
            score_train = scorer(classifier, X_imputed, y)

        # Converter para float python nativo
        score_train = float(score_train)
        score_val = float(score_val)

        # Salvar fitness de treino no trial
        trial.set_user_attr("train_fitness", score_train)

        return score_val
    
    def optimize_imputer(
        self,
        imputer_name: str,
        dataset_name: str,
        X_missing: np.ndarray,
        y: np.ndarray,
        X_true: np.ndarray = None,
        X_test_missing: np.ndarray = None,
        y_test: np.ndarray = None,
        X_test_true: np.ndarray = None,
        fold_idx: int = 0
    ) -> optuna.Study:
        """
        Otimiza um imputador para um dataset específico.
        
        Args:
            imputer_name: Nome do imputador
            dataset_name: Nome do dataset
            X_missing: Features com missing values (TRAIN FULL - 80%)
            y: Target (TRAIN FULL)
            X_true: Features originais (TRAIN FULL)
            X_test_missing: Features com missing values (TEST - 20%)
            y_test: Target (TEST)
            X_test_true: Features originais (TEST)
            fold_idx: Índice do fold atual (0-4)
            
        Returns:
            Estudo do Optuna
        """
        print(f"\n{'='*70}")
        print(f"Otimizando {imputer_name.upper()} no dataset {dataset_name} [Fold {fold_idx}]")
        print(f"{'='*70}")
        
        # Dividir Treino Full em Treino (Opt) e Validação (Opt)
        # Usando 25% de 80% gera 20% do total para validação
        # Usar estratificação se for problemas de classificação (metric != rmse/mae)
        stratify_param = None
        if self.config['classifier']['metric'] not in ['rmse', 'mae']:
            stratify_param = y

        X_train_opt, X_val_opt, y_train_opt, y_val_opt, X_true_train_opt, X_true_val_opt = train_test_split(
            X_missing, y, X_true, test_size=0.25, random_state=42, stratify=stratify_param
        )

        optuna_config = self.config['optuna']
        
        # Criar estudo
        study_name = f"{optuna_config['study_name']}_{imputer_name}_{dataset_name}_fold{fold_idx}"
        
        pruner = MedianPruner() if optuna_config['pruning']['enabled'] else None
        
        study = optuna.create_study(
            study_name=study_name,
            direction=optuna_config['direction'],
            pruner=pruner,
            storage=optuna_config.get('storage'),
            load_if_exists=True
        )
        
        # Otimizar
        study.optimize(
            lambda trial: self.objective(
                trial, 
                imputer_name, 
                X_train_opt, 
                y_train_opt, 
                X_true_train_opt,
                X_val_opt,
                y_val_opt,
                X_true_val_opt
            ),
            n_trials=optuna_config['n_trials'],
            timeout=optuna_config.get('timeout'),
            n_jobs=optuna_config.get('n_jobs', 1),
            show_progress_bar=True
        )
        
        # Resultados
        best_val = study.best_value
        metric = self.config['classifier']['metric']
        print(f"\nMelhor {metric} (Validação): {best_val:.4f}")
        
        print(f"Melhores parâmetros:")
        for param, value in study.best_params.items():
            print(f"  {param}: {value}")
            
        # --- AVALIAÇÃO FINAL NO TESTE ---
        print("\nAvaliando melhor modelo no conjunto de TESTE (retreinando em Train+Val)...")
        try:
             # Recriar melhor imputador
             best_imputer = self.create_imputer(imputer_name, study.best_params)
             
             # Treinar no TRAIN FULL (Train + Val)
             X_full_imputed = best_imputer.fit_transform(X_missing)
             
             # Imputar TESTE
             X_test_imputed = best_imputer.transform(X_test_missing)
             
             test_score = 0.0
             if metric in ['rmse', 'mae']:
                 if X_test_true is not None:
                      mask_test = np.isnan(X_test_missing)
                      if np.any(mask_test):
                           y_true_t = X_test_true[mask_test]
                           y_pred_t = X_test_imputed[mask_test]
                           if metric == 'rmse':
                               test_score = rmse(y_true_t, y_pred_t)
                           else:
                               test_score = mae(y_true_t, y_pred_t)
             else:
                  # Classificação
                  classifier_final = self.create_classifier()
                  classifier_final.fit(X_full_imputed, y)
                  scorer = get_scorer(metric)
                  test_score = scorer(classifier_final, X_test_imputed, y_test)
             
             print(f"Final TEST {metric}: {test_score:.4f}")
             
             # Converter para float python nativo
             test_score = float(test_score)
             
             # Adicionar score de teste ao estudo (para salvar corretamente)
             study.set_user_attr("test_score", test_score)

        except Exception as e:
             print(f"Erro na avaliação final de teste: {e}")
        
        return study
    
    def save_results(
        self,
        study: optuna.Study,
        imputer_name: str,
        dataset_name: str,
        missing_ratio: float,
        fold_idx: int = 0
    ):
        """
        Salva os resultados da otimização.
        
        Args:
            study: Estudo do Optuna
            imputer_name: Nome do imputador
            dataset_name: Nome do dataset
            missing_ratio: Percentual de missing values
            fold_idx: Índice do fold atual
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Preparar dados
        trials_data = []
        for trial in study.trials:
            trial_dict = {
                'trial_number': trial.number,
                'fitness': trial.value,
                'test_score': trial.user_attrs.get('test_score', None),
                'train_fitness': trial.user_attrs.get('train_fitness', None),
                'imputer': imputer_name,
                'dataset': dataset_name,
                'missing_ratio': missing_ratio,
                'fold': fold_idx,
                **trial.params
            }
            trials_data.append(trial_dict)
            self.all_results.append(trial_dict)
        
        # Salvar trials individuais
        if self.config['results']['save']['all_trials']:
            df_trials = pd.DataFrame(trials_data)
            
            save_format = self.config['results']['save_format']
            
            if save_format in ['csv', 'both']:
                csv_path = self.results_dir / f"trials_{imputer_name}_{dataset_name}_miss{int(missing_ratio*100)}_fold{fold_idx}_{timestamp}.csv"
                df_trials.to_csv(csv_path, index=False)
                print(f"Trials salvos em: {csv_path}")
            
            if save_format in ['json', 'both']:
                json_path = self.results_dir / f"trials_{imputer_name}_{dataset_name}_miss{int(missing_ratio*100)}_fold{fold_idx}_{timestamp}.json"
                df_trials.to_json(json_path, orient='records', indent=2)
        
        # Salvar melhores parâmetros
        if self.config['results']['save']['best_params']:
            best_params = {
                'imputer': imputer_name,
                'dataset': dataset_name,
                'missing_ratio': missing_ratio,
                'fold': fold_idx,
                'best_fitness': float(study.best_value),
                'best_params': study.best_params,
                'test_score': study.user_attrs.get('test_score'),
                'n_trials': len(study.trials),
                'timestamp': timestamp
            }
            
            best_path = self.results_dir / f"best_params_{imputer_name}_{dataset_name}_miss{int(missing_ratio*100)}_fold{fold_idx}_{timestamp}.yaml"
            with open(best_path, 'w') as f:
                yaml.dump(best_params, f, default_flow_style=False)
        
        # Salvar objeto do estudo
        if self.config['results']['save']['study_object']:
            study_path = self.results_dir / f"study_{imputer_name}_{dataset_name}_miss{int(missing_ratio*100)}_fold{fold_idx}_{timestamp}.pkl"
            with open(study_path, 'wb') as f:
                pickle.dump(study, f)
        
        # Salvar plots
        if self.config['results']['save']['plots']:
            try:
                import plotly
                
                # Optimization history
                fig = optuna.visualization.plot_optimization_history(study)
                fig.write_html(self.results_dir / f"optimization_history_{imputer_name}_{dataset_name}_fold{fold_idx}_{timestamp}.html")
                
                # Parameter importance
                if len(study.trials) > 10:
                    fig = optuna.visualization.plot_param_importances(study)
                    fig.write_html(self.results_dir / f"param_importance_{imputer_name}_{dataset_name}_fold{fold_idx}_{timestamp}.html")
            except Exception as e:
                print(f"Warning: Could not save plots: {e}")
    
    def run(self):
        """Executa a otimização completa."""
        print(f"\n{'#'*70}")
        print("OTIMIZAÇÃO DE HIPERPARÂMETROS COM OPTUNA")
        print(f"{'#'*70}")
        
        # Iterar sobre datasets configurados
        dataset_names = self.config.get('datasets', [])
        print(f"\nDatasets configurados para otimização: {dataset_names}")
        
        if not dataset_names:
            print("AVISO: Nenhum dataset configurado em optuna_config.yaml")
            return
        
        for dataset_name in dataset_names:
            print(f"\n{'='*70}")
            print(f"Dataset: {dataset_name}")
            print(f"{'='*70}")
            
            # Carregar dataset usando dataset_loader
            try:
                X, y = self.load_dataset(dataset_name)
                # Ensure X is float to allow NaN assignment during missing data generation
                X = X.astype(float)
            except Exception as e:
                print(f"ERRO ao carregar dataset {dataset_name}: {e}")
                continue
            
            # Iterar sobre ratios de missing values
            for missing_ratio in self.config['missingness']['ratios']:
                print(f"\nMissing ratio: {missing_ratio*100}%")
                
                # Introduzir missing values GLOBALMENTE (para consistência com outros experimentos)
                # Seed fixa 42 para geração de missing
                X_missing_full, mask_full = generate_missing_data(
                    X.copy(),
                    mechanism=self.config['missingness']['mechanism'],
                    missing_rate=missing_ratio,
                    seed=42  # Seed fixa 42
                )

                # Configurar 5-Fold Cross-Validation (Stratified se for classificação)
                # Usando seed fixa 42 para reproducibilidade
                skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
                
                fold_results = {} # {imputer_name: [scores]}

                # Loop pelos folds
                for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X_missing_full, y)):
                    print(f"\n--- FOLD {fold_idx + 1}/5 ---")
                    
                    # Split dos dados para este fold
                    X_train_miss = X_missing_full[train_idx]
                    X_test_miss = X_missing_full[test_idx]
                    y_train = y[train_idx]
                    y_test = y[test_idx]
                    
                    X_train_true = X[train_idx]
                    X_test_true = X[test_idx]
                    
                    # --- NORMALIZAÇÃO (Sem Leakage) ---
                    # Ajustar scaler apenas no TREINO DESTE FOLD
                    scaler = StandardScaler()
                    scaler.fit(X_train_miss)
                    
                    # Transformar
                    X_train_miss = scaler.transform(X_train_miss)
                    X_test_miss = scaler.transform(X_test_miss)
                    X_train_true = scaler.transform(X_train_true)
                    X_test_true = scaler.transform(X_test_true)
                    
                    # Iterar sobre imputadores
                    for imputer_name, imputer_config in self.config['imputers'].items():
                        if not imputer_config['enabled']:
                            continue
                        
                        if imputer_name not in fold_results:
                            fold_results[imputer_name] = []

                        # Otimizar (Usando APENAS TRAIN do fold para otimização)
                        study = self.optimize_imputer(
                            imputer_name,
                            dataset_name,
                            X_train_miss,
                            y_train,
                            X_true=X_train_true,
                            X_test_missing=X_test_miss,
                            y_test=y_test,
                            X_test_true=X_test_true,
                            fold_idx=fold_idx
                        )
                        
                        # Pegar score do teste deste fold
                        test_score = study.user_attrs.get("test_score")
                        if test_score is not None:
                            fold_results[imputer_name].append(test_score)
                        
                        # Salvar resultados
                        self.save_results(
                            study,
                            imputer_name,
                            dataset_name,
                            missing_ratio,
                            fold_idx=fold_idx
                        )

                # Reportar média e desvio padrão
                print(f"\nRESUMO FINAL PARA DATASET {dataset_name} ({missing_ratio*100}% Missing):")
                try:
                    metric = self.config['classifier']['metric']
                    for imp_name, scores in fold_results.items():
                        if scores:
                            mean_score = np.mean(scores)
                            std_score = np.std(scores)
                            print(f"  {imp_name.upper()}: Mean {metric} = {mean_score:.4f} (+/- {std_score:.4f})")
                except Exception as e:
                    print(f"Erro ao gerar resumo: {e}")
        
        # Salvar todos os resultados consolidados
        if self.all_results:
            df_all = pd.DataFrame(self.all_results)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            all_results_path = self.results_dir / f"all_optimization_results_{timestamp}.csv"
            df_all.to_csv(all_results_path, index=False)
            print(f"\n{'='*70}")
            print(f"Todos os resultados salvos em: {all_results_path}")
            print(f"{'='*70}")
            
            # Resumo
            print("\nRESUMO DA OTIMIZAÇÃO (Fitness):")
            print(df_all.groupby(['imputer', 'dataset', 'missing_ratio'])['fitness'].agg(['mean', 'max', 'count']))
            
            if 'test_score' in df_all.columns:
                print("\nRESUMO DA OTIMIZAÇÃO (Test Score):")
                print(df_all.groupby(['imputer', 'dataset', 'missing_ratio'])['test_score'].agg(['mean', 'max', 'count']))
            
            # Chamar análise automática se disponível
            try:
                from analysis.analyze_optuna_results import OptunaResultsAnalyzer
                print("\n" + "="*70)
                print("GERANDO ANÁLISE E VISUALIZAÇÕES...")
                print("="*70)
                analyzer = OptunaResultsAnalyzer(str(all_results_path))
                analyzer.analyze_all()
                print("\nAnálise completa!")
            except ImportError as e:
                print(f"\nWarning: Não foi possível importar analyze_optuna_results: {e}")
                print("Execute manualmente: python analysis/analyze_optuna_results.py <arquivo_csv>")


def main():
    """Função principal."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Otimização de imputadores com Optuna')
    parser.add_argument(
        '--config',
        type=str,
        default='config/optuna_config.yaml',
        help='Caminho para o arquivo de configuração'
    )
    
    args = parser.parse_args()
    
    # Executar otimização
    optimizer = OptunaImputer(args.config)
    optimizer.run()


if __name__ == '__main__':
    main()
