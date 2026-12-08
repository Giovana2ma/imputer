"""
GP-based imputer using multi-tree individuals (one tree per feature).
"""

import numpy as np
import random
import yaml
import logging
import json
import gzip
import copy
import time
import warnings
import torch
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any, Union

from deap import tools, base, gp, creator
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import cross_val_predict, cross_val_score, train_test_split
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_squared_error, f1_score
from joblib import Parallel, delayed

# Suppress ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)

from .primitives import setup_primitives
from .fitness import calculate_fitness
from .utils import setup_classifier, generate_imputer_outputs
from evaluation.metrics import rmse

logger = logging.getLogger(__name__)

class GPImputer:
    """
    Genetic Programming-based imputer with multi-tree individuals.
    Each individual contains N trees, one for each feature.
    """
    
    def __init__(self, config_path: Optional[str] = None, config: Optional[Dict] = None, original_dataset: Optional[np.ndarray] = None):
        """
        Initialize GP Imputer.
        
        Parameters
        ----------
        config_path : str, optional
            Path to GP configuration YAML file.
        config : dict, optional
            Configuration dictionary (overrides config_path).
        original_dataset : np.ndarray, optional
            The original dataset (without missing values) used for reference.
        """
        self.original_dataset = original_dataset
        if config is not None:
            self.config = config
        elif config_path is not None:
            with open(config_path, 'r') as f:
                self.config = yaml.safe_load(f)
        else:
            raise ValueError("Either config_path or config must be provided")
        
        # Load configuration parameters
        tree_config = self.config.get('tree', {})
        self.init_method_ = tree_config.get('init_method', 'half_and_half')
        self.init_depth_range_ = tree_config.get('init_depth_range', [2, 4])
        self.max_tree_depth_ = tree_config.get('max_depth', 6)

        evolution_config = self.config.get('evolution', {})
        self.selection_method_ = evolution_config.get('selection_method', 'tournament')
        self.epsilon_ = evolution_config.get('epsilon', 'auto')
        self.tournament_size_ = evolution_config.get('tournament_size', 5)
        self.vector_cx_prob_ = evolution_config.get('vector_crossover_probability', 0.5)
        self.feature_selection_prob_ = evolution_config.get('feature_selection_probability', 0.5)
        self.feature_mutation_prob_ = evolution_config.get('feature_mutation_probability', 0.15)
        self.crossover_rate_ = evolution_config.get('crossover_rate', 0.8)
        self.mutation_rate_ = evolution_config.get('mutation_rate', 0.15)
        
        fitness_config = self.config.get('fitness', {})
        self.fitness_metric_ = fitness_config.get('metric', 'rmse')
        self.parsimony_coefficient_ = fitness_config.get('parsimony_coefficient', 0.01)
        self.cv_folds_ = fitness_config.get('cv_folds', 5)

        pop_config = self.config.get('population', {})
        self.pop_size_ = pop_config.get('size', 300)
        self.n_generations_ = pop_config.get('generations', 50)
        self.elitism_size_ = pop_config.get('elitism_size', 10)

        self.seed_ = self.config.get('seed', 42)
        self.results_dir_ = self.config.get('results_dir', 'results/gp_history')
        
        # Augmentation config
        aug_config = self.config.get('augmentation', {})
        self.aug_enabled_ = aug_config.get('enabled', False)
        self.aug_factor_ = aug_config.get('factor', 0)
        self.aug_noise_std_ = aug_config.get('noise_std', 0.05)

        # Execution parameters
        self.n_jobs_ = self.config.get('n_jobs', -1)
        self.device_ = self.config.get('device', 'cpu')

        self.pset = None
        self.toolbox = None
        self.best_individual_ = None
        self.best_fitness_ = None
        self.logbook_ = None
        self.base_imputers_ = {}
        self.imputer_outputs_ = {}
        self.n_features_ = None
        self.evolution_history_ = []
        self.history_file_ = None
        self.classifier_ = None
        self.y_target_ = None
        self.missing_mask_ = None
        self.X_eval_ = None
        self.y_true_eval_ = None
        self._eval_cache = {}

    def fit(self, X: np.ndarray, base_imputers: Dict[str, Any], imputer_outputs: Optional[Dict[str, np.ndarray]] = None, y_true: Optional[np.ndarray] = None,
           classifier: Any = None, y_target: Optional[np.ndarray] = None) -> 'GPImputer':
        """
        Evolve GP programs to combine base imputers.
        
        Parameters
        ----------
        X : np.ndarray
            Data with missing values.
        base_imputers : Dict
            Dictionary of fitted base imputers.
        imputer_outputs : Dict, optional
            Pre-computed outputs from base imputers.
        y_true : np.ndarray, optional
            True values for masked positions.
        classifier : sklearn classifier, optional
            Classifier for f1_classifier fitness metric.
        y_target : np.ndarray, optional
            Target labels for classification task.
            
        Returns
        -------
        self
        """
        self.base_imputers_ = base_imputers
        self.y_target_full_ = y_target # Store full target
        self.n_features_ = X.shape[1]
        self.X_full_ = X # Store full X
        self.y_true_full_ = y_true # Store full y_true
        
        # Initialize evaluation sets (will be updated by _update_train_val_split)
        self.X_eval_ = X
        self.y_true_eval_ = y_true
        self.y_target_ = y_target
        self.missing_mask_ = np.isnan(X) # This will be for X_eval_
        
        self.classifier_ = setup_classifier(self.config, classifier, self.y_target_full_) # Classifier might need full target for setup? Or just classes.
        
        if imputer_outputs is not None:
            self.imputer_outputs_full_ = imputer_outputs
        else:
            self.imputer_outputs_full_ = generate_imputer_outputs(self.base_imputers_, X)

        # Pre-load imputer outputs to GPU (Full dataset)
        self.imputer_outputs_gpu_full_ = None
        if self.device_ == 'cuda' and torch.cuda.is_available():
            try:
                logger.info("Moving full imputer outputs to GPU...")
                self.imputer_outputs_gpu_full_ = {}
                for k, v in self.imputer_outputs_full_.items():
                    # Move entire array to GPU once
                    if isinstance(v, np.ndarray):
                        self.imputer_outputs_gpu_full_[k] = torch.tensor(v, device=self.device_, dtype=torch.float32)
                    elif isinstance(v, torch.Tensor):
                        self.imputer_outputs_gpu_full_[k] = v.to(self.device_)
                    else:
                        logger.warning(f"Warning: imputer output {k} is not array/tensor")
            except Exception as e:
                logger.error(f"Failed to move data to GPU: {e}")
                self.imputer_outputs_gpu_full_ = None
        
        # Determine split size
        self.val_size_ = self.config.get('evolution', {}).get('val_size', 0.2)
        
        # Initial split
        self._update_train_val_split()

        # Setup primitives and toolbox (using train set imputer outputs structure)
        self.pset = setup_primitives(self.config, self.imputer_outputs_) # self.imputer_outputs_ is now train set
        self._create_multitree_toolbox()
        
        logger.info(f"Evolving multi-tree GP ({self.n_features_} trees per individual)...")
        self._evolve()
        
        return self

    def _update_train_val_split(self) -> None:
        """Shuffle and split data into training and validation sets."""
        n_samples = self.X_full_.shape[0]
        indices = np.arange(n_samples)
        np.random.shuffle(indices)
        
        # User requested to adjust parameters according to validation set,
        # which effectively means using the validation split for fitness evaluation.
        # This implies using validation set as the 'training' set for the evolutionary process.
        
        split_idx = int(n_samples * (1 - self.val_size_))
        train_idx = indices[:split_idx]
        val_idx = indices[split_idx:]
        
        # Swapping roles (FIXED: Standard behavior is to train on larger set): 
        # Evolution (fitness calc) will happen on Training set (train_idx).
        # Monitoring (val score) will happen on Validation set (val_idx).
        evolution_idx = train_idx
        validation_idx = val_idx

        # Update Training Data (used for evolution)
        self.X_eval_ = self.X_full_[evolution_idx]
        self.missing_mask_ = np.isnan(self.X_eval_)
        
        if self.original_dataset is not None:
            self.original_dataset_eval_ = self.original_dataset[evolution_idx]
            self.y_true_eval_ = self.original_dataset_eval_[self.missing_mask_]
        else:
            self.original_dataset_eval_ = None
            self.y_true_eval_ = None

        self.y_target_ = self.y_target_full_[evolution_idx] if self.y_target_full_ is not None else None
        
        self.imputer_outputs_ = {
            k: v[evolution_idx] for k, v in self.imputer_outputs_full_.items()
        }
        
        if self.imputer_outputs_gpu_full_ is not None:
             self.imputer_outputs_gpu_ = {
                k: v[evolution_idx] for k, v in self.imputer_outputs_gpu_full_.items()
            }
        else:
             self.imputer_outputs_gpu_ = None

        # Update Validation Data (used for logging/monitoring)
        self.X_val_ = self.X_full_[validation_idx]
        self.y_target_val_ = self.y_target_full_[validation_idx] if self.y_target_full_ is not None else None
        
        if self.original_dataset is not None:
             X_val_complete = self.original_dataset[validation_idx]
             missing_mask_val = np.isnan(self.X_val_)
             self.y_true_val_ = X_val_complete[missing_mask_val]
        else:
             self.y_true_val_ = None
        
        self.imputer_outputs_val_ = {
            k: v[validation_idx] for k, v in self.imputer_outputs_full_.items()
        }
        
        if self.imputer_outputs_gpu_full_ is not None:
             self.imputer_outputs_gpu_val_ = {
                k: v[validation_idx] for k, v in self.imputer_outputs_gpu_full_.items()
            }
        else:
             self.imputer_outputs_gpu_val_ = None
            
        # Apply Data Augmentation to Evolution Set
        # if self.aug_enabled_:
        #     self._augment_data()

        logger.info(f"Data split updated: Evolution (Val subset)={len(evolution_idx)} (Augmented={self.X_eval_.shape[0]}), Monitoring (Train subset)={len(validation_idx)}")

    def _augment_data(self) -> None:
        """Augment evolution data with noisy copies."""
        if not self.aug_enabled_:
            return

        n_samples = self.X_eval_.shape[0]
        min_target_rows = 5000
        current_factor = self.aug_factor_

        # Dynamic augmentation: ensure at least min_target_rows for small datasets
        if n_samples < min_target_rows:
            needed_factor = int(np.ceil((min_target_rows - n_samples) / n_samples))
            current_factor = max(current_factor, needed_factor)
        
        if current_factor <= 0:
            return

        logger.info(f"Augmenting data (n={n_samples}) with factor {current_factor} (target min {min_target_rows}) and noise {self.aug_noise_std_}...")
        
        # 1. Augment X_eval_
        X_copies = [self.X_eval_] * current_factor
        self.X_eval_ = np.concatenate([self.X_eval_] + X_copies, axis=0)
        
        # 2. Augment y_target_
        if self.y_target_ is not None:
             y_copies = [self.y_target_] * current_factor
             self.y_target_ = np.concatenate([self.y_target_] + y_copies, axis=0)

        # 3. Augment original_dataset_eval_
        if self.original_dataset_eval_ is not None:
             orig_copies = [self.original_dataset_eval_] * current_factor
             self.original_dataset_eval_ = np.concatenate([self.original_dataset_eval_] + orig_copies, axis=0)

        # 4. Augment imputer_outputs_ (Inputs) & Add Noise
        for key, Data in self.imputer_outputs_.items():
             # Data is (N, Features)
             # Create copies with noise
             copies = []
             for _ in range(current_factor):
                 noise = np.random.normal(0, self.aug_noise_std_, Data.shape)
                 copies.append(Data + noise)
             
             augmented_data = np.concatenate([Data] + copies, axis=0)
             self.imputer_outputs_[key] = augmented_data

        # 5. Re-calculate derived structures
        self.missing_mask_ = np.isnan(self.X_eval_)
        
        if self.original_dataset_eval_ is not None:
            self.y_true_eval_ = self.original_dataset_eval_[self.missing_mask_]
            
        # 6. Update GPU buffers
        if self.device_ == 'cuda' and torch.cuda.is_available():
             self.imputer_outputs_gpu_ = {}
             for k, v in self.imputer_outputs_.items():
                 # Re-creating tensors on GPU
                 self.imputer_outputs_gpu_[k] = torch.tensor(v, device=self.device_, dtype=torch.float32)

    def transform(self, X: np.ndarray, imputer_outputs: Optional[Dict[str, np.ndarray]] = None) -> np.ndarray:
        """
        Impute missing values using evolved multi-tree GP program.
        
        Parameters
        ----------
        X : np.ndarray
            Data with missing values.
        imputer_outputs : Dict, optional
            Pre-computed outputs from base imputers.
            
        Returns
        -------
        np.ndarray
            Imputed data.
        """
        if self.best_individual_ is None:
            raise ValueError("GPImputer must be fitted before transform")
        
        result = np.zeros_like(X, dtype=float)
        
        for feature_idx, tree in enumerate(self.best_individual_):
            func = self.toolbox.compile(expr=tree)
            # Use keys from pset arguments to ensure order and existence
            imputer_args = [imputer_outputs[name][:, feature_idx] 
                           for name in self.pset.arguments]
            
            feature_prediction = func(*imputer_args)
            
            # Handle torch tensors (from GPU-accelerated operators)
            if isinstance(feature_prediction, torch.Tensor):
                feature_prediction = feature_prediction.detach().cpu().numpy()
            
            if not isinstance(feature_prediction, np.ndarray):
                feature_prediction = np.full(X.shape[0], feature_prediction)
            
            result[:, feature_idx] = feature_prediction

        # Restore original observed values
        mask = ~np.isnan(X)
        result[mask] = X[mask]
        
        return result

    def fit_transform(self, X: np.ndarray, base_imputers: Dict, y_true: np.ndarray = None,
                     classifier=None, y_target=None) -> np.ndarray:
        """Fit and transform in one step."""
        return self.fit(X, base_imputers, y_true, classifier, y_target).transform(X)

    def _create_multitree_toolbox(self) -> None:
        """Create DEAP toolbox for multi-tree individuals."""
        if not hasattr(creator, "FitnessMin"):
            creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
        
        if hasattr(creator, "MultiTreeIndividual"):
            del creator.MultiTreeIndividual
        creator.create("MultiTreeIndividual", list, fitness=creator.FitnessMin)
        
        self.toolbox = base.Toolbox()
        
        init_method = self.init_method_
        min_depth, max_depth = self.init_depth_range_
        
        if init_method == 'half_and_half':
            self.toolbox.register("expr", gp.genHalfAndHalf, pset=self.pset, min_=min_depth, max_=max_depth)
        elif init_method == 'full':
            self.toolbox.register("expr", gp.genFull, pset=self.pset, min_=min_depth, max_=max_depth)
        else:
            self.toolbox.register("expr", gp.genGrow, pset=self.pset, min_=min_depth, max_=max_depth)
        
        self.toolbox.register("tree", tools.initIterate, gp.PrimitiveTree, self.toolbox.expr)
        
        def create_multitree_individual():
            trees = [self.toolbox.tree() for _ in range(self.n_features_)]
            return creator.MultiTreeIndividual(trees)
        
        self.toolbox.register("individual", create_multitree_individual)
        self.toolbox.register("population", tools.initRepeat, list, self.toolbox.individual)
        self.toolbox.register("compile", gp.compile, pset=self.pset)
        
        self._register_evolutionary_operators()

    def _register_evolutionary_operators(self) -> None:
        """Register selection, crossover, and mutation operators."""
        selection_method = self.selection_method_
        
        if selection_method == 'epsilon_lexicase':
            epsilon = self.epsilon_
            self.toolbox.register("select", self._epsilon_lexicase_selection, epsilon=epsilon)
        elif selection_method == 'lexicase':
            self.toolbox.register("select", tools.selRandom) # Placeholder
        else:
            tournament_size = self.tournament_size_
            self.toolbox.register("select", tools.selTournament, tournsize=tournament_size)
        
        self.toolbox.register("mate", self._multitree_crossover)
        self.toolbox.register("mutate", self._multitree_mutation)
        
        max_tree_depth = self.max_tree_depth_
        
        def check_height(individual):
            return max(tree.height for tree in individual)
        
        self.toolbox.decorate("mate", gp.staticLimit(key=check_height, max_value=max_tree_depth))
        self.toolbox.decorate("mutate", gp.staticLimit(key=check_height, max_value=max_tree_depth))

    def _multitree_crossover(self, ind1, ind2):
        """Crossover for multi-tree individuals."""
        vector_cx_prob = self.vector_cx_prob_
        
        if np.random.random() < vector_cx_prob:
            crossover_point = np.random.randint(1, self.n_features_)
            ind1[crossover_point:], ind2[crossover_point:] = ind2[crossover_point:].copy(), ind1[crossover_point:].copy()
        else:
            feature_idx = np.random.randint(0, self.n_features_)
            ind1[feature_idx], ind2[feature_idx] =  gp.cxOnePoint(ind1[feature_idx], ind2[feature_idx])
        
        return ind1, ind2

    def _multitree_mutation(self, individual):
        """Mutation for multi-tree individuals."""
        feature_selection_prob = self.feature_selection_prob_
        feature_mutation_prob = self.feature_mutation_prob_
        
        # Check if we should use error-guided mutation
        # Only for qualitative metrics (not classifier f1)
        metric = self.fitness_metric_
        
        use_error_guided = False
        probs = None
        
        if metric != 'f1_classifier' and hasattr(individual, 'feature_errors') and individual.feature_errors is not None:
             errors = np.array(individual.feature_errors)
             total_error = np.sum(errors)
             if total_error > 0:
                 # Normalize errors to get weights
                 # High error -> Higher weight
                 probs = errors / total_error
                 use_error_guided = True

        for feature_idx in range(self.n_features_):
            # Calculate mutation probability for this feature
            p_mut_feature = feature_selection_prob
            
            if use_error_guided:
                # Scale probability based on feature error relative to average
                # If feature has higher than average error, increase prob
                # Weight = error_i / (total_error / n_features) = (error_i * n_features) / total_error
                # p_mut = feature_selection_prob * weight
                weight = probs[feature_idx] * self.n_features_
                p_mut_feature = min(feature_selection_prob * weight, 1.0)
            
            if np.random.random() < p_mut_feature:
                if np.random.random() < feature_mutation_prob:
                    individual[feature_idx], = gp.mutUniform(
                        individual[feature_idx], 
                        expr=self.toolbox.expr,
                        pset=self.pset
                    )
        return individual,

    def _evolve(self) -> None:
        """Run genetic programming evolution."""
        pop_size = self.pop_size_
        n_generations = self.n_generations_
        elitism_size = self.elitism_size_
        
        cxpb = self.crossover_rate_
        mutpb = self.mutation_rate_
        
        seed = self.seed_
        random.seed(seed)
        np.random.seed(seed)
        
        logger.info(f"Creating initial population of {pop_size} individuals...")
        population = self.toolbox.population(n=pop_size)
        
        # Inject baseline individuals (one individual purely exploiting each baseline imputer)
        if self.pset and self.pset.arguments:
            logger.info("Injecting baseline individuals into initial population...")
            baseline_count = 0
            for i, arg_name in enumerate(self.pset.arguments):
                if i >= len(population):
                    break
                
                # Retrieve the terminal symbol for this argument
                if arg_name in self.pset.mapping:
                    terminal = self.pset.mapping[arg_name]
                    
                    # Create an individual where EVERY tree uses ONLY this baseline imputer
                    # This creates an individual that effectively acts as the baseline imputer
                    trees = [gp.PrimitiveTree([terminal]) for _ in range(self.n_features_)]
                    ind = creator.MultiTreeIndividual(trees)
                    
                    # Replace random individual in population
                    population[i] = ind
                    baseline_count += 1
            
            logger.info(f"Injected {baseline_count} baseline individuals.")
        
        self._eval_cache = {}
        
        # Evaluate initial population
        self._evaluate_population(population)
        
        stats = tools.Statistics(lambda ind: ind.fitness.values)
        stats.register("avg", np.mean)
        stats.register("std", np.std)
        stats.register("min", np.min)
        stats.register("max", np.max)
        
        self.logbook_ = tools.Logbook()
        self.logbook_.header = ['gen', 'nevals'] + stats.fields + ['val_score']
        
        logger.info("Starting evolution...")
        for gen in range(n_generations):
            t_gen_start = time.time()
            
            # Reshuffle train/val split every 10 generations
            if gen > 0 and gen % 10 == 0:
                logger.info(f"Generation {gen}: Reshuffling train/validation split...")
                print(f"[{gen}] Reshuffling train/validation split...")
                self._update_train_val_split()
                
                # Invalidate fitness and cache
                self._eval_cache = {}
                for ind in population:
                    if hasattr(ind, 'fitness') and ind.fitness.valid:
                        del ind.fitness.values
                    # Also clear sample_errors to avoid shape mismatch if evaluation fails
                    if hasattr(ind, 'sample_errors'):
                         delattr(ind, 'sample_errors')
                
                # Re-evaluate current population on new split before selection
                logger.info("Re-evaluating population on new split...")
                self._evaluate_population(population)

            # --- SELECTION & CLONING ---
            t_select_start = time.time()
            logger.info("Starting selection...")
            print(f"[{gen}] Starting Selection...")
            offspring = self.toolbox.select(population, len(population) - elitism_size)
            offspring = [self.toolbox.clone(ind) for ind in offspring]
            t_select = time.time() - t_select_start
            logger.info(f"Selection finished. Duration: {t_select:.4f}s")
            print(f"[{gen}] Selection finished. Duration: {t_select:.4f}s")
            
            # --- CROSSOVER ---
            t_cx_start = time.time()
            print(f"[{gen}] Starting Crossover...")
            n_cx = 0
            for i in range(1, len(offspring), 2):
                if np.random.random() < cxpb and i < len(offspring):
                    offspring[i-1], offspring[i] = self.toolbox.mate(offspring[i-1], offspring[i])
                    del offspring[i-1].fitness.values
                    del offspring[i].fitness.values
                    # Invalidate cached keys after modification
                    # Since structure changed, old key is invalid
                    # We will re-calculate key in _evaluate_population
                    if hasattr(offspring[i-1], 'ind_key'):
                        delattr(offspring[i-1], 'ind_key')
                    if hasattr(offspring[i], 'ind_key'):
                        delattr(offspring[i], 'ind_key')
                    n_cx += 1
            t_cx = time.time() - t_cx_start
            print(f"[{gen}] Crossover finished (n={n_cx}). Duration: {t_cx:.4f}s")
            
            # --- MUTATION ---
            t_mut_start = time.time()
            print(f"[{gen}] Starting Mutation...")
            n_mut = 0
            for i in range(len(offspring)):
                if np.random.random() < mutpb:
                    offspring[i], = self.toolbox.mutate(offspring[i])
                    del offspring[i].fitness.values
                    # Invalidate cached keys after modification
                    if hasattr(offspring[i], 'ind_key'):
                        delattr(offspring[i], 'ind_key')
                    n_mut += 1
            t_mut = time.time() - t_mut_start
            print(f"[{gen}] Mutation finished (n={n_mut}). Duration: {t_mut:.4f}s")
            
            # --- EVALUATION ---
            t_eval_start = time.time()
            print(f"[{gen}] Starting Evaluation...")
            invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
            self._evaluate_population(invalid_ind)
            t_eval = time.time() - t_eval_start
            print(f"[{gen}] Evaluation finished (n={len(invalid_ind)}). Duration: {t_eval:.4f}s")

            # --- ELITISM ---
            t_elite_start = time.time()
            print(f"[{gen}] Starting Elitism...")
            elite = tools.selBest(population, elitism_size)
            population[:] = offspring + elite
            t_elite = time.time() - t_elite_start
            print(f"[{gen}] Elitism finished. Duration: {t_elite:.4f}s")
            
            # --- STATISTICS ---
            t_stats_start = time.time()
            print(f"[{gen}] Calculating Statistics...")
            record = stats.compile(population)
            
            # Validation Score for Best Individual
            best_ind = tools.selBest(population, 1)[0]
            val_score = self._evaluate_validation(best_ind)
            record['val_score'] = val_score
            
            self.logbook_.record(gen=gen, nevals=len(invalid_ind), **record)
            self._save_generation_history(gen, population)
            t_stats = time.time() - t_stats_start
            print(f"[{gen}] Statistics finished. Duration: {t_stats:.4f}s")
            
            best_fitness = record['min']
            msg = f"Gen {gen}: Best Fitness = {best_fitness:.6f}"
            
            if 'val_score' in record:
                msg += f" | Val Score = {record['val_score']:.6f}"
            
            # --- RMSE Calculation (Updated: remove parsimony from fitness) ---
            t_rmse_start = time.time()
            if self.y_true_eval_ is not None or self.y_target_ is not None:
                try:
                    best_ind_gen = tools.selBest(population, 1)[0]
                    # Since best_fitness includes parsimony penalty: fitness = metric + parsimony * size
                    # To get raw metric: metric = fitness - parsimony * size
                    total_size = sum(len(tree) for tree in best_ind_gen)
                    raw_metric = best_fitness
                    if hasattr(self, 'parsimony_coefficient_'):
                         raw_metric = best_fitness - (self.parsimony_coefficient_ * total_size)
                    
                    msg += f" | Raw Metric (w/o Parsimony) = {raw_metric:.6f}"
                    
                    # if self.y_true_eval_ is not None:
                    #     # Extra check: calculate RMSE explicitly if possible
                    #     try:
                    #         # Re-build best individual mask
                    #         X_imp_best = self._build_X_imputed(best_ind_gen)
                    #         if X_imp_best is not None:
                    #             y_pred_best = X_imp_best[self.missing_mask_]
                    #             # Use y_true_eval_ which corresponds to the training set (X_eval_)
                    #             y_true_best = self.y_true_eval_[self.missing_mask_]
                    #             current_rmse = rmse(y_true_best, y_pred_best)
                    #             msg += f" | Real RMSE (Train) = {current_rmse:.6f}"
                    #     except Exception as e_rmse:
                    #         # logger.warning(f"Failed calculating Real RMSE: {e_rmse}")
                    #         pass

                except Exception as e:
                     logger.warning(f"Failed calculating Raw Metric: {e}")
            t_rmse = time.time() - t_rmse_start

            print(msg)
            t_gen_total = time.time() - t_gen_start
            
            # print(f"Gen {gen} Timing:")
            # print(f"  Selection: {t_select*1000:.2f}ms")
            # print(f"  Crossover: {t_cx*1000:.2f}ms (n={n_cx})")
            # print(f"  Mutation:  {t_mut*1000:.2f}ms (n={n_mut})")
            # print(f"  Evaluate:  {t_eval*1000:.2f}ms (n={len(invalid_ind)})")
            # print(f"  Elitism:   {t_elite*1000:.2f}ms")
            # print(f"  Stats:     {t_stats*1000:.2f}ms")
            # print(f"  Calc RMSE: {t_rmse*1000:.2f}ms")
            # print(f"  TOTAL:     {t_gen_total:.4f}s")
            # print("-" * 50)
            
            logger.info(msg)
            # print(f"  Evaluate:  {t_eval*1000:.2f}ms (n={len(invalid_ind)})")
            # print(f"  Elitism:   {t_elite*1000:.2f}ms")
            # print(f"  Stats:     {t_stats*1000:.2f}ms")
            # print(f"  Calc RMSE: {t_rmse*1000:.2f}ms")
            # print(f"  TOTAL:     {t_gen_total:.4f}s")
            # print("-" * 50)
            
            logger.info(msg)
            # print(msg)
            # print(f"Gen {gen} total time: {time.time() - t_gen_start:.2f}s | Evo Ops: {t_evo_duration:.2f}s | Eval Loop: {t_eval_duration:.2f}s")
            # print("-" * 50)
        
        self.best_individual_ = tools.selBest(population, 1)[0]
        self.best_fitness_ = self.best_individual_.fitness.values[0]
        self._save_evolution_history()

    def _evaluate_validation(self, individual):
        """Evaluate individual on validation set."""
        try:
            # Compile individual
            func_list = [gp.compile(expr=tree, pset=self.pset) for tree in individual]
            
            # Build matrix
            X_imputed_val = GPImputer._build_matrix_from_compiled(
                func_list, 
                self.pset, 
                self.imputer_outputs_val_, 
                self.imputer_outputs_gpu_val_, 
                self.X_val_, 
                self.device_
            )
            
            if X_imputed_val is None:
                return float('inf')
    
            # Calculate metric
            if self.fitness_metric_ == 'f1_classifier' and self.y_target_val_ is not None:
                 if np.any(np.isnan(X_imputed_val)) or np.any(np.isinf(X_imputed_val)):
                     return 0.0
                 try:
                     # Using train/test split instead of CV for speed
                     X_train, X_test, y_train, y_test = train_test_split(
                        X_imputed_val, self.y_target_val_, test_size=0.3, stratify=self.y_target_val_, random_state=42
                     )
                     
                     # Clone to avoid fitting the original instance
                     clf = clone(self.classifier_)
                     clf.fit(X_train, y_train)
                     y_pred = clf.predict(X_test)
                     return f1_score(y_test, y_pred, average='weighted')
                     
                 except Exception as e:
                     logger.warning(f"Validation F1 calculation failed: {e}")
                     return 0.0

            missing_mask_val = np.isnan(self.X_val_)
            
            if self.y_true_val_ is not None:
                 # Calculate RMSE
                 # Filter only missing values for evaluation
                 y_true_masked = self.y_true_val_
                 y_pred_masked = X_imputed_val[missing_mask_val]
                 val_score = rmse(y_true_masked, y_pred_masked)
                 return val_score
            else:
                 return float('nan')
        except Exception as e:
            logger.error(f"Validation evaluation failed: {e}")
            return float('inf')

    def _evaluate_population(self, population: List[Any]) -> None:
        """Evaluate a list of individuals in parallel."""
        self._eval_timers = {'build': 0.0, 'fitness': 0.0, 'count': 0}
        
        # Identify individuals that need evaluation (not in cache)
        to_evaluate = []
        cached_indices = []
        
        for i, ind in enumerate(population):
            # Calculate key once and store it
            if not hasattr(ind, 'ind_key') or ind.ind_key is None:
                ind.ind_key = tuple(str(tree) for tree in ind)
            
            ind_key = ind.ind_key
            
            if ind_key in self._eval_cache and 'fitness' in self._eval_cache[ind_key]:
                ind.fitness.values = self._eval_cache[ind_key]['fitness']
                if 'feature_errors' in self._eval_cache[ind_key]:
                    ind.feature_errors = self._eval_cache[ind_key]['feature_errors']
                if 'sample_errors' in self._eval_cache[ind_key]:
                    ind.sample_errors = self._eval_cache[ind_key]['sample_errors']
                cached_indices.append(i)
            else:
                to_evaluate.append(ind)
        
        if not to_evaluate:
            return

        # Prepare fitness params
        fitness_params = {
            'metric': self.fitness_metric_,
            'parsimony_coefficient': self.parsimony_coefficient_,
            'cv_folds': self.cv_folds_
        }

        # 1. Parallel Compilation
        logger.info("Starting parallel compilation...")
        print("Starting parallel compilation...")
        t_comp_start = time.time()
        
        # We need to compile only trees for individuals in to_evaluate
        compiled_individuals = Parallel(n_jobs=self.n_jobs_)(
            delayed(GPImputer._compile_worker)(ind, self.pset) 
            for ind in to_evaluate
        )
        
        t_comp = time.time() - t_comp_start
        logger.info(f"Parallel compilation of {len(to_evaluate)} individuals took {t_comp:.2f}s")
        print(f"Parallel compilation of {len(to_evaluate)} individuals took {t_comp:.2f}s")
        
        # 2. Sequential Execution (possibly on GPU)
        logger.info(f"Starting sequential execution on {self.device_}...")
        print(f"Starting sequential execution on {self.device_}...")
        t_seq_start = time.time()
        
        X_imputed_list = []
        X_imputed_val_list = []  # To store validation imputation
        
        # Only populate X_imputed_val_list if metric requires it
        need_val = (self.fitness_metric_ == 'f1_classifier')

        for ind, compiled_funcs in zip(to_evaluate, compiled_individuals):
            t0 = time.time()
            # Build Train Matrix
            X_imputed = GPImputer._build_matrix_from_compiled(
                compiled_funcs, self.pset, self.imputer_outputs_, 
                self.imputer_outputs_gpu_, self.X_eval_, device=self.device_
            )
            X_imputed_list.append(X_imputed)
            
            # Build Val Matrix (if needed)
            if need_val:
                # Assuming X_val_ is Validation Set
                # We need imputer_outputs_val_ (CPU) or imputer_outputs_gpu_val_ (GPU)
                
                # Check if we have GPU outputs for val
                outputs_val_gpu = self.imputer_outputs_gpu_val_ if hasattr(self, 'imputer_outputs_gpu_val_') else None
                outputs_val = self.imputer_outputs_val_
                
                start_val = time.time()
                X_imputed_val = GPImputer._build_matrix_from_compiled(
                     compiled_funcs, self.pset, outputs_val, 
                     outputs_val_gpu, self.X_val_, device=self.device_
                )
                X_imputed_val_list.append(X_imputed_val)
                # Count val build time into total build time? Or separate? 
                # For now add to build time
                self._eval_timers['build'] += time.time() - start_val
            else:
                X_imputed_val_list.append(None)

            self._eval_timers['build'] += time.time() - t0

        t_seq = time.time() - t_seq_start
        print(f"Sequential execution (GPU/Inference) of {len(to_evaluate)} individuals took {t_seq:.2f}s")
        logger.info(f"Sequential execution (GPU/Inference) of {len(to_evaluate)} individuals took {t_seq:.2f}s")

        # 3. Parallel Fitness Calculation (CPU)
        logger.info(f"Starting parallel fitness calculation...")
        print(f"Starting parallel fitness calculation...")
        t_fit_start = time.time()
        
        # We need validation targets if using validation set
        y_val_target = self.y_target_val_ if need_val else None
        fitness_results = Parallel(n_jobs=-1)(
            delayed(GPImputer._calculate_fitness_static)(
                X_imp, [len(tree) for tree in ind], fitness_params, 
                self.classifier_, self.y_target_, 
                self.missing_mask_, self.y_true_eval_, self.original_dataset_eval_,
                X_imp_val, y_val_target # Pass Val data
            ) for X_imp, X_imp_val, ind in zip(X_imputed_list, X_imputed_val_list, to_evaluate)
        )

        t_fit = time.time() - t_fit_start
        print(f"Parallel fitness calculation of {len(to_evaluate)} individuals took {t_fit:.2f}s")
        logger.info(f"Parallel fitness calculation of {len(to_evaluate)} individuals took {t_fit:.2f}s")

        # 4. Update Individuals
        for i, (ind, res) in enumerate(zip(to_evaluate, fitness_results)):
            fit, feature_errors, sample_errors, y_pred_class = res
            ind_key = ind.ind_key # Already guaranteed to exist

            ind.fitness.values = fit
            if feature_errors is not None:
                ind.feature_errors = feature_errors
            if sample_errors is not None:
                ind.sample_errors = sample_errors
            
            if ind_key is not None:
                self._eval_cache.setdefault(ind_key, {})['fitness'] = fit
                # Optionally cache X_imputed (Warning: Memory usage)
                # If memory is an issue, comment this out
                # if X_imputed_list[i] is not None:
                #      self._eval_cache[ind_key]['X_imputed'] = X_imputed_list[i]

                if y_pred_class is not None:
                    self._eval_cache[ind_key]['y_pred'] = y_pred_class
                if feature_errors is not None:
                    self._eval_cache[ind_key]['feature_errors'] = feature_errors
                if sample_errors is not None:
                    self._eval_cache[ind_key]['sample_errors'] = sample_errors
            
            # Help GC
            X_imputed_list[i] = None
            
            self._eval_timers['fitness'] += (t_fit / len(to_evaluate) if len(to_evaluate) > 0 else 0) # Approx
            self._eval_timers['count'] += 1

        if self._eval_timers['count'] > 0:
            avg_build = self._eval_timers['build'] / self._eval_timers['count'] * 1000
            # avg_fitness here is average of the parallel block per individual approx
            avg_fitness = t_fit / self._eval_timers['count'] * 1000 
            print(f"Eval stats (count={self._eval_timers['count']}): Avg Build={avg_build:.2f}ms, Avg Fitness (Parallel)={avg_fitness:.2f}ms")
            logger.info(f"Eval stats (count={self._eval_timers['count']}): Avg Build={avg_build:.2f}ms, Avg Fitness (Parallel)={avg_fitness:.2f}ms")
            # print(f"Eval stats (count={self._eval_timers['count']}): "
            #       f"Avg Build={self._eval_timers['build']/self._eval_timers['count']*1000:.2f}ms (Total={self._eval_timers['build']:.2f}s), "
            #       f"Avg Fitness={self._eval_timers['fitness']/self._eval_timers['count']*1000:.2f}ms (Total={self._eval_timers['fitness']:.2f}s)")

    @staticmethod
    def _compile_worker(individual: Any, pset: gp.PrimitiveSet) -> List[Any]:
        """Compile individual's trees into functions."""
        return [gp.compile(expr=tree, pset=pset) for tree in individual]

    @staticmethod
    def _build_matrix_from_compiled(compiled_funcs: List[Any], pset: gp.PrimitiveSet, imputer_outputs: Dict[str, np.ndarray], imputer_outputs_gpu: Dict[str, Any], X_eval: np.ndarray, device: str = 'cpu') -> Optional[np.ndarray]:
        """Build imputed matrix using pre-compiled functions."""
        try:
            n_samples, n_features = X_eval.shape
            
            # Optimized Path for GPU
            if device == 'cuda' and imputer_outputs_gpu is not None:
                # Accumulate results on GPU
                X_imputed_tensor = torch.zeros((n_samples, n_features), device=device, dtype=torch.float32)
                
                for feature_idx, func in enumerate(compiled_funcs):
                    if func is None:
                        continue
                    
                    # Arguments are already on GPU
                    imputer_args_tensors = [
                        imputer_outputs_gpu[name][:, feature_idx]
                        for name in pset.arguments
                    ]
                    
                    # Execute on GPU
                    prediction = func(*imputer_args_tensors)
                    
                    # Handle Scalar / 0-dim Tensor
                    if isinstance(prediction, torch.Tensor):
                        if prediction.ndim == 0:
                            prediction = prediction.expand(n_samples)
                    else:
                        # Python scalar
                        prediction = torch.tensor(prediction, device=device, dtype=torch.float32).expand(n_samples)
                        
                    X_imputed_tensor[:, feature_idx] = prediction
                
                # Move to CPU once
                X_imputed = X_imputed_tensor.cpu().numpy()
                
            else:
                # Standard Path (CPU or fallback)
                X_imputed = np.zeros_like(X_eval, dtype=float)
                
                for feature_idx, func in enumerate(compiled_funcs):
                    if func is None:
                        continue
                    
                    # Prepare arguments
                    imputer_args = [
                        imputer_outputs[name][:, feature_idx] 
                        for name in pset.arguments
                    ]
                    
                    # Ensure tensors if needed (fallback if device passed but no gpu outputs)
                    imputer_args_tensors = []
                    for arg in imputer_args:
                        if not isinstance(arg, torch.Tensor):
                            imputer_args_tensors.append(torch.tensor(arg, device=device, dtype=torch.float32))
                        else:
                            imputer_args_tensors.append(arg.to(device))

                    # Execute
                    prediction_feature = func(*imputer_args_tensors)

                    # Convert to Numpy immediately
                    if hasattr(prediction_feature, 'cpu'):
                        prediction_feature = prediction_feature.detach().cpu().numpy()
                    elif hasattr(prediction_feature, 'numpy'):
                        prediction_feature = prediction_feature.numpy()
                    
                    if not isinstance(prediction_feature, np.ndarray):
                        prediction_feature = np.full(n_samples, prediction_feature)
                    
                    prediction_feature = np.asarray(prediction_feature).flatten()
                    
                    X_imputed[:, feature_idx] = prediction_feature
            
            # Restore original observed values (Masking on CPU)
            mask = ~np.isnan(X_eval)
            X_imputed[mask] = X_eval[mask]

            # Ensure final output is valid (sanitize NaNs/Infs)
            X_imputed = np.nan_to_num(X_imputed, nan=0.0, posinf=1e5, neginf=-1e5)

            return X_imputed
        except Exception as e:
            logger.error(f"Error building matrix: {e}")
            return None

    @staticmethod
    def _calculate_fitness_static(X_imputed, tree_sizes, fitness_params, classifier, y_target, missing_mask, y_true_eval, original_dataset, X_val=None, y_val=None):
        """Static method for parallel fitness calculation."""
        try:
            if X_imputed is None:
                 return (1e10,), None, None, None

            metric = fitness_params.get('metric', 'nrmse')
            parsimony = fitness_params.get('parsimony_coefficient', 0.01)
            cv_folds = fitness_params.get('cv_folds', 5)
            total_tree_size = sum(tree_sizes)
            
            y_pred_class = None
            feature_errors = None
            sample_errors = None
            
            if metric == 'f1_classifier':
                # Clone classifier inside worker to ensure thread safety
                clf = clone(classifier)
                try:
                    # Pass X_val and y_val to fitness calculation
                    fit, _ = calculate_fitness(
                        None, None, metric=metric, parsimony_penalty=parsimony,
                        tree_size=total_tree_size, classifier=clf,
                        X_complete=X_imputed, y_target=y_target, cv_folds=cv_folds,
                        X_val=X_val, y_val=y_val
                    )
                    
                    # Compute sample errors for Lexicase
                    try:
                        # For lexicase, we need sample errors on Training set
                        # Can we use validation? No, selection works on training fitness usually.
                        # But wait, we returned Validation Fitness as 'fit'.
                        # If we use Lexicase, we need vector fitness.
                        # For simple F1 optimization, we might not use Lexicase on F1.
                        # But if we do, we need predictions.
                        # If we use Train/Val split, sample errors on Train are useful if we overfit?
                        # Or maybe we skip sample errors if using Val fitness.
                        if y_target is not None:
                             # Just predict on Train (X_imputed)
                             # Since we trained on it, these are training errors.
                             clf.fit(X_imputed, y_target) # Already fitted inside calculate_fitness if X_val passed? No, calculate_fitness clones internally? No, we cloned here.
                             # Actually calculate_fitness fits the passed classifier instance if X_val is passed.
                             y_pred_class = clf.predict(X_imputed)
                             sample_errors = (y_pred_class != y_target).astype(float)
                    except Exception:
                        pass
                        
                except Exception:
                    fit = (1e10,)
            else:
                if original_dataset is not None:
                    y_true_part = original_dataset[missing_mask]
                    y_pred_part = X_imputed[missing_mask]
                    
                    fit, feature_errors = calculate_fitness(
                        y_true_part, y_pred_part, metric=metric,
                        parsimony_penalty=parsimony, tree_size=total_tree_size,
                        y_normalization=original_dataset,
                        X_complete=X_imputed,
                        missing_mask=missing_mask
                    )
                    
                    # Compute sample errors for Lexicase (Imputation)
                    if missing_mask is not None:
                         diff = (X_imputed - original_dataset) ** 2
                         diff_missing = diff * missing_mask
                         n_missing_per_row = np.sum(missing_mask, axis=1)
                         
                         sample_errors = np.zeros(X_imputed.shape[0])
                         mask_rows = n_missing_per_row > 0
                         # Avoid division by zero
                         sample_errors[mask_rows] = np.sum(diff_missing[mask_rows], axis=1) / n_missing_per_row[mask_rows]
                else:
                    fit, feature_errors = calculate_fitness(
                        original_dataset, X_imputed, metric=metric,
                        parsimony_penalty=parsimony, tree_size=total_tree_size
                    )
                        
            return fit, feature_errors, sample_errors, y_pred_class
            
        except Exception:
            return (1e10,), None, None, None

    def _evaluate_single_sequential(self, individual, compiled_funcs, pset, imputer_outputs, imputer_outputs_gpu, X_eval, fitness_params, classifier, y_target, missing_mask, y_true_eval, original_dataset, device='cpu'):
        """Deprecated: Logic using _evaluate_population pipeline."""
        pass

    @staticmethod
    def _build_matrix_static(individual: Any, pset: gp.PrimitiveSet, imputer_outputs: Dict[str, np.ndarray], imputer_outputs_gpu: Dict[str, Any], X_eval: np.ndarray, device: str = 'cpu') -> Optional[np.ndarray]:
        """Build imputed matrix (static method for worker reuse)."""
        try:
            X_imputed = np.zeros_like(X_eval, dtype=float)
            
            t_comp = 0
            t_exec = 0
            t_conv = 0
            t_overhead = 0
            t_gap = 0
            
            t_start_total = time.time()

            for feature_idx, tree in enumerate(individual):
                if tree is None or len(tree) == 0:
                    return None
                
                t_ov_start = time.time()
                func = gp.compile(expr=tree, pset=pset)
                t_comp += time.time() - t_ov_start
                
                t_ov_start = time.time()
                
                # Use passed device instead of auto-detecting inside loop/worker
                
                if device == 'cuda' and imputer_outputs_gpu is not None:
                     imputer_args_tensors = [
                        imputer_outputs_gpu[name][:, feature_idx]
                        for name in pset.arguments
                    ]
                else:
                    imputer_args = [
                        imputer_outputs[name][:, feature_idx] 
                        for name in pset.arguments
                    ]
                    imputer_args_tensors = []
                    for arg in imputer_args:
                        if not isinstance(arg, torch.Tensor):
                            imputer_args_tensors.append(torch.tensor(arg, device=device, dtype=torch.float32))
                        else:
                            imputer_args_tensors.append(arg.to(device))
                t_overhead += time.time() - t_ov_start

                t0 = time.time()
                prediction_feature = func(*imputer_args_tensors)
                t_exec += time.time() - t0

                t0 = time.time()
                # Convert from Tensor if necessary
                if hasattr(prediction_feature, 'cpu'):
                    prediction_feature = prediction_feature.detach().cpu().numpy()
                elif hasattr(prediction_feature, 'numpy'):
                    prediction_feature = prediction_feature.numpy()
                t_conv += time.time() - t0
                
                t0 = time.time()
                if not isinstance(prediction_feature, np.ndarray):
                    prediction_feature = np.full(X_eval.shape[0], prediction_feature)
                
                prediction_feature = np.asarray(prediction_feature).flatten()
                
                if not np.isfinite(prediction_feature).all():
                    return None
                
                X_imputed[:, feature_idx] = prediction_feature
                t_gap += time.time() - t0
            
            t0 = time.time()
            # Restore original observed values
            mask = ~np.isnan(X_eval)
            X_imputed[mask] = X_eval[mask]
            t_gap += time.time() - t0
            
            # if random.random() < 0.05: # Print only for ~5% of individuals to avoid spam
            #     print(f"  [Build Details] Comp: {t_comp*1000:.2f}ms | Exec: {t_exec*1000:.2f}ms | Conv: {t_conv*1000:.2f}ms | Overhead: {t_overhead*1000:.2f}ms | Numpy/Mask: {t_gap*1000:.2f}ms")

            return X_imputed
        except Exception:
            return None

    def _build_X_imputed(self, individual: Any) -> Optional[np.ndarray]:
        """Build imputed dataset from individual."""
        return self._build_matrix_static(individual, self.pset, self.imputer_outputs_, self.imputer_outputs_gpu_, self.X_eval_, device=self.device_)

    @staticmethod
    def evaluate_worker(individual, pset, imputer_outputs, imputer_outputs_gpu, X_eval, fitness_params, classifier, y_target, missing_mask, y_true_eval, original_dataset, device='cpu'):
        """Worker function for parallel evaluation."""
        try:
            ind_key = tuple(str(tree) for tree in individual)
            
            t0 = time.time()
            # Build X_imputed using static method
            X_imputed = GPImputer._build_matrix_static(individual, pset, imputer_outputs, imputer_outputs_gpu, X_eval, device=device)
            
            if X_imputed is None:
                 return (1e10,), ind_key, None, None, None, 0, 0

            t_build = time.time() - t0
            
            t0 = time.time()
            # Calculate fitness
            metric = fitness_params.get('metric', 'nrmse')
            parsimony = fitness_params.get('parsimony_coefficient', 0.01)
            cv_folds = fitness_params.get('cv_folds', 5)
            total_tree_size = sum(len(tree) for tree in individual)
            
            y_pred_class = None
            feature_errors = None
            
            if metric == 'f1_classifier':
                clf = clone(classifier)
                
                # 1. Calculate Fitness
                try:
                    fit, _ = calculate_fitness(
                        None, None, metric=metric, parsimony_penalty=parsimony,
                        tree_size=total_tree_size, classifier=clf,
                        X_complete=X_imputed, y_target=y_target, cv_folds=cv_folds
                    )
                except Exception:
                    fit = (1e10,)

                # 2. Calculate Map
                try:
                    y_pred_class = cross_val_predict(clf, X_imputed, y_target, cv=cv_folds, n_jobs=1)
                except Exception:
                    y_pred_class = None
                    
            else:
                if original_dataset is not None:
                    y_true_part = original_dataset[missing_mask]
                    y_pred_part = X_imputed[missing_mask]
                    
                    fit, feature_errors = calculate_fitness(
                        y_true_part, y_pred_part, metric=metric,
                        parsimony_penalty=parsimony, tree_size=total_tree_size,
                        y_normalization=original_dataset,
                        X_complete=X_imputed,
                        missing_mask=missing_mask
                    )
                        
                else:
                    fit, feature_errors = calculate_fitness(
                        original_dataset, X_imputed, metric=metric,
                        parsimony_penalty=parsimony, tree_size=total_tree_size
                    )
                        
            t_fitness = time.time() - t0
            
            return fit, ind_key, X_imputed, y_pred_class, feature_errors, t_build, t_fitness
            
        except Exception:
            return (1e10,), None, None, None, None, 0, 0

    @staticmethod
    def _lexicase_select_worker(fitness_matrix, epsilons, n_samples, seed):
        """Worker for parallel lexicase selection."""
        rng = random.Random(seed)
        
        test_cases = list(range(n_samples))
        rng.shuffle(test_cases)
        candidates_idx = np.arange(len(fitness_matrix))
        
        for test_case in test_cases:
            if len(candidates_idx) == 1:
                break
            
            # Get errors for current test case for all candidates
            case_fitness = fitness_matrix[candidates_idx, test_case]
            best_fitness = np.min(case_fitness)
            eps = epsilons[test_case]
            
            # Filter candidates: Keep those within epsilon of best
            keep_mask = case_fitness <= (best_fitness + eps)
            candidates_idx = candidates_idx[keep_mask]
        
        # If multiple candidates remain, pick one randomly
        return rng.choice(candidates_idx)

    def _epsilon_lexicase_selection(self, population: List[Any], k: int, epsilon: Union[str, float] = 'auto') -> List[Any]:
        """Epsilon lexicase selection."""
        logger.info(f"Starting Epsilon Lexicase Selection (k={k})")
        # print(f"  [Lexicase] Starting selection of {k} individuals...")
        selected = []
        n_samples = self.X_eval_.shape[0]
        fitness_matrix = np.full((len(population), n_samples), np.inf)
        
        # Calculate per-sample errors
        # Note: This is simplified and assumes classification task for now as per original code logic
        # Ideally this should be generalized
        
        # Correção para o erro "Cannot clone object 'None'"
        # Se classifier_ for None (usando métrica de imputação), não podemos usar clone() nele
        # Neste caso, epsilon lexicase selection precisa de outra métrica de erro por amostra
        
        if self.classifier_ is not None:
             classifier = clone(self.classifier_)
        else:
             classifier = None
        
        for idx, individual in enumerate(population):
            # Use cached key if available to avoid expensive str(tree)
            if hasattr(individual, 'ind_key') and individual.ind_key is not None:
                ind_key = individual.ind_key
            else:
                ind_key = tuple(str(tree) for tree in individual)
                individual.ind_key = ind_key
            
            # 1. Try to get sample errors directly (Fastest)
            if hasattr(individual, 'sample_errors') and individual.sample_errors is not None:
                if individual.sample_errors.shape[0] == n_samples:
                    fitness_matrix[idx, :] = individual.sample_errors
                    continue
                else:
                    logger.warning(f"Shape mismatch in sample_errors: {individual.sample_errors.shape} vs {n_samples}. Ignoring.")

            # 2. Check cache
            cached_sample_errors = self._eval_cache.get(ind_key, {}).get('sample_errors')
            if cached_sample_errors is not None:
                 if cached_sample_errors.shape[0] == n_samples:
                    fitness_matrix[idx, :] = cached_sample_errors
                    continue
                 else:
                     logger.warning(f"Shape mismatch in cached_sample_errors: {cached_sample_errors.shape} vs {n_samples}. Ignoring.")

            # Try to get cached predictions first (Legacy Fallback)
            y_pred = self._eval_cache.get(ind_key, {}).get('y_pred')
            
            if y_pred is None:
                # Fallback: compute if not in cache (should be rare if evaluate_worker did its job)
                X_imputed = self._eval_cache.get(ind_key, {}).get('X_imputed')
                
                if X_imputed is None:
                    X_imputed = self._build_X_imputed(individual)
                
                if X_imputed is None:
                    fitness_matrix[idx, :] = 1e10
                    continue
                    
                try:
                    # Se classificadorm existe, usa cross_val_predict
                    if classifier is not None:
                        # Use cached predictions if available? 
                        # For now, just compute. Optimization: cache y_pred
                        y_pred = cross_val_predict(classifier, X_imputed, self.y_target_, cv=3, n_jobs=1)
                        # Cache it for future use
                        self._eval_cache.setdefault(ind_key, {})['y_pred'] = y_pred
                    else:
                        # Se não tem classificador (tarefa de imputação pura), não temos "y_pred" de classe
                        # epsilon lexicase precisa de um vetor de erros por caso.
                        # Podemos usar o erro absoluto por feature/amostra se y_true estiver disponível?
                        # Isso requereria mudar a lógica do fitness matrix drasticamente.
                        # POR ENQUANTO: Se não for f1_classifier, epsilon lexicase não funciona bem como implementado aqui.
                        # Vamos setar y_pred como None para cair no fallback ou levantar erro mais descritivo.
                        y_pred = None
                        
                except Exception:
                    fitness_matrix[idx, :] = 1e10
                    continue
            
            # Calculate sample errors (0 if correct, 1 if wrong)

            if y_pred is not None and self.y_target_ is not None:
                sample_errors = (y_pred != self.y_target_).astype(float)
                fitness_matrix[idx, :] = sample_errors
            elif self.y_true_eval_ is not None:
                 # Adaptação para usar erro quadrático por amostra como "caso de teste"
                 # Se estivermos fazendo imputação pura e tivermos y_true (que temos no treino se mascararmos)
                 # Podemos calcular o erro de reconstrução de cada amostra nas posições missing
                 
                 # Recalcular X_imputed se não tivermos
                 if X_imputed is None:
                     X_imputed = self._build_X_imputed(individual)
                 
                 if X_imputed is not None:
                     # Erro por amostra (média dos erros nas features missing dessa amostra)
                     # Se uma amostra não tem missing, erro é 0
                     
                     # Diferença ao quadrado
                     diff = (X_imputed - self.y_true_eval_) ** 2
                     
                     # Considerar apenas onde era missing originalmente
                     diff_missing = diff * self.missing_mask_
                     
                     # Média do erro por linha (amostra)
                     # Evitar divisão por zero onde não tem missing
                     n_missing_per_row = np.sum(self.missing_mask_, axis=1)
                     row_errors = np.zeros(n_samples)
                     
                     mask_rows = n_missing_per_row > 0
                     row_errors[mask_rows] = np.sum(diff_missing[mask_rows], axis=1) / n_missing_per_row[mask_rows]
                     
                     # Fitness matrix deve ser MINIMIZADA, então erro quadrático serve
                     fitness_matrix[idx, :] = row_errors
                 else:
                     fitness_matrix[idx, :] = 1e10
            else:
                # Sem classificador e sem y_true, não conseguimos calcular erro por caso
                # Fallback para usar fitness global repetido (não é lexicase real, mas não quebra)
                if individual.fitness.valid:
                    fitness_matrix[idx, :] = individual.fitness.values[0]
                else:
                    fitness_matrix[idx, :] = 1e10
        
        if epsilon == 'auto':
            epsilons = np.median(np.abs(fitness_matrix - np.median(fitness_matrix, axis=0)), axis=0)
            epsilons[epsilons == 0] = 0.01
            logger.info(f"Calculated auto epsilons (mean={np.mean(epsilons):.6f})")
            # print(f"  [Lexicase] Auto epsilons calculated.")
        else:
            epsilons = np.full(n_samples, epsilon)
            
        # Selection loop
        logger.info(f"Executing selection loop (parallel={self.n_jobs_ if self.n_jobs_ > 1 else -1})...")
        t_loop_start = time.time()
        
        seeds = np.random.randint(0, 10000000, size=k)
        
        # Parallelize independent selections (CPU bound)
        # Use simple backend (default loky) or threads. 
        selected_indices = Parallel(n_jobs=-1)(
            delayed(GPImputer._lexicase_select_worker)(
                fitness_matrix, epsilons, n_samples, int(seed)
            ) for seed in seeds
        )
        
        selected = [population[i] for i in selected_indices]
            
        logger.info("Finished Epsilon Lexicase Selection")
        # print(f"  [Lexicase] Selection loop finished in {time.time() - t_loop_start:.4f}s")
        return selected

    def _save_generation_history(self, generation: int, population: List[Any]) -> None:
        """Save history of a single generation."""
        gen_data = {
            'generation': generation,
            'individuals': []
        }
        for idx, individual in enumerate(population):
            ind_data = {
                'id': idx,
                'fitness': float(individual.fitness.values[0]) if individual.fitness.valid else None,
                'programs': [str(tree) for tree in individual],
                'tree_sizes': [len(tree) for tree in individual]
            }
            gen_data['individuals'].append(ind_data)
        self.evolution_history_.append(gen_data)

    def _save_evolution_history(self) -> None:
        """Save complete evolution history to compressed file."""
        results_dir = Path(self.results_dir_)
        results_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'gp_evolution_{timestamp}.json.gz'
        filepath = results_dir / filename
        
        history_data = {
            'metadata': {
                'timestamp': timestamp,
                'n_features': self.n_features_,
                'n_generations': len(self.evolution_history_),
                'config': self.config,
                'best_fitness': float(self.best_fitness_) if self.best_fitness_ else None
            },
            'best_individual': {
                'fitness': float(self.best_fitness_) if self.best_fitness_ else None,
                'programs': [str(tree) for tree in self.best_individual_],
                'tree_sizes': [len(tree) for tree in self.best_individual_]
            },
            'generations': self.evolution_history_
        }
        
        with gzip.open(filepath, 'wt', encoding='utf-8') as f:
            json.dump(history_data, f, indent=2)
            
        self.history_file_ = str(filepath)
        logger.info(f"Evolution history saved to: {filepath}")

    # Static methods for analysis can remain as they are or be moved to a separate module
    # For now, I'll keep them here for compatibility
    @staticmethod
    def load_evolution_history(filepath: str) -> Dict:
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"History file not found: {filepath}")
        with gzip.open(filepath, 'rt', encoding='utf-8') as f:
            return json.load(f)




