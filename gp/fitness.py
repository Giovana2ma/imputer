"""
Fitness evaluation for GP imputation.
"""

import numpy as np
import logging
from typing import Tuple, Optional, Any
from sklearn.metrics import mean_squared_error, mean_absolute_error, f1_score
from sklearn.model_selection import cross_val_score, train_test_split

logger = logging.getLogger(__name__)

def calculate_fitness(y_true: np.ndarray, y_pred: np.ndarray, metric: str = 'nrmse', 
                     parsimony_penalty: float = 0.0, tree_size: int = 0,
                     classifier: Any = None, X_complete: Optional[np.ndarray] = None, 
                     y_target: Optional[np.ndarray] = None, cv_folds: int = 5,
                     y_normalization: Optional[np.ndarray] = None,
                     missing_mask: Optional[np.ndarray] = None,
                     y_true_full: Optional[np.ndarray] = None,
                     X_val: Optional[np.ndarray] = None, 
                     y_val: Optional[np.ndarray] = None) -> Tuple[Tuple[float], Optional[Any]]:
    """
    Calculate fitness for GP individual.
    ...
    X_val : np.ndarray, optional
        Validation dataset (imputed) for classifier evaluation (avoids splitting X_complete).
    y_val : np.ndarray, optional
        Validation targets.
    """
    try:
        feature_errors = None
        if metric == 'f1_classifier':
            error = _calculate_classifier_fitness(classifier, X_complete, y_target, cv_folds, X_val, y_val)
        else:
            error, feature_errors = _calculate_imputation_fitness(y_true, y_pred, metric, y_normalization, X_complete, missing_mask, y_true_full)
            
        # Add parsimony penalty
        penalty = parsimony_penalty * tree_size
        return (error + penalty,), feature_errors
        
    except Exception as e:
        logger.error(f"Fitness calculation failed: {e}")
        return (1e10,), None

def _calculate_classifier_fitness(classifier: Any, X_complete: np.ndarray, 
                                y_target: np.ndarray, cv_folds: int,
                                X_val: Optional[np.ndarray] = None,
                                y_val: Optional[np.ndarray] = None) -> float:
    """Calculate fitness based on classifier performance."""
    if classifier is None:
        raise ValueError("classifier required for f1_classifier metric")
    
    # If using validation set
    if X_val is not None and y_val is not None:
         try:
             # Force single thread
             if hasattr(classifier, 'set_params'):
                 try: classifier.set_params(n_jobs=1)
                 except: pass
                 
             # Train on X_complete (Evolution/Train Set)
             classifier.fit(X_complete, y_target)
             
             # Evaluate on X_val
             y_pred = classifier.predict(X_val)
             f1 = f1_score(y_val, y_pred, average='weighted')
             return 1.0 - f1
         except Exception as e:
             logger.warning(f"Classification validation failed: {e}")
             return 1e10

    if X_complete is None or y_target is None:
        raise ValueError("X_complete and y_target required if X_val is not provided")
    
    if np.any(np.isnan(X_complete)) or np.any(np.isinf(X_complete)):
        logger.warning("Invalid values in X_complete")
        return 1e10
    
    # Use simple split for speed instead of CV if no explicit validation set provided (TODO: Support explicit val set)
    # Stratified split 70/30
    try:
        # 1. Split Train/Test
        X_train, X_test, y_train, y_test = train_test_split(
            X_complete, y_target, test_size=0.3, stratify=y_target, random_state=42
        )

        # 2. Optimization: Subsample Training Data
        # Training on full data for every individual is too slow.
        # We cap training at 500 samples for fitness estimation.
        MAX_TRAIN_SAMPLES = 500
        if len(X_train) > MAX_TRAIN_SAMPLES:
            # Subsample keeping stratification
            X_train, _, y_train, _ = train_test_split(
                X_train, y_train, train_size=MAX_TRAIN_SAMPLES, stratify=y_train, random_state=42
            )
        
        # 3. Force classifier to be single-threaded inside parallel worker
        if hasattr(classifier, 'set_params'):
           try:
               classifier.set_params(n_jobs=1)
           except:
               pass

        classifier.fit(X_train, y_train)
        y_pred = classifier.predict(X_test)
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        # Convert to minimization problem (1 - f1_score)
        return 1.0 - f1
    except Exception as e:
        logger.warning(f"Classification fitness failed: {e}")
        return 1e10
    
    # Legacy CV code
    # cv_scores = cross_val_score(classifier, X_complete, y_target, 
    #                            cv=cv_folds, scoring='f1_weighted')
    # mean_f1 = cv_scores.mean()
    # return 1.0 - mean_f1

def _calculate_imputation_fitness(y_true: np.ndarray, y_pred: np.ndarray, metric: str, 
                                y_normalization: Optional[np.ndarray] = None,
                                X_complete: Optional[np.ndarray] = None,
                                missing_mask: Optional[np.ndarray] = None,
                                y_true_full: Optional[np.ndarray] = None) -> Tuple[float, Optional[list]]:
    """Calculate fitness based on imputation error."""
    
    # 1. Optimizada: Se temos os dados completos, calcular erros por feature e agregar
    if X_complete is not None and missing_mask is not None and y_true_full is not None:
         # Use provided y_true_full as the authoritative source of 2D ground truth values.
         ground_truth_data = y_true_full
         
         feature_errors = []
         
         total_sse = 0.0
         total_ae = 0.0
         total_count = 0
         
         n_features = X_complete.shape[1]
         for j in range(n_features):
            mask_j = missing_mask[:, j]
            count_j = np.sum(mask_j)
            
            if count_j > 0:
                # Use ground_truth_data directly with mask
                y_true_j = ground_truth_data[mask_j, j]
                y_pred_j = X_complete[mask_j, j]
                
                # Calculate errors for this feature
                if metric == 'mae':
                     ae_j = np.sum(np.abs(y_true_j - y_pred_j))
                     total_ae += ae_j
                     feature_errors.append(ae_j / count_j) # Mean AE per feature
                else: # rmse, nrmse
                     sse_j = np.sum((y_true_j - y_pred_j)**2)
                     total_sse += sse_j
                     feature_errors.append(np.sqrt(sse_j / count_j)) # RMSE per feature
                     
                total_count += count_j
            else:
                feature_errors.append(0.0)
                
         # Global metric calculation
         if total_count == 0:
             return 0.0, feature_errors

         if metric == 'mae':
             global_error = total_ae / total_count
         elif metric == 'rmse':
             global_error = np.sqrt(total_sse / total_count)
         elif metric == 'nrmse':
             global_rmse = np.sqrt(total_sse / total_count)
             # Use y_normalization only for range calculation if provided
             if y_normalization is not None:
                 y_range = np.ptp(y_normalization)
             else:
                 y_range = np.ptp(ground_truth_data)
             
             global_error = global_rmse / y_range if y_range > 1e-6 else global_rmse
         else:
             global_error = np.sqrt(total_sse / total_count)
             
         return global_error, feature_errors

    # 2. Fallback (Flat arrays)
    if y_pred is None or np.any(np.isnan(y_pred)) or np.any(np.isinf(y_pred)):
        return 1e10, None
    
    val = 1e10
    if metric == 'rmse':
        val = np.sqrt(mean_squared_error(y_true, y_pred))
    elif metric == 'mae':
        val = mean_absolute_error(y_true, y_pred)
    elif metric == 'nrmse':
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        
        if y_normalization is not None:
            y_range = np.ptp(y_normalization)
        else:
            y_range = np.ptp(y_true)
            
        val = rmse / y_range if y_range > 1e-6 else rmse
    else:
        val = np.sqrt(mean_squared_error(y_true, y_pred))
    return val, None
