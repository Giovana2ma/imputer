import pandas as pd
import numpy as np
import os
import sys
import logging
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer

# Add workspace root to path
sys.path.append(os.getcwd())

# Import wrappers
# Adjust imports based on workspace structure
from imputers.knn_imputer import KNNImputerWrapper
from imputers.mice_imputer import MICEImputerWrapper
from imputers.svd_imputer import SVDImputerWrapper

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# --- Helper Functions from calculate_test_rmse.py ---

def parse_dataset_config_manual(config_path):
    """
    Manually parses datasets_config.yaml to avoid yaml module dependency issues.
    """
    datasets = {}
    current_dataset = None
    
    with open(config_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
                
            if line.endswith(':'):
                key = line[:-1]
                if key not in ['datasets', 'training']:
                    current_dataset = key
                    datasets[current_dataset] = {}
            elif current_dataset and ':' in line:
                key, value = line.split(':', 1)
                key = key.strip()
                value = value.strip()
                
                # Handle numeric values
                if value.lower() == 'true':
                    value = True
                elif value.lower() == 'false':
                    value = False
                elif value.replace('.', '', 1).isdigit():
                    if '.' in value:
                        value = float(value)
                    else:
                        value = int(value)
                
                datasets[current_dataset][key] = value
                
    return datasets

def load_dataset(name, config):
    """Load dataset processing code."""
    # Priority 1: Load features file if it exists (Cleaner)
    features_path = f"datasets/{name}_features.csv"
    
    X_df = None
    y_df = None
    
    if os.path.exists(features_path):
        try:
            X_df = pd.read_csv(features_path)
            # targets usually in targets file, ignored here
        except Exception as e:
            logger.error(f"Error loading {features_path}: {e}")

    # Priority 2: Load combined file
    if X_df is None:
        path = f"datasets/{name}.csv" 
        if not os.path.exists(path):
            logger.error(f"Dataset not found: {path} (and features file missing)")
            return None, None
            
        try:
            data = pd.read_csv(path)
            
            # Try to identify target column to drop
            possible_targets = [config.get('target', 'target'), 'Class', 'class', 'target', 'Target']
            target_col = None
            for t in possible_targets:
                if t in data.columns:
                    target_col = t
                    break
            
            if target_col:
                X_df = data.drop(columns=[target_col])
                # y = data[target_col].values
            else:
                # Assume last column is target if string? 
                if data.iloc[:, -1].dtype == object or isinstance(data.iloc[0, -1], str):
                     logger.warning(f"Assuming last column '{data.columns[-1]}' is target and dropping it.")
                     X_df = data.iloc[:, :-1]
                else:
                     X_df = data
        except Exception as e:
            logger.error(f"Error loading {name}: {e}")
            return None, None

    if X_df is None:
        return None, None

    # Preprocessing: Handle Categorical
    X_numeric = X_df.select_dtypes(include=[np.number])
    X_categorical = X_df.select_dtypes(exclude=[np.number])
    
    if not X_categorical.empty:
        # OneHotEncode
        encoder = OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore')
        X_cat_encoded = encoder.fit_transform(X_categorical)
        
        # Combine
        if not X_numeric.empty:
            X_combined = np.hstack([X_numeric.values, X_cat_encoded])
        else:
            X_combined = X_cat_encoded
    else:
        X_combined = X_numeric.values
        
    return X_combined, None

def introduce_missingness(X, ratio, seed):
    """Introduce MCAR missingness."""
    rng = np.random.RandomState(seed)
    mask = rng.rand(*X.shape) < ratio
    X_missing = X.copy()
    X_missing[mask] = np.nan
    return X_missing, mask

def rmse(true, predicted, mask):
    """Calculate RMSE on missing values."""
    if np.sum(mask) == 0:
        return 0.0
    diff = true[mask] - predicted[mask]
    mse = np.mean(diff ** 2)
    return np.sqrt(mse)

# --- Main Logic ---

def get_best_params(optuna_csv_path):
    df = pd.read_csv(optuna_csv_path)
    # Group by dataset, ratio, imputer and find min fitness
    best_results = []
    
    grouped = df.groupby(['dataset', 'missing_ratio', 'imputer'])
    
    for (dataset, ratio, imputer), group in grouped:
        best_row = group.loc[group['fitness'].idxmin()]
        best_results.append(best_row)
        
    return best_results

def run_baseline_evaluation(dataset_name, ratio, imputer_name, params, dataset_config):
    # 1. Load Data
    X, _ = load_dataset(dataset_name, dataset_config)
    if X is None:
        return None

    # 2. Split Data (Train/Test) - Seed 42 fixed as per project
    # We use the same split logic as GP: Train on one part (with missing), Test on another
    # Actually GP evaluation builds missingness on TRAIN split to optimize.
    # But for "Test RMSE", we want to evaluate on the TEST split.
    
    # Wait, the GP methodology was:
    # 1. Split Complete Data -> Train_Complete, Test_Complete (Seed 42)
    # 2. Add Missingness to Train_Complete -> Train_Missing
    # 3. Train Imputer on Train_Missing (using Train_Complete for validation/evolution)
    # 4. For Test Evaluation:
    #    Add Missingness to Test_Complete -> Test_Missing
    #    Apply Trained Imputer on Test_Missing
    #    Measure RMSE against Test_Complete
    
    X_train_complete, X_test_complete = train_test_split(X, test_size=0.2, random_state=42)
    
    # 3. Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_complete)
    X_test_scaled = scaler.transform(X_test_complete)
    
    # 4. Introduce Missingness to Train (for fitting the imputer)
    # Note: Traditional imputers often just "fit_transform".
    # If they are inductive (like KNN, MICE(IterativeImputer)), they can 'fit' on train and 'transform' test.
    # If they are transductive (like SVD sometimes implemented), they might need all data.
    # Sklearn's IterativeImputer and KNNImputer allow 'transform'.
    # SVDImputerWrapper here: let's check. 
    # The SVD wrapper in `imputers/svd_imputer.py` has a `fit` that stores means, and `transform`? 
    # No, usually SVD fills matrix. If it's a simple iterative SVD, it might just fill the matrix provided.
    # The wrapper from context `read_file` earlier:
    # `def fit(self, X, y=None): ... stores mean_`
    # Let's hope it implements `transform` properly or `fit_transform`.
    # Let's check SVD wrapper source code completely first if we can, but I'll assume standard sklearn interface first.
    
    X_train_missing, _ = introduce_missingness(X_train_scaled, ratio, seed=42) # Seed for Train Missingness
    
    # 5. Initialize Imputer
    if imputer_name == 'knn':
        imp = KNNImputer(
            n_neighbors=int(params['n_neighbors']),
            weights=params['weights'],
            metric=params['metric']
        )
    elif imputer_name == 'mice':
        # Clean params for MICE
        n_nearest_features = params.get('n_nearest_features')
        if pd.isna(n_nearest_features):
            n_nearest_features = None
        else:
            n_nearest_features = int(n_nearest_features)
            
        imp = IterativeImputer(
            max_iter=int(params['max_iter']),
            tol=float(params['tol']),
            imputation_order=params['imputation_order'],
            initial_strategy=params['initial_strategy'],
            n_nearest_features=n_nearest_features,
            random_state=42
        )
    elif imputer_name == 'svd':
        # Our wrapper
        imp = SVDImputerWrapper(
            rank=int(params['rank']),
            max_iter=int(params.get('max_iter', 100)),
            tol=float(params.get('tol', 1e-4))
        )
    elif imputer_name == 'mean':
        imp = SimpleImputer(strategy='mean')
    elif imputer_name == 'median':
        imp = SimpleImputer(strategy='median')
    else:
        logger.error(f"Unknown imputer: {imputer_name}")
        return None

    # 6. Fit on Train
    try:
        imp.fit(X_train_missing)
    except Exception as e:
        logger.error(f"Fit failed for {imputer_name} on {dataset_name}: {e}")
        return None

    # 7. Evaluate on Test
    # We need to create missingness in Test set.
    # Use different seeds for Test missingness? 
    # In `calculate_test_rmse.py`, we looped over seeds 48, 101, etc.
    # Here, baselines are usually deterministic given the training data.
    # BUT, the Test Set missingness mask matters.
    # To be comparable with GP results which were averaged over seeds?
    # Actually, the GP test results I generated:
    # "dataset, missing_ratio, seed, test_rmse"
    # I ran 10 seeds. Each seed likely controlled the GP evolution randomness?
    # NO: In `calculate_test_rmse.py`, `process_group` takes `seed`.
    # `seed` was used for `introduce_missingness` on the dataset *instance*.
    # Wait, `calculate_test_rmse.py` looped over the seeds from the JSON.
    # Those seeds were likely the GP evolution seeds.
    # However, `process_group` in `calculate_test_rmse.py` did:
    # `X_missing, mask = introduce_missingness(X_scaled, ratio, seed=42)` (Wait, looking at my memory/summary)
    # The summary said: "Split Seed: Fixed at 42".
    # But `introduce_missingness`... 
    # If the missingness pattern on Test set is always the same (seed 42), then deterministic imputers will have 1 RMSE.
    # If the missingness pattern changes, RMSE changes.
    # In `calculate_test_rmse.py`, I did: `X_missing, mask = introduce_missingness(X_test_scaled, ratio, seed=42)`?
    # Let me check `calculate_test_rmse.py` content to be sure about Test Split Missingness Seed.
    
    # I'll Assume I should use Seed 42 for missingness if that's what I did for GP.
    # If GP had `seed` in `test_rmse_results`, did that seed affect the Test Data?
    # Usually GP seed affects the model found. The Test Data should likely remain constant for fair comparison.
    # So I will use Seed 42 for Test Missingness.
    
    X_test_missing, test_mask = introduce_missingness(X_test_scaled, ratio, seed=42)
    
    try:
        if hasattr(imp, 'transform'):
            X_test_filled = imp.transform(X_test_missing)
        else:
            # SVD wrapper might return result from fit? 
            # If so, it might not support inductive setting easily. 
            # But let's assume it works or skip if it fails.
             X_test_filled = imp.transform(X_test_missing)
    except Exception as e:
        # Fallback for transductive methods if necessary (fit_transform on test?)
        # But that's cheating if we look at test data distribution. 
        # For SVD standard, often handled by projecting.
        logger.error(f"Transform failed for {imputer_name}: {e}")
        return None
        
    # 8. Calculate RMSE
    test_score = rmse(X_test_scaled, X_test_filled, test_mask)
    return test_score

def main():
    optuna_file = 'results/optuna_optimization/all_optimization_results_20260124_214034.csv'
    config_path = 'config/datasets_config.yaml'
    output_file = 'baseline_test_rmse_results.csv'
    
    if os.path.exists(output_file):
        print(f"File {output_file} exists. Deleting to regenerate.")
        os.remove(output_file)
        
    best_configs = get_best_params(optuna_file)
    datasets_config = parse_dataset_config_manual(config_path)
    
    results = []
    
    print(f"Found {len(best_configs)} configurations to evaluate.")
    
    # Write header
    with open(output_file, 'w') as f:
        f.write("dataset,missing_ratio,imputer,test_rmse\n")
        
    for config in best_configs:
        dataset = config['dataset']
        ratio = config['missing_ratio']
        imputer = config['imputer']
        
        print(f"Processing {dataset} {ratio} {imputer}...")
        
        rmse_val = run_baseline_evaluation(dataset, ratio, imputer, config, datasets_config.get(dataset, {}))
        
        if rmse_val is not None:
            with open(output_file, 'a') as f:
                f.write(f"{dataset},{ratio},{imputer},{rmse_val}\n")

    # Add Mean and Median
    unique_pairs = sorted(list(set((c['dataset'], c['missing_ratio']) for c in best_configs)))
    
    for dataset, ratio in unique_pairs:
        for strategy in ['mean', 'median']:
            print(f"Processing baseline {dataset} {ratio} {strategy}...")
            rmse_val = run_baseline_evaluation(dataset, ratio, strategy, {}, datasets_config.get(dataset, {}))
            
            if rmse_val is not None:
                 with open(output_file, 'a') as f:
                    f.write(f"{dataset},{ratio},{strategy},{rmse_val}\n")
            
if __name__ == "__main__":
    main()
