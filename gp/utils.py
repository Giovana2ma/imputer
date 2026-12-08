
import numpy as np
import logging
import warnings
from typing import Dict, Any, Optional

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.exceptions import ConvergenceWarning
from joblib import Parallel, delayed

# Suppress ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)

logger = logging.getLogger(__name__)

def create_classifier_from_config(config: Dict) -> Any:
    """Create classifier from configuration dictionary."""
    clf_type = config.get('type', 'random_forest')
    clf_params = config.get('params', {}).copy()
    
    classifiers = {
        'random_forest': RandomForestClassifier,
        'logistic_regression': LogisticRegression,
        'svm': SVC,
        'naive_bayes': GaussianNB,
        'decision_tree': DecisionTreeClassifier,
        'knn': KNeighborsClassifier
    }
    
    if clf_type == 'logistic_regression':
        clf_params.pop('n_jobs', None)
        
    if clf_type in classifiers:
        return classifiers[clf_type](**clf_params)
    else:
        raise ValueError(f"Unknown classifier type: {clf_type}")

def setup_classifier(config: Dict, classifier: Any, y_target: Optional[np.ndarray]) -> Any:
    """Setup classifier for fitness evaluation."""
    fitness_config = config.get('fitness', {})
    if fitness_config.get('metric') == 'f1_classifier':
        if classifier is None:
            clf_config = fitness_config.get('classifier', {})
            classifier_instance = create_classifier_from_config(clf_config)
        else:
            classifier_instance = classifier
        
        if y_target is None:
            raise ValueError("y_target is required when using f1_classifier metric")
        
        return classifier_instance
    else:
        return classifier

def generate_imputer_outputs(base_imputers: Dict[str, Any], X: np.ndarray) -> Dict[str, np.ndarray]:
    """Generate outputs from base imputers in parallel using fit_transform."""
    
    def run_imputer(name, imputer, X):
        try:
            return name, imputer.fit_transform(X)
        except Exception as e:
            logger.warning(f"Imputer {name} failed: {e}")
            return name, None
            
    n_jobs = len(base_imputers)
    results = Parallel(n_jobs=n_jobs)(
        delayed(run_imputer)(name, imputer, X) 
        for name, imputer in base_imputers.items()
    )
    
    outputs = {}
    for name, output in results:
        if output is not None:
            outputs[name] = output
    
    if not outputs:
        raise ValueError("No base imputers produced valid outputs")
        
    return outputs
