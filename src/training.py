"""
Training and Evaluation Module
==============================

This module provides utilities for:
- Training the quantum classifier on different datasets
- Evaluating performance metrics
- Comparing with classical baselines (SVM, Logistic Regression)
- Analyzing convergence behavior

The goal is to demonstrate the quantum classifier's capabilities
and provide fair comparisons with classical methods.
"""

import numpy as np
import time
from typing import Dict, List, Tuple, Optional
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
import warnings

from .classifier import QuantumClassifier
from .data_utils import (
    load_moons_dataset,
    load_circles_dataset,
    preprocess_data,
    visualize_dataset
)


class ClassicalBaselines:
    """
    Classical machine learning baselines for comparison.
    
    Provides SVM, Logistic Regression, and MLP classifiers
    with consistent API for fair comparison with the quantum classifier.
    
    Parameters
    ----------
    random_state : int, default=42
        Random seed for reproducibility
    """
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.models = {}
        self.results = {}
    
    def _create_models(self) -> Dict:
        """Create classical models."""
        return {
            'SVM (Linear)': SVC(kernel='linear', random_state=self.random_state),
            'SVM (RBF)': SVC(kernel='rbf', random_state=self.random_state),
            'Logistic Regression': LogisticRegression(random_state=self.random_state),
            'MLP': MLPClassifier(
                hidden_layer_sizes=(10, 5),
                max_iter=500,
                random_state=self.random_state
            )
        }
    
    def fit_all(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        verbose: bool = True
    ) -> Dict:
        """
        Fit all classical models.
        
        Parameters
        ----------
        X_train : ndarray
            Training features
        y_train : ndarray
            Training labels
        verbose : bool, default=True
            Print progress
            
        Returns
        -------
        training_times : dict
            Training time for each model
        """
        self.models = self._create_models()
        training_times = {}
        
        for name, model in self.models.items():
            if verbose:
                print(f"  Training {name}...", end=" ")
            
            start_time = time.time()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(X_train, y_train)
            elapsed = time.time() - start_time
            
            training_times[name] = elapsed
            
            if verbose:
                print(f"done ({elapsed:.3f}s)")
        
        return training_times
    
    def evaluate_all(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        verbose: bool = True
    ) -> Dict:
        """
        Evaluate all classical models.
        
        Parameters
        ----------
        X_test : ndarray
            Test features
        y_test : ndarray
            Test labels
        verbose : bool, default=True
            Print results
            
        Returns
        -------
        results : dict
            Metrics for each model
        """
        self.results = {}
        
        for name, model in self.models.items():
            y_pred = model.predict(X_test)
            
            self.results[name] = {
                'accuracy': accuracy_score(y_test, y_pred),
                'precision': precision_score(y_test, y_pred, zero_division=0),
                'recall': recall_score(y_test, y_pred, zero_division=0),
                'f1': f1_score(y_test, y_pred, zero_division=0),
                'confusion_matrix': confusion_matrix(y_test, y_pred)
            }
        
        if verbose:
            self.print_results()
        
        return self.results
    
    def print_results(self):
        """Print formatted results."""
        print("\nClassical Baseline Results:")
        print("-" * 60)
        print(f"{'Model':<25} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10}")
        print("-" * 60)
        
        for name, metrics in self.results.items():
            print(f"{name:<25} {metrics['accuracy']:>10.4f} "
                  f"{metrics['precision']:>10.4f} {metrics['recall']:>10.4f} "
                  f"{metrics['f1']:>10.4f}")
        print("-" * 60)
    
    def get_best_model(self) -> Tuple[str, float]:
        """Get the best performing model by accuracy."""
        best_name = max(self.results, key=lambda x: self.results[x]['accuracy'])
        best_acc = self.results[best_name]['accuracy']
        return best_name, best_acc


def evaluate_classifier(
    clf: QuantumClassifier,
    X_test: np.ndarray,
    y_test: np.ndarray
) -> Dict:
    """
    Evaluate a quantum classifier with multiple metrics.
    
    Parameters
    ----------
    clf : QuantumClassifier
        Trained classifier
    X_test : ndarray
        Test features
    y_test : ndarray
        Test labels
        
    Returns
    -------
    metrics : dict
        Dictionary of evaluation metrics
    """
    y_pred = clf.predict(X_test)
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0),
        'confusion_matrix': confusion_matrix(y_test, y_pred)
    }
    
    return metrics


def print_metrics(metrics: Dict, name: str = "Model"):
    """Print formatted metrics."""
    print(f"\n{name} Evaluation:")
    print("-" * 40)
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1 Score:  {metrics['f1']:.4f}")
    print(f"\n  Confusion Matrix:")
    print(f"  {metrics['confusion_matrix']}")


def run_experiment(
    dataset: str = 'moons',
    n_samples: int = 100,
    noise: float = 0.15,
    n_qubits: int = 2,
    n_layers: int = 3,
    feature_map: str = 'zz',
    ansatz: str = 'strongly_entangling',
    epochs: int = 50,
    learning_rate: float = 0.1,
    optimizer: str = 'adam',
    test_size: float = 0.2,
    random_state: int = 42,
    verbose: bool = True
) -> Dict:
    """
    Run a complete experiment comparing quantum and classical classifiers.
    
    Parameters
    ----------
    dataset : str, default='moons'
        Dataset to use: 'moons' or 'circles'
    n_samples : int, default=100
        Number of samples
    noise : float, default=0.15
        Noise level in data
    n_qubits : int, default=2
        Number of qubits
    n_layers : int, default=3
        Number of ansatz layers
    feature_map : str, default='zz'
        Feature map type
    ansatz : str, default='strongly_entangling'
        Ansatz type
    epochs : int, default=50
        Training epochs
    learning_rate : float, default=0.1
        Learning rate
    optimizer : str, default='adam'
        Optimizer type
    test_size : float, default=0.2
        Test set fraction
    random_state : int, default=42
        Random seed
    verbose : bool, default=True
        Print progress
        
    Returns
    -------
    results : dict
        Complete experiment results
    """
    results = {
        'config': {
            'dataset': dataset,
            'n_samples': n_samples,
            'noise': noise,
            'n_qubits': n_qubits,
            'n_layers': n_layers,
            'feature_map': feature_map,
            'ansatz': ansatz,
            'epochs': epochs,
            'learning_rate': learning_rate
        },
        'quantum': {},
        'classical': {},
        'comparison': {}
    }
    
    # Load dataset
    if verbose:
        print(f"\n{'='*60}")
        print(f"  QUANTUM VS CLASSICAL CLASSIFICATION EXPERIMENT")
        print(f"{'='*60}")
        print(f"\n1. Loading {dataset} dataset (n={n_samples}, noise={noise})...")
    
    if dataset == 'moons':
        X, y = load_moons_dataset(n_samples=n_samples, noise=noise, random_state=random_state)
    elif dataset == 'circles':
        X, y = load_circles_dataset(n_samples=n_samples, noise=noise, random_state=random_state)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    
    # Preprocess
    X_train, X_test, y_train, y_test, scaler = preprocess_data(
        X, y, test_size=test_size, random_state=random_state
    )
    
    if verbose:
        print(f"   Train samples: {len(X_train)}, Test samples: {len(X_test)}")
    
    # Train classical baselines
    if verbose:
        print(f"\n2. Training classical baselines...")
    
    baselines = ClassicalBaselines(random_state=random_state)
    classical_times = baselines.fit_all(X_train, y_train, verbose=verbose)
    classical_results = baselines.evaluate_all(X_test, y_test, verbose=False)
    
    results['classical'] = {
        'models': classical_results,
        'training_times': classical_times,
        'best_model': baselines.get_best_model()
    }
    
    # Train quantum classifier
    if verbose:
        print(f"\n3. Training quantum classifier...")
        print(f"   Config: {n_qubits} qubits, {n_layers} layers, {feature_map} feature map")
    
    qclf = QuantumClassifier(
        n_qubits=n_qubits,
        feature_map=feature_map,
        ansatz=ansatz,
        n_layers=n_layers
    )
    
    quantum_start = time.time()
    qclf.fit(
        X_train, y_train,
        epochs=epochs,
        learning_rate=learning_rate,
        optimizer=optimizer,
        X_val=X_test,
        y_val=y_test,
        verbose=verbose
    )
    quantum_time = time.time() - quantum_start
    
    # Evaluate quantum classifier
    quantum_metrics = evaluate_classifier(qclf, X_test, y_test)
    
    results['quantum'] = {
        'metrics': quantum_metrics,
        'training_time': quantum_time,
        'n_params': qclf.ansatz.n_params,
        'training_history': qclf.training_history,
        'classifier': qclf
    }
    
    # Comparison summary
    best_classical_name, best_classical_acc = baselines.get_best_model()
    quantum_acc = quantum_metrics['accuracy']
    
    results['comparison'] = {
        'quantum_accuracy': quantum_acc,
        'best_classical_accuracy': best_classical_acc,
        'best_classical_model': best_classical_name,
        'accuracy_difference': quantum_acc - best_classical_acc,
        'quantum_training_time': quantum_time,
        'classical_training_time': sum(classical_times.values())
    }
    
    # Print summary
    if verbose:
        print(f"\n{'='*60}")
        print(f"  RESULTS SUMMARY")
        print(f"{'='*60}")
        
        print(f"\nQuantum Classifier:")
        print(f"  Accuracy: {quantum_acc:.4f}")
        print(f"  Parameters: {qclf.ansatz.n_params}")
        print(f"  Training time: {quantum_time:.2f}s")
        
        print(f"\nBest Classical ({best_classical_name}):")
        print(f"  Accuracy: {best_classical_acc:.4f}")
        
        diff = quantum_acc - best_classical_acc
        if diff > 0:
            print(f"\n✓ Quantum classifier outperforms by {diff:.4f}")
        elif diff < 0:
            print(f"\n✗ Classical classifier outperforms by {-diff:.4f}")
        else:
            print(f"\n= Both classifiers have equal accuracy")
        
        baselines.print_results()
    
    return results


def parameter_study(
    parameter: str,
    values: List,
    base_config: Optional[Dict] = None,
    verbose: bool = True
) -> Dict:
    """
    Run a parameter study varying one hyperparameter.
    
    Parameters
    ----------
    parameter : str
        Parameter to vary: 'n_layers', 'epochs', 'learning_rate', 'n_samples'
    values : list
        Values to test
    base_config : dict, optional
        Base configuration (defaults will be used if not provided)
    verbose : bool, default=True
        Print progress
        
    Returns
    -------
    study_results : dict
        Results for each parameter value
    """
    if base_config is None:
        base_config = {
            'dataset': 'moons',
            'n_samples': 80,
            'noise': 0.15,
            'n_qubits': 2,
            'n_layers': 2,
            'feature_map': 'zz',
            'ansatz': 'strongly_entangling',
            'epochs': 30,
            'learning_rate': 0.1,
            'optimizer': 'adam',
            'random_state': 42
        }
    
    study_results = {
        'parameter': parameter,
        'values': values,
        'accuracies': [],
        'training_times': [],
        'full_results': []
    }
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"  PARAMETER STUDY: {parameter}")
        print(f"{'='*60}")
    
    for value in values:
        if verbose:
            print(f"\n--- Testing {parameter}={value} ---")
        
        config = base_config.copy()
        config[parameter] = value
        
        # Run with minimal verbosity
        result = run_experiment(**config, verbose=False)
        
        study_results['accuracies'].append(result['quantum']['metrics']['accuracy'])
        study_results['training_times'].append(result['quantum']['training_time'])
        study_results['full_results'].append(result)
        
        if verbose:
            acc = result['quantum']['metrics']['accuracy']
            time_taken = result['quantum']['training_time']
            print(f"    Accuracy: {acc:.4f}, Time: {time_taken:.2f}s")
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"  PARAMETER STUDY SUMMARY")
        print(f"{'='*60}")
        print(f"\n{parameter:>15} | {'Accuracy':>10} | {'Time (s)':>10}")
        print("-" * 42)
        for val, acc, t in zip(values, study_results['accuracies'], study_results['training_times']):
            print(f"{str(val):>15} | {acc:>10.4f} | {t:>10.2f}")
        
        best_idx = np.argmax(study_results['accuracies'])
        print(f"\nBest {parameter}: {values[best_idx]} (accuracy: {study_results['accuracies'][best_idx]:.4f})")
    
    return study_results


def cross_validate(
    n_folds: int = 5,
    config: Optional[Dict] = None,
    verbose: bool = True
) -> Dict:
    """
    Perform k-fold cross-validation.
    
    Parameters
    ----------
    n_folds : int, default=5
        Number of folds
    config : dict, optional
        Classifier configuration
    verbose : bool, default=True
        Print progress
        
    Returns
    -------
    cv_results : dict
        Cross-validation results
    """
    from sklearn.preprocessing import MinMaxScaler
    
    if config is None:
        config = {
            'n_qubits': 2,
            'n_layers': 2,
            'feature_map': 'zz',
            'ansatz': 'strongly_entangling',
            'epochs': 30,
            'learning_rate': 0.1
        }
    
    # Load full dataset
    X, y = load_moons_dataset(n_samples=100, noise=0.15, random_state=42)
    
    # Scale features to [0, pi] for quantum encoding
    scaler = MinMaxScaler(feature_range=(0, np.pi))
    X_scaled = scaler.fit_transform(X)
    
    # Create folds
    fold_size = len(X) // n_folds
    indices = np.random.permutation(len(X))
    
    fold_accuracies = []
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"  {n_folds}-FOLD CROSS-VALIDATION")
        print(f"{'='*60}")
    
    for fold in range(n_folds):
        if verbose:
            print(f"\nFold {fold + 1}/{n_folds}...")
        
        # Create train/test split for this fold
        test_start = fold * fold_size
        test_end = test_start + fold_size
        test_indices = indices[test_start:test_end]
        train_indices = np.concatenate([indices[:test_start], indices[test_end:]])
        
        X_train, X_test = X_scaled[train_indices], X_scaled[test_indices]
        y_train, y_test = y[train_indices], y[test_indices]
        
        # Train and evaluate
        clf = QuantumClassifier(
            n_qubits=config['n_qubits'],
            n_layers=config['n_layers'],
            feature_map=config['feature_map'],
            ansatz=config['ansatz']
        )
        
        clf.fit(
            X_train, y_train,
            epochs=config['epochs'],
            learning_rate=config['learning_rate'],
            verbose=False
        )
        
        accuracy = clf.score(X_test, y_test)
        fold_accuracies.append(accuracy)
        
        if verbose:
            print(f"  Fold {fold + 1} accuracy: {accuracy:.4f}")
    
    cv_results = {
        'n_folds': n_folds,
        'fold_accuracies': fold_accuracies,
        'mean_accuracy': np.mean(fold_accuracies),
        'std_accuracy': np.std(fold_accuracies)
    }
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"  CROSS-VALIDATION RESULTS")
        print(f"{'='*60}")
        print(f"  Mean Accuracy: {cv_results['mean_accuracy']:.4f} ± {cv_results['std_accuracy']:.4f}")
        print(f"  Fold Accuracies: {[f'{a:.4f}' for a in fold_accuracies]}")
    
    return cv_results


def test_training():
    """Test the training and evaluation module."""
    print("Testing Training & Evaluation Module...")
    print("=" * 60)
    
    # Run a quick experiment
    print("\n1. Running quick experiment...")
    results = run_experiment(
        dataset='moons',
        n_samples=60,
        n_layers=2,
        epochs=15,
        verbose=True
    )
    
    # Check results structure
    assert 'quantum' in results
    assert 'classical' in results
    assert 'comparison' in results
    
    print("\n2. Testing parameter study (2 values)...")
    study = parameter_study(
        parameter='n_layers',
        values=[1, 2],
        base_config={
            'dataset': 'moons',
            'n_samples': 40,
            'noise': 0.15,
            'n_qubits': 2,
            'n_layers': 1,
            'feature_map': 'angle',
            'ansatz': 'strongly_entangling',
            'epochs': 10,
            'learning_rate': 0.1,
            'optimizer': 'adam',
            'random_state': 42
        },
        verbose=True
    )
    
    assert len(study['accuracies']) == 2
    
    print("\n" + "=" * 60)
    print("Training & Evaluation tests passed! ✓")


if __name__ == "__main__":
    test_training()