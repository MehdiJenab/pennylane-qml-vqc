"""
Unit Tests for Training and Evaluation Module
"""

import pytest
import numpy as np
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.training import (
    ClassicalBaselines,
    evaluate_classifier,
    run_experiment,
    parameter_study,
    cross_validate
)
from src.classifier import QuantumClassifier
from src.data_utils import load_moons_dataset, preprocess_data


class TestClassicalBaselines:
    """Tests for classical baseline models."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample training data."""
        X, y = load_moons_dataset(n_samples=50, random_state=42)
        X_train, X_test, y_train, y_test, _ = preprocess_data(X, y, random_state=42)
        return X_train, X_test, y_train, y_test
    
    def test_initialization(self):
        """Test ClassicalBaselines initialization."""
        baselines = ClassicalBaselines(random_state=42)
        assert baselines.random_state == 42
        assert baselines.models == {}
    
    def test_fit_all(self, sample_data):
        """Test fitting all classical models."""
        X_train, _, y_train, _ = sample_data
        baselines = ClassicalBaselines(random_state=42)
        
        training_times = baselines.fit_all(X_train, y_train, verbose=False)
        
        assert len(baselines.models) == 4
        assert 'SVM (Linear)' in baselines.models
        assert 'SVM (RBF)' in baselines.models
        assert 'Logistic Regression' in baselines.models
        assert 'MLP' in baselines.models
        assert all(t > 0 for t in training_times.values())
    
    def test_evaluate_all(self, sample_data):
        """Test evaluating all classical models."""
        X_train, X_test, y_train, y_test = sample_data
        baselines = ClassicalBaselines(random_state=42)
        
        baselines.fit_all(X_train, y_train, verbose=False)
        results = baselines.evaluate_all(X_test, y_test, verbose=False)
        
        assert len(results) == 4
        for name, metrics in results.items():
            assert 'accuracy' in metrics
            assert 'precision' in metrics
            assert 'recall' in metrics
            assert 'f1' in metrics
            assert 0 <= metrics['accuracy'] <= 1
    
    def test_get_best_model(self, sample_data):
        """Test getting the best model."""
        X_train, X_test, y_train, y_test = sample_data
        baselines = ClassicalBaselines(random_state=42)
        
        baselines.fit_all(X_train, y_train, verbose=False)
        baselines.evaluate_all(X_test, y_test, verbose=False)
        
        best_name, best_acc = baselines.get_best_model()
        
        assert isinstance(best_name, str)
        assert 0 <= best_acc <= 1


class TestEvaluateClassifier:
    """Tests for classifier evaluation function."""
    
    @pytest.fixture
    def trained_classifier(self):
        """Create and train a classifier."""
        X, y = load_moons_dataset(n_samples=40, random_state=42)
        X_train, X_test, y_train, y_test, _ = preprocess_data(X, y, random_state=42)
        
        clf = QuantumClassifier(n_qubits=2, n_layers=1)
        clf.fit(X_train, y_train, epochs=5, verbose=False)
        
        return clf, X_test, y_test
    
    def test_evaluate_returns_metrics(self, trained_classifier):
        """Test that evaluate_classifier returns expected metrics."""
        clf, X_test, y_test = trained_classifier
        
        metrics = evaluate_classifier(clf, X_test, y_test)
        
        assert 'accuracy' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1' in metrics
        assert 'confusion_matrix' in metrics
    
    def test_metrics_in_valid_range(self, trained_classifier):
        """Test that metrics are in valid range."""
        clf, X_test, y_test = trained_classifier
        
        metrics = evaluate_classifier(clf, X_test, y_test)
        
        assert 0 <= metrics['accuracy'] <= 1
        assert 0 <= metrics['precision'] <= 1
        assert 0 <= metrics['recall'] <= 1
        assert 0 <= metrics['f1'] <= 1


class TestRunExperiment:
    """Tests for the main experiment runner."""
    
    def test_experiment_runs(self):
        """Test that run_experiment completes without error."""
        results = run_experiment(
            dataset='moons',
            n_samples=30,
            n_layers=1,
            epochs=3,
            verbose=False
        )
        
        assert results is not None
        assert 'quantum' in results
        assert 'classical' in results
        assert 'comparison' in results
    
    def test_experiment_config_stored(self):
        """Test that experiment config is stored."""
        results = run_experiment(
            dataset='moons',
            n_samples=30,
            n_layers=1,
            epochs=3,
            verbose=False
        )
        
        assert 'config' in results
        assert results['config']['dataset'] == 'moons'
        assert results['config']['n_samples'] == 30
    
    def test_experiment_quantum_results(self):
        """Test quantum results structure."""
        results = run_experiment(
            dataset='moons',
            n_samples=30,
            n_layers=1,
            epochs=3,
            verbose=False
        )
        
        quantum = results['quantum']
        assert 'metrics' in quantum
        assert 'training_time' in quantum
        assert 'n_params' in quantum
        assert 'training_history' in quantum
    
    def test_experiment_classical_results(self):
        """Test classical results structure."""
        results = run_experiment(
            dataset='moons',
            n_samples=30,
            n_layers=1,
            epochs=3,
            verbose=False
        )
        
        classical = results['classical']
        assert 'models' in classical
        assert 'training_times' in classical
        assert 'best_model' in classical
    
    def test_experiment_comparison(self):
        """Test comparison results structure."""
        results = run_experiment(
            dataset='moons',
            n_samples=30,
            n_layers=1,
            epochs=3,
            verbose=False
        )
        
        comparison = results['comparison']
        assert 'quantum_accuracy' in comparison
        assert 'best_classical_accuracy' in comparison
        assert 'accuracy_difference' in comparison
    
    def test_circles_dataset(self):
        """Test experiment with circles dataset."""
        results = run_experiment(
            dataset='circles',
            n_samples=30,
            n_layers=1,
            epochs=3,
            verbose=False
        )
        
        assert results['config']['dataset'] == 'circles'
    
    def test_invalid_dataset(self):
        """Test that invalid dataset raises error."""
        with pytest.raises(ValueError):
            run_experiment(dataset='invalid', n_samples=30, epochs=1, verbose=False)


class TestParameterStudy:
    """Tests for parameter study function."""
    
    def test_parameter_study_runs(self):
        """Test that parameter study completes."""
        study = parameter_study(
            parameter='n_layers',
            values=[1, 2],
            base_config={
                'dataset': 'moons',
                'n_samples': 20,
                'noise': 0.15,
                'n_qubits': 2,
                'n_layers': 1,
                'feature_map': 'angle',
                'ansatz': 'basic',
                'epochs': 3,
                'learning_rate': 0.1,
                'optimizer': 'adam',
                'random_state': 42
            },
            verbose=False
        )
        
        assert len(study['accuracies']) == 2
        assert len(study['training_times']) == 2
    
    def test_parameter_study_structure(self):
        """Test parameter study results structure."""
        study = parameter_study(
            parameter='epochs',
            values=[2, 4],
            base_config={
                'dataset': 'moons',
                'n_samples': 20,
                'noise': 0.15,
                'n_qubits': 2,
                'n_layers': 1,
                'feature_map': 'angle',
                'ansatz': 'basic',
                'epochs': 2,
                'learning_rate': 0.1,
                'optimizer': 'adam',
                'random_state': 42
            },
            verbose=False
        )
        
        assert 'parameter' in study
        assert 'values' in study
        assert 'accuracies' in study
        assert 'training_times' in study
        assert 'full_results' in study


class TestCrossValidation:
    """Tests for cross-validation function."""
    
    def test_cross_validate_runs(self):
        """Test that cross-validation completes."""
        cv_results = cross_validate(
            n_folds=2,
            config={
                'n_qubits': 2,
                'n_layers': 1,
                'feature_map': 'angle',
                'ansatz': 'basic',
                'epochs': 3,
                'learning_rate': 0.1
            },
            verbose=False
        )
        
        assert cv_results is not None
    
    def test_cross_validate_structure(self):
        """Test cross-validation results structure."""
        cv_results = cross_validate(
            n_folds=2,
            config={
                'n_qubits': 2,
                'n_layers': 1,
                'feature_map': 'angle',
                'ansatz': 'basic',
                'epochs': 3,
                'learning_rate': 0.1
            },
            verbose=False
        )
        
        assert 'n_folds' in cv_results
        assert 'fold_accuracies' in cv_results
        assert 'mean_accuracy' in cv_results
        assert 'std_accuracy' in cv_results
        assert len(cv_results['fold_accuracies']) == 2
    
    def test_cross_validate_metrics(self):
        """Test that CV metrics are valid."""
        cv_results = cross_validate(
            n_folds=2,
            config={
                'n_qubits': 2,
                'n_layers': 1,
                'feature_map': 'angle',
                'ansatz': 'basic',
                'epochs': 3,
                'learning_rate': 0.1
            },
            verbose=False
        )
        
        assert 0 <= cv_results['mean_accuracy'] <= 1
        assert cv_results['std_accuracy'] >= 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
