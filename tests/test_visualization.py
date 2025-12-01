"""
Unit Tests for Visualization Module
"""

import pytest
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for testing
import matplotlib.pyplot as plt
import sys
from pathlib import Path
import tempfile
import os

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.visualization import (
    plot_decision_boundary,
    plot_training_history,
    plot_confusion_matrix,
    plot_parameter_study,
    plot_comparison_summary,
    plot_dataset,
    plot_multiple_training_runs,
    create_full_report
)
from src.data_utils import load_moons_dataset, preprocess_data
from src.classifier import QuantumClassifier
from src.training import run_experiment


@pytest.fixture
def sample_data():
    """Create sample data for testing."""
    X, y = load_moons_dataset(n_samples=40, random_state=42)
    X_train, X_test, y_train, y_test, _ = preprocess_data(X, y, random_state=42)
    return X_train, X_test, y_train, y_test


@pytest.fixture
def trained_classifier(sample_data):
    """Create and train a classifier."""
    X_train, _, y_train, _ = sample_data
    clf = QuantumClassifier(n_qubits=2, n_layers=1)
    clf.fit(X_train, y_train, epochs=3, verbose=False)
    return clf


@pytest.fixture
def sample_history():
    """Create sample training history."""
    return {
        'loss': [0.5, 0.4, 0.3, 0.25, 0.2],
        'accuracy': [0.6, 0.7, 0.75, 0.8, 0.85],
        'val_loss': [0.55, 0.45, 0.35, 0.3, 0.25],
        'val_accuracy': [0.55, 0.65, 0.7, 0.75, 0.8]
    }


class TestPlotDataset:
    """Tests for dataset plotting."""
    
    def test_plot_dataset_runs(self, sample_data):
        """Test that plot_dataset creates a figure."""
        X_train, _, y_train, _ = sample_data
        fig = plot_dataset(X_train, y_train)
        
        assert fig is not None
        assert isinstance(fig, plt.Figure)
        plt.close(fig)
    
    def test_plot_dataset_with_title(self, sample_data):
        """Test dataset plot with custom title."""
        X_train, _, y_train, _ = sample_data
        fig = plot_dataset(X_train, y_train, title="Custom Title")
        
        assert fig is not None
        plt.close(fig)
    
    def test_plot_dataset_save(self, sample_data):
        """Test saving dataset plot."""
        X_train, _, y_train, _ = sample_data
        
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            fig = plot_dataset(X_train, y_train, save_path=f.name)
            assert os.path.exists(f.name)
            os.unlink(f.name)
        
        plt.close(fig)


class TestPlotDecisionBoundary:
    """Tests for decision boundary plotting."""
    
    def test_plot_decision_boundary_runs(self, sample_data, trained_classifier):
        """Test that decision boundary plot works."""
        _, X_test, _, y_test = sample_data
        fig = plot_decision_boundary(
            trained_classifier, X_test, y_test, resolution=10
        )
        
        assert fig is not None
        assert isinstance(fig, plt.Figure)
        plt.close(fig)
    
    def test_plot_decision_boundary_resolution(self, sample_data, trained_classifier):
        """Test different resolutions."""
        _, X_test, _, y_test = sample_data
        
        for resolution in [5, 10, 20]:
            fig = plot_decision_boundary(
                trained_classifier, X_test, y_test, resolution=resolution
            )
            plt.close(fig)
    
    def test_plot_decision_boundary_no_data(self, sample_data, trained_classifier):
        """Test plotting without data overlay."""
        _, X_test, _, y_test = sample_data
        fig = plot_decision_boundary(
            trained_classifier, X_test, y_test,
            resolution=10, show_data=False
        )
        
        assert fig is not None
        plt.close(fig)


class TestPlotTrainingHistory:
    """Tests for training history plotting."""
    
    def test_plot_training_history_runs(self, sample_history):
        """Test that training history plot works."""
        fig = plot_training_history(sample_history)
        
        assert fig is not None
        assert isinstance(fig, plt.Figure)
        plt.close(fig)
    
    def test_plot_training_history_no_validation(self):
        """Test plotting without validation data."""
        history = {
            'loss': [0.5, 0.4, 0.3],
            'accuracy': [0.6, 0.7, 0.8],
            'val_loss': [],
            'val_accuracy': []
        }
        fig = plot_training_history(history)
        
        assert fig is not None
        plt.close(fig)
    
    def test_plot_training_history_save(self, sample_history):
        """Test saving training history plot."""
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            fig = plot_training_history(sample_history, save_path=f.name)
            assert os.path.exists(f.name)
            os.unlink(f.name)
        
        plt.close(fig)


class TestPlotConfusionMatrix:
    """Tests for confusion matrix plotting."""
    
    def test_plot_confusion_matrix_runs(self):
        """Test that confusion matrix plot works."""
        y_true = np.array([0, 0, 1, 1, 0, 1])
        y_pred = np.array([0, 1, 1, 1, 0, 0])
        
        fig = plot_confusion_matrix(y_true, y_pred)
        
        assert fig is not None
        assert isinstance(fig, plt.Figure)
        plt.close(fig)
    
    def test_plot_confusion_matrix_perfect(self):
        """Test confusion matrix with perfect predictions."""
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 0, 1, 1])
        
        fig = plot_confusion_matrix(y_true, y_pred)
        
        assert fig is not None
        plt.close(fig)


class TestPlotParameterStudy:
    """Tests for parameter study plotting."""
    
    def test_plot_parameter_study_runs(self):
        """Test that parameter study plot works."""
        study_results = {
            'parameter': 'n_layers',
            'values': [1, 2, 3],
            'accuracies': [0.7, 0.8, 0.85],
            'training_times': [5.0, 10.0, 15.0]
        }
        
        fig = plot_parameter_study(study_results)
        
        assert fig is not None
        assert isinstance(fig, plt.Figure)
        plt.close(fig)


class TestPlotComparisonSummary:
    """Tests for comparison summary plotting."""
    
    def test_plot_comparison_summary_runs(self):
        """Test that comparison summary plot works."""
        results = {
            'quantum': {
                'metrics': {'accuracy': 0.85},
                'training_time': 30.0
            },
            'classical': {
                'models': {
                    'SVM': {'accuracy': 0.80},
                    'Logistic Regression': {'accuracy': 0.75}
                },
                'training_times': {
                    'SVM': 0.1,
                    'Logistic Regression': 0.05
                }
            }
        }
        
        fig = plot_comparison_summary(results)
        
        assert fig is not None
        assert isinstance(fig, plt.Figure)
        plt.close(fig)


class TestPlotMultipleTrainingRuns:
    """Tests for multiple training runs plotting."""
    
    def test_plot_multiple_runs(self):
        """Test plotting multiple training runs."""
        histories = [
            {'accuracy': [0.6, 0.7, 0.8], 'loss': [0.5, 0.4, 0.3]},
            {'accuracy': [0.5, 0.65, 0.75], 'loss': [0.6, 0.45, 0.35]}
        ]
        labels = ['Run 1', 'Run 2']
        
        fig = plot_multiple_training_runs(histories, labels, metric='accuracy')
        
        assert fig is not None
        plt.close(fig)
    
    def test_plot_multiple_runs_loss(self):
        """Test plotting loss metric."""
        histories = [
            {'accuracy': [0.6, 0.7, 0.8], 'loss': [0.5, 0.4, 0.3]},
            {'accuracy': [0.5, 0.65, 0.75], 'loss': [0.6, 0.45, 0.35]}
        ]
        labels = ['Run 1', 'Run 2']
        
        fig = plot_multiple_training_runs(histories, labels, metric='loss')
        
        assert fig is not None
        plt.close(fig)


class TestCreateFullReport:
    """Tests for full report creation."""
    
    def test_create_full_report(self, sample_data):
        """Test creating a full visualization report."""
        X_train, X_test, y_train, y_test = sample_data
        
        # Run a quick experiment
        results = run_experiment(
            n_samples=30, n_layers=1, epochs=3, verbose=False
        )
        
        with tempfile.TemporaryDirectory() as tmpdir:
            saved_files = create_full_report(
                results,
                X_train, y_train,
                X_test, y_test,
                save_dir=tmpdir,
                prefix="test"
            )
            
            # Check that files were created
            assert len(saved_files) > 0
            for name, path in saved_files.items():
                assert os.path.exists(path), f"Missing file: {path}"
        
        plt.close('all')


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
