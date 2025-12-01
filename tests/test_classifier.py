"""
Unit Tests for Quantum Classifier
"""

import pytest
import numpy as np
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pennylane as qml
from src.classifier import QuantumClassifier
from src.data_utils import load_moons_dataset, preprocess_data
from src.feature_maps import AngleEncoding, ZZFeatureMap
from src.ansatz import StronglyEntanglingAnsatz, BasicAnsatz


class TestClassifierInitialization:
    """Tests for classifier initialization."""
    
    def test_basic_initialization(self):
        """Test basic initialization."""
        clf = QuantumClassifier(n_qubits=2, n_layers=2)
        assert clf.n_qubits == 2
        assert clf.n_layers == 2
        assert clf.params is not None
    
    def test_string_feature_maps(self):
        """Test initialization with string feature maps."""
        for fm in ['angle', 'zz', 'iqp']:
            clf = QuantumClassifier(n_qubits=2, feature_map=fm)
            assert clf.feature_map is not None
    
    def test_string_ansatze(self):
        """Test initialization with string ansätze."""
        for ansatz in ['basic', 'strongly_entangling', 'hardware_efficient']:
            clf = QuantumClassifier(n_qubits=2, ansatz=ansatz)
            assert clf.ansatz is not None
    
    def test_custom_feature_map(self):
        """Test initialization with custom feature map object."""
        custom_fm = ZZFeatureMap(n_qubits=2, n_layers=2)
        clf = QuantumClassifier(n_qubits=2, feature_map=custom_fm)
        assert clf.feature_map == custom_fm
    
    def test_custom_ansatz(self):
        """Test initialization with custom ansatz object."""
        custom_ansatz = BasicAnsatz(n_qubits=2, n_layers=3)
        clf = QuantumClassifier(n_qubits=2, ansatz=custom_ansatz)
        assert clf.ansatz == custom_ansatz
    
    def test_invalid_feature_map(self):
        """Test that invalid feature map raises error."""
        with pytest.raises(ValueError):
            QuantumClassifier(n_qubits=2, feature_map='invalid')
    
    def test_invalid_ansatz(self):
        """Test that invalid ansatz raises error."""
        with pytest.raises(ValueError):
            QuantumClassifier(n_qubits=2, ansatz='invalid')
    
    def test_summary(self):
        """Test summary method."""
        clf = QuantumClassifier(n_qubits=2, n_layers=2)
        summary = clf.summary()
        
        assert 'n_qubits' in summary
        assert 'n_layers' in summary
        assert 'n_params' in summary
        assert 'is_fitted' in summary
        assert summary['is_fitted'] == False


class TestClassifierPrediction:
    """Tests for classifier prediction methods."""
    
    @pytest.fixture
    def classifier(self):
        """Create a classifier for testing."""
        return QuantumClassifier(n_qubits=2, n_layers=1)
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing."""
        X = np.array([[0.5, 1.0], [1.5, 0.5], [0.3, 0.8]])
        y = np.array([0, 1, 0])
        return X, y
    
    def test_predict_shape(self, classifier, sample_data):
        """Test that predict returns correct shape."""
        X, _ = sample_data
        predictions = classifier.predict(X)
        assert predictions.shape == (len(X),)
    
    def test_predict_values(self, classifier, sample_data):
        """Test that predictions are binary."""
        X, _ = sample_data
        predictions = classifier.predict(X)
        assert all(p in [0, 1] for p in predictions)
    
    def test_predict_proba_shape(self, classifier, sample_data):
        """Test that predict_proba returns correct shape."""
        X, _ = sample_data
        proba = classifier.predict_proba(X)
        assert proba.shape == (len(X), 2)
    
    def test_predict_proba_sums_to_one(self, classifier, sample_data):
        """Test that probabilities sum to 1."""
        X, _ = sample_data
        proba = classifier.predict_proba(X)
        for row in proba:
            assert np.isclose(sum(row), 1.0)
    
    def test_predict_proba_range(self, classifier, sample_data):
        """Test that probabilities are in [0, 1]."""
        X, _ = sample_data
        proba = classifier.predict_proba(X)
        assert np.all(proba >= 0)
        assert np.all(proba <= 1)
    
    def test_score(self, classifier, sample_data):
        """Test score method."""
        X, y = sample_data
        score = classifier.score(X, y)
        assert 0 <= score <= 1


class TestClassifierTraining:
    """Tests for classifier training."""
    
    @pytest.fixture
    def training_data(self):
        """Create training data."""
        X, y = load_moons_dataset(n_samples=30, noise=0.15, random_state=42)
        X_train, X_test, y_train, y_test, _ = preprocess_data(
            X, y, test_size=0.3, random_state=42
        )
        return X_train, X_test, y_train, y_test
    
    def test_fit_runs(self, training_data):
        """Test that fit runs without error."""
        X_train, _, y_train, _ = training_data
        clf = QuantumClassifier(n_qubits=2, n_layers=1)
        
        # Just a few epochs to test it runs
        clf.fit(X_train, y_train, epochs=2, verbose=False)
        
        assert clf._is_fitted == True
    
    def test_fit_updates_params(self, training_data):
        """Test that fit updates parameters."""
        X_train, _, y_train, _ = training_data
        clf = QuantumClassifier(n_qubits=2, n_layers=1)
        
        initial_params = clf.params.copy()
        clf.fit(X_train, y_train, epochs=3, verbose=False)
        
        # Params should change after training
        assert not np.allclose(initial_params, clf.params)
    
    def test_fit_records_history(self, training_data):
        """Test that fit records training history."""
        X_train, _, y_train, _ = training_data
        clf = QuantumClassifier(n_qubits=2, n_layers=1)
        
        clf.fit(X_train, y_train, epochs=5, verbose=False)
        
        assert len(clf.training_history['loss']) == 5
        assert len(clf.training_history['accuracy']) == 5
    
    def test_fit_with_validation(self, training_data):
        """Test fit with validation data."""
        X_train, X_test, y_train, y_test = training_data
        clf = QuantumClassifier(n_qubits=2, n_layers=1)
        
        clf.fit(
            X_train, y_train,
            epochs=3,
            X_val=X_test,
            y_val=y_test,
            verbose=False
        )
        
        assert len(clf.training_history['val_loss']) == 3
        assert len(clf.training_history['val_accuracy']) == 3
    
    def test_different_optimizers(self, training_data):
        """Test different optimizers."""
        X_train, _, y_train, _ = training_data
        
        for opt in ['sgd', 'adam', 'nesterov']:
            clf = QuantumClassifier(n_qubits=2, n_layers=1)
            clf.fit(X_train, y_train, epochs=2, optimizer=opt, verbose=False)
            assert clf._is_fitted
    
    def test_different_loss_functions(self, training_data):
        """Test different loss functions."""
        X_train, _, y_train, _ = training_data
        
        for loss in ['mse', 'cross_entropy']:
            clf = QuantumClassifier(n_qubits=2, n_layers=1)
            clf.fit(X_train, y_train, epochs=2, loss=loss, verbose=False)
            assert clf._is_fitted
    
    def test_invalid_optimizer(self, training_data):
        """Test that invalid optimizer raises error."""
        X_train, _, y_train, _ = training_data
        clf = QuantumClassifier(n_qubits=2, n_layers=1)
        
        with pytest.raises(ValueError):
            clf.fit(X_train, y_train, epochs=1, optimizer='invalid', verbose=False)
    
    def test_invalid_loss(self, training_data):
        """Test that invalid loss raises error."""
        X_train, _, y_train, _ = training_data
        clf = QuantumClassifier(n_qubits=2, n_layers=1)
        
        with pytest.raises(ValueError):
            clf.fit(X_train, y_train, epochs=1, loss='invalid', verbose=False)
    
    def test_batch_training(self, training_data):
        """Test mini-batch training."""
        X_train, _, y_train, _ = training_data
        clf = QuantumClassifier(n_qubits=2, n_layers=1)
        
        clf.fit(X_train, y_train, epochs=2, batch_size=5, verbose=False)
        assert clf._is_fitted


class TestClassifierParams:
    """Tests for parameter get/set methods."""
    
    def test_get_params(self):
        """Test get_params method."""
        clf = QuantumClassifier(n_qubits=2, n_layers=1)
        params = clf.get_params()
        assert params is not None
        assert params.shape == clf.params.shape
    
    def test_set_params(self):
        """Test set_params method."""
        clf = QuantumClassifier(n_qubits=2, n_layers=1)
        
        new_params = np.zeros_like(clf.params)
        clf.set_params(new_params)
        
        assert np.allclose(clf.params, new_params)


class TestClassifierCircuit:
    """Tests for circuit visualization."""
    
    def test_draw_circuit(self):
        """Test draw_circuit method."""
        clf = QuantumClassifier(n_qubits=2, n_layers=1)
        x = np.array([0.5, 1.0])
        
        circuit_str = clf.draw_circuit(x)
        
        assert isinstance(circuit_str, str)
        assert len(circuit_str) > 0
    
    def test_draw_circuit_without_input(self):
        """Test draw_circuit with random input."""
        clf = QuantumClassifier(n_qubits=2, n_layers=1)
        
        circuit_str = clf.draw_circuit()
        
        assert isinstance(circuit_str, str)


class TestClassifierIntegration:
    """Integration tests for the full classifier workflow."""
    
    def test_full_workflow(self):
        """Test complete training and prediction workflow."""
        # Load data
        X, y = load_moons_dataset(n_samples=40, noise=0.15, random_state=42)
        X_train, X_test, y_train, y_test, _ = preprocess_data(
            X, y, test_size=0.3, random_state=42
        )
        
        # Create and train classifier
        clf = QuantumClassifier(
            n_qubits=2,
            feature_map='zz',
            ansatz='strongly_entangling',
            n_layers=2
        )
        
        clf.fit(
            X_train, y_train,
            epochs=5,
            learning_rate=0.1,
            verbose=False
        )
        
        # Make predictions
        predictions = clf.predict(X_test)
        probabilities = clf.predict_proba(X_test)
        accuracy = clf.score(X_test, y_test)
        
        # Verify outputs
        assert len(predictions) == len(X_test)
        assert probabilities.shape == (len(X_test), 2)
        assert 0 <= accuracy <= 1
        assert clf._is_fitted


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
