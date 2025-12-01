"""
Unit Tests for Data Utilities
"""

import pytest
import numpy as np
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data_utils import (
    load_moons_dataset,
    load_circles_dataset,
    preprocess_data,
    convert_labels_to_quantum,
    convert_labels_from_quantum,
    get_dataset_summary
)


class TestDataLoading:
    """Tests for dataset loading functions."""
    
    def test_moons_shape(self):
        """Test that moons dataset has correct shape."""
        X, y = load_moons_dataset(n_samples=100)
        assert X.shape == (100, 2), f"Expected (100, 2), got {X.shape}"
        assert y.shape == (100,), f"Expected (100,), got {y.shape}"
    
    def test_circles_shape(self):
        """Test that circles dataset has correct shape."""
        X, y = load_circles_dataset(n_samples=100)
        assert X.shape == (100, 2), f"Expected (100, 2), got {X.shape}"
        assert y.shape == (100,), f"Expected (100,), got {y.shape}"
    
    def test_binary_labels(self):
        """Test that labels are binary (0 or 1)."""
        X, y = load_moons_dataset(n_samples=100)
        assert set(np.unique(y)) == {0, 1}, f"Labels should be {{0, 1}}, got {set(np.unique(y))}"
    
    def test_reproducibility(self):
        """Test that same random state produces same data."""
        X1, y1 = load_moons_dataset(n_samples=50, random_state=42)
        X2, y2 = load_moons_dataset(n_samples=50, random_state=42)
        assert np.allclose(X1, X2), "Same random state should produce same data"
        assert np.array_equal(y1, y2), "Same random state should produce same labels"


class TestPreprocessing:
    """Tests for preprocessing functions."""
    
    def test_scaling_range(self):
        """Test that data is scaled to [0, π]."""
        X, y = load_moons_dataset(n_samples=100)
        X_train, X_test, _, _, _ = preprocess_data(X, y)
        
        assert X_train.min() >= 0, f"Min should be >= 0, got {X_train.min()}"
        assert X_train.max() <= np.pi, f"Max should be <= π, got {X_train.max()}"
    
    def test_train_test_split(self):
        """Test that train/test split has correct sizes."""
        X, y = load_moons_dataset(n_samples=100)
        X_train, X_test, y_train, y_test, _ = preprocess_data(X, y, test_size=0.2)
        
        assert len(X_train) == 80, f"Expected 80 training samples, got {len(X_train)}"
        assert len(X_test) == 20, f"Expected 20 test samples, got {len(X_test)}"
    
    def test_stratification(self):
        """Test that class distribution is preserved in split."""
        X, y = load_moons_dataset(n_samples=100)
        X_train, X_test, y_train, y_test, _ = preprocess_data(X, y, test_size=0.2)
        
        # Check that both classes are present in both sets
        assert len(np.unique(y_train)) == 2, "Both classes should be in training set"
        assert len(np.unique(y_test)) == 2, "Both classes should be in test set"


class TestLabelConversion:
    """Tests for label conversion functions."""
    
    def test_to_quantum(self):
        """Test conversion from {0, 1} to {-1, +1}."""
        y = np.array([0, 1, 0, 1])
        y_q = convert_labels_to_quantum(y)
        expected = np.array([-1, 1, -1, 1])
        assert np.array_equal(y_q, expected), f"Expected {expected}, got {y_q}"
    
    def test_from_quantum(self):
        """Test conversion from {-1, +1} to {0, 1}."""
        y_q = np.array([-1, 1, -1, 1])
        y = convert_labels_from_quantum(y_q)
        expected = np.array([0, 1, 0, 1])
        assert np.array_equal(y, expected), f"Expected {expected}, got {y}"
    
    def test_round_trip(self):
        """Test that conversion is reversible."""
        y_original = np.array([0, 1, 1, 0, 1])
        y_q = convert_labels_to_quantum(y_original)
        y_back = convert_labels_from_quantum(y_q)
        assert np.array_equal(y_original, y_back), "Round trip should preserve labels"


class TestDatasetSummary:
    """Tests for dataset summary function."""
    
    def test_summary_keys(self):
        """Test that summary contains expected keys."""
        X, y = load_moons_dataset(n_samples=100)
        summary = get_dataset_summary(X, y)
        
        expected_keys = ['n_samples', 'n_features', 'class_distribution', 
                        'feature_ranges', 'feature_means', 'feature_stds']
        for key in expected_keys:
            assert key in summary, f"Summary should contain '{key}'"
    
    def test_summary_values(self):
        """Test that summary values are correct."""
        X, y = load_moons_dataset(n_samples=100)
        summary = get_dataset_summary(X, y)
        
        assert summary['n_samples'] == 100
        assert summary['n_features'] == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])