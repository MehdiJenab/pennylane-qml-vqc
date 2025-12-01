"""
Data Utilities for Quantum Classifier
=====================================

This module provides functions for loading, preprocessing, and visualizing
datasets suitable for quantum classification experiments.

We use 2D datasets to enable visualization of decision boundaries:
- make_moons: Non-linearly separable crescents (good for showing quantum advantage)
- make_circles: Concentric circles (radially separable)

Both datasets are challenging for linear classifiers but can be solved
by quantum classifiers with appropriate feature maps.
"""

import numpy as np
from sklearn.datasets import make_moons, make_circles
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
from typing import Tuple, Optional


def load_moons_dataset(
    n_samples: int = 200,
    noise: float = 0.15,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load the moons dataset - two interleaving half circles.
    
    This dataset is non-linearly separable, making it a good test case
    for demonstrating the power of quantum feature maps that can create
    non-linear decision boundaries.
    
    Parameters
    ----------
    n_samples : int, default=200
        Total number of samples to generate (split evenly between classes)
    noise : float, default=0.15
        Standard deviation of Gaussian noise added to the data
    random_state : int, default=42
        Random seed for reproducibility
        
    Returns
    -------
    X : ndarray of shape (n_samples, 2)
        Feature matrix with 2D coordinates
    y : ndarray of shape (n_samples,)
        Binary labels (0 or 1)
        
    Example
    -------
    >>> X, y = load_moons_dataset(n_samples=100, noise=0.1)
    >>> print(X.shape, y.shape)
    (100, 2) (100,)
    """
    X, y = make_moons(n_samples=n_samples, noise=noise, random_state=random_state)
    return X, y


def load_circles_dataset(
    n_samples: int = 200,
    noise: float = 0.1,
    factor: float = 0.5,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load the circles dataset - two concentric circles.
    
    This dataset is radially separable, requiring a non-linear transformation
    to classify correctly. Quantum feature maps with entanglement can
    naturally capture this radial structure.
    
    Parameters
    ----------
    n_samples : int, default=200
        Total number of samples to generate
    noise : float, default=0.1
        Standard deviation of Gaussian noise added to the data
    factor : float, default=0.5
        Scale factor between inner and outer circle (0 < factor < 1)
    random_state : int, default=42
        Random seed for reproducibility
        
    Returns
    -------
    X : ndarray of shape (n_samples, 2)
        Feature matrix with 2D coordinates
    y : ndarray of shape (n_samples,)
        Binary labels (0 for inner circle, 1 for outer circle)
    """
    X, y = make_circles(
        n_samples=n_samples, 
        noise=noise, 
        factor=factor, 
        random_state=random_state
    )
    return X, y


def preprocess_data(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    scale_range: Tuple[float, float] = (0, np.pi),
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, MinMaxScaler]:
    """
    Preprocess data for quantum classification.
    
    This function performs two key operations:
    1. Scales features to [0, π] range - suitable for rotation gate encoding
    2. Splits data into training and test sets
    
    Why scale to [0, π]?
    -------------------
    Quantum feature maps typically use rotation gates (RX, RY, RZ) to encode
    classical data. These gates have period 2π, so scaling to [0, π] uses
    half the rotation range, avoiding wraparound issues while maintaining
    good expressivity.
    
    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        Feature matrix
    y : ndarray of shape (n_samples,)
        Labels
    test_size : float, default=0.2
        Fraction of data to use for testing
    scale_range : tuple, default=(0, π)
        Range to scale features to
    random_state : int, default=42
        Random seed for reproducibility
        
    Returns
    -------
    X_train : ndarray
        Scaled training features
    X_test : ndarray
        Scaled test features
    y_train : ndarray
        Training labels
    y_test : ndarray
        Test labels
    scaler : MinMaxScaler
        Fitted scaler (save for inference on new data)
    """
    # Split first, then scale (to avoid data leakage)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Scale features to the specified range
    scaler = MinMaxScaler(feature_range=scale_range)
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    return X_train, X_test, y_train, y_test, scaler


def convert_labels_to_quantum(y: np.ndarray) -> np.ndarray:
    """
    Convert binary labels from {0, 1} to {-1, +1}.
    
    This conversion is useful when using expectation values of Pauli-Z
    as the classifier output, since ⟨Z⟩ ∈ [-1, +1].
    
    Parameters
    ----------
    y : ndarray
        Binary labels in {0, 1}
        
    Returns
    -------
    y_quantum : ndarray
        Labels converted to {-1, +1}
    """
    return 2 * y - 1


def convert_labels_from_quantum(y_quantum: np.ndarray) -> np.ndarray:
    """
    Convert labels from {-1, +1} back to {0, 1}.
    
    Parameters
    ----------
    y_quantum : ndarray
        Labels in {-1, +1}
        
    Returns
    -------
    y : ndarray
        Binary labels in {0, 1}
    """
    return ((y_quantum + 1) / 2).astype(int)


def visualize_dataset(
    X: np.ndarray,
    y: np.ndarray,
    title: str = "Dataset Visualization",
    figsize: Tuple[int, int] = (8, 6),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Visualize a 2D dataset with binary labels.
    
    Parameters
    ----------
    X : ndarray of shape (n_samples, 2)
        Feature matrix
    y : ndarray of shape (n_samples,)
        Binary labels
    title : str, default="Dataset Visualization"
        Plot title
    figsize : tuple, default=(8, 6)
        Figure size in inches
    save_path : str, optional
        If provided, save figure to this path
        
    Returns
    -------
    fig : matplotlib.figure.Figure
        The created figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Plot each class with different colors
    colors = ['#FF6B6B', '#4ECDC4']  # Red and teal
    markers = ['o', 's']  # Circle and square
    labels = ['Class 0', 'Class 1']
    
    for class_idx in [0, 1]:
        mask = y == class_idx
        ax.scatter(
            X[mask, 0], X[mask, 1],
            c=colors[class_idx],
            marker=markers[class_idx],
            label=labels[class_idx],
            edgecolors='white',
            linewidth=0.5,
            s=60,
            alpha=0.8
        )
    
    ax.set_xlabel('Feature 1', fontsize=12)
    ax.set_ylabel('Feature 2', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Equal aspect ratio for proper visualization
    ax.set_aspect('equal', adjustable='box')
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")
    
    return fig


def get_dataset_summary(X: np.ndarray, y: np.ndarray) -> dict:
    """
    Get a summary of dataset statistics.
    
    Parameters
    ----------
    X : ndarray
        Feature matrix
    y : ndarray
        Labels
        
    Returns
    -------
    summary : dict
        Dictionary containing dataset statistics
    """
    unique, counts = np.unique(y, return_counts=True)
    
    summary = {
        'n_samples': len(y),
        'n_features': X.shape[1],
        'class_distribution': dict(zip(unique.astype(int), counts)),
        'feature_ranges': {
            f'feature_{i}': (X[:, i].min(), X[:, i].max())
            for i in range(X.shape[1])
        },
        'feature_means': X.mean(axis=0).tolist(),
        'feature_stds': X.std(axis=0).tolist()
    }
    
    return summary


# Quick test function
def test_data_utils():
    """
    Quick test to verify all data utilities work correctly.
    """
    print("Testing data utilities...")
    print("=" * 50)
    
    # Test moons dataset
    print("\n1. Loading moons dataset...")
    X_moons, y_moons = load_moons_dataset(n_samples=100)
    print(f"   Shape: X={X_moons.shape}, y={y_moons.shape}")
    
    # Test circles dataset
    print("\n2. Loading circles dataset...")
    X_circles, y_circles = load_circles_dataset(n_samples=100)
    print(f"   Shape: X={X_circles.shape}, y={y_circles.shape}")
    
    # Test preprocessing
    print("\n3. Preprocessing data...")
    X_train, X_test, y_train, y_test, scaler = preprocess_data(X_moons, y_moons)
    print(f"   Train: X={X_train.shape}, y={y_train.shape}")
    print(f"   Test:  X={X_test.shape}, y={y_test.shape}")
    print(f"   Feature range: [{X_train.min():.3f}, {X_train.max():.3f}]")
    
    # Test label conversion
    print("\n4. Testing label conversion...")
    y_q = convert_labels_to_quantum(y_train)
    y_back = convert_labels_from_quantum(y_q)
    assert np.allclose(y_train, y_back), "Label conversion failed!"
    print(f"   Original labels: {np.unique(y_train)}")
    print(f"   Quantum labels:  {np.unique(y_q)}")
    
    # Get dataset summary
    print("\n5. Dataset summary:")
    summary = get_dataset_summary(X_train, y_train)
    print(f"   Samples: {summary['n_samples']}")
    print(f"   Features: {summary['n_features']}")
    print(f"   Class distribution: {summary['class_distribution']}")
    
    print("\n" + "=" * 50)
    print("All tests passed! ✓")
    
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    test_data_utils()
