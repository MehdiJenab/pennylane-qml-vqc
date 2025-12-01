"""
Visualization Module
====================

This module provides publication-quality visualizations for:
- Decision boundaries (quantum vs classical comparison)
- Training curves (loss and accuracy over epochs)
- Circuit diagrams
- Dataset visualizations
- Parameter study results
- Confusion matrices

All plots use a consistent style suitable for papers and portfolios.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from typing import Optional, Dict, List, Tuple, Union
import warnings

# Set consistent style
plt.style.use('seaborn-v0_8-whitegrid')

# Color palette
COLORS = {
    'class_0': '#FF6B6B',      # Coral red
    'class_1': '#4ECDC4',      # Teal
    'quantum': '#9B59B6',      # Purple
    'classical': '#3498DB',    # Blue
    'background_0': '#FFE5E5', # Light red
    'background_1': '#E5F9F7', # Light teal
    'grid': '#CCCCCC',
    'text': '#2C3E50'
}


def plot_decision_boundary(
    classifier,
    X: np.ndarray,
    y: np.ndarray,
    title: str = "Decision Boundary",
    resolution: int = 50,
    figsize: Tuple[int, int] = (8, 6),
    show_data: bool = True,
    ax: Optional[plt.Axes] = None,
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot the decision boundary of a classifier.
    
    Parameters
    ----------
    classifier : object
        Trained classifier with predict() method
    X : ndarray of shape (n_samples, 2)
        Feature data (must be 2D for visualization)
    y : ndarray of shape (n_samples,)
        Labels
    title : str, default="Decision Boundary"
        Plot title
    resolution : int, default=50
        Grid resolution for boundary
    figsize : tuple, default=(8, 6)
        Figure size
    show_data : bool, default=True
        Whether to overlay data points
    ax : matplotlib.axes.Axes, optional
        Axes to plot on (creates new figure if None)
    save_path : str, optional
        Path to save the figure
        
    Returns
    -------
    fig : matplotlib.figure.Figure
        The created figure
    """
    if X.shape[1] != 2:
        raise ValueError("Decision boundary plot requires 2D data")
    
    # Create figure if needed
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    
    # Create mesh grid
    x_min, x_max = X[:, 0].min() - 0.2, X[:, 0].max() + 0.2
    y_min, y_max = X[:, 1].min() - 0.2, X[:, 1].max() + 0.2
    
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, resolution),
        np.linspace(y_min, y_max, resolution)
    )
    
    # Get predictions for grid
    grid_points = np.c_[xx.ravel(), yy.ravel()]
    
    # Handle different classifier types
    if hasattr(classifier, 'predict_proba'):
        try:
            Z = classifier.predict_proba(grid_points)[:, 1]
        except:
            Z = classifier.predict(grid_points).astype(float)
    else:
        Z = classifier.predict(grid_points).astype(float)
    
    Z = Z.reshape(xx.shape)
    
    # Plot decision boundary with contour
    cmap = mcolors.LinearSegmentedColormap.from_list(
        'custom', [COLORS['background_0'], COLORS['background_1']]
    )
    
    ax.contourf(xx, yy, Z, levels=50, cmap=cmap, alpha=0.8)
    ax.contour(xx, yy, Z, levels=[0.5], colors=['black'], linewidths=2, linestyles='--')
    
    # Plot data points
    if show_data:
        for class_idx, (color, marker, label) in enumerate([
            (COLORS['class_0'], 'o', 'Class 0'),
            (COLORS['class_1'], 's', 'Class 1')
        ]):
            mask = y == class_idx
            ax.scatter(
                X[mask, 0], X[mask, 1],
                c=color, marker=marker, label=label,
                edgecolors='white', linewidth=1, s=80, alpha=0.9
            )
    
    ax.set_xlabel('Feature 1', fontsize=12, color=COLORS['text'])
    ax.set_ylabel('Feature 2', fontsize=12, color=COLORS['text'])
    ax.set_title(title, fontsize=14, fontweight='bold', color=COLORS['text'])
    ax.legend(loc='best', fontsize=10)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"Figure saved to: {save_path}")
    
    return fig


def plot_decision_boundary_comparison(
    quantum_clf,
    classical_clfs: Dict,
    X: np.ndarray,
    y: np.ndarray,
    resolution: int = 40,
    figsize: Tuple[int, int] = (15, 5),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot decision boundaries comparing quantum and classical classifiers.
    
    Parameters
    ----------
    quantum_clf : QuantumClassifier
        Trained quantum classifier
    classical_clfs : dict
        Dictionary of {name: classifier} for classical models
    X : ndarray
        Feature data
    y : ndarray
        Labels
    resolution : int, default=40
        Grid resolution
    figsize : tuple, default=(15, 5)
        Figure size
    save_path : str, optional
        Path to save figure
        
    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    n_classifiers = 1 + len(classical_clfs)
    fig, axes = plt.subplots(1, n_classifiers, figsize=figsize)
    
    if n_classifiers == 1:
        axes = [axes]
    
    # Plot quantum classifier
    plot_decision_boundary(
        quantum_clf, X, y,
        title="Quantum Classifier",
        resolution=resolution,
        ax=axes[0],
        show_data=True
    )
    
    # Plot classical classifiers
    for idx, (name, clf) in enumerate(classical_clfs.items()):
        plot_decision_boundary(
            clf, X, y,
            title=name,
            resolution=resolution,
            ax=axes[idx + 1],
            show_data=True
        )
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"Figure saved to: {save_path}")
    
    return fig


def plot_training_history(
    history: Dict,
    figsize: Tuple[int, int] = (12, 4),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot training history (loss and accuracy curves).
    
    Parameters
    ----------
    history : dict
        Training history with 'loss', 'accuracy', optionally 'val_loss', 'val_accuracy'
    figsize : tuple, default=(12, 4)
        Figure size
    save_path : str, optional
        Path to save figure
        
    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    has_validation = 'val_loss' in history and len(history['val_loss']) > 0
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    epochs = range(1, len(history['loss']) + 1)
    
    # Loss plot
    axes[0].plot(epochs, history['loss'], 'b-', linewidth=2, label='Training Loss')
    if has_validation:
        axes[0].plot(epochs, history['val_loss'], 'r--', linewidth=2, label='Validation Loss')
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Training Loss', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy plot
    axes[1].plot(epochs, history['accuracy'], 'b-', linewidth=2, label='Training Accuracy')
    if has_validation:
        axes[1].plot(epochs, history['val_accuracy'], 'r--', linewidth=2, label='Validation Accuracy')
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy', fontsize=12)
    axes[1].set_title('Training Accuracy', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim([0, 1.05])
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"Figure saved to: {save_path}")
    
    return fig


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "Confusion Matrix",
    figsize: Tuple[int, int] = (6, 5),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot a confusion matrix.
    
    Parameters
    ----------
    y_true : ndarray
        True labels
    y_pred : ndarray
        Predicted labels
    title : str, default="Confusion Matrix"
        Plot title
    figsize : tuple, default=(6, 5)
        Figure size
    save_path : str, optional
        Path to save figure
        
    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    from sklearn.metrics import confusion_matrix
    
    cm = confusion_matrix(y_true, y_pred)
    n_classes = cm.shape[0]
    
    fig, ax = plt.subplots(figsize=figsize)
    
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    ax.figure.colorbar(im, ax=ax)
    
    # Generate class labels dynamically based on confusion matrix size
    classes = [f'Class {i}' for i in range(n_classes)]
    tick_positions = np.arange(n_classes)
    
    # Use set_ticks with labels parameter (modern matplotlib approach)
    ax.set_xticks(tick_positions, labels=classes)
    ax.set_yticks(tick_positions, labels=classes)
    
    ax.set_title(title)
    ax.set_ylabel('True Label')
    ax.set_xlabel('Predicted Label')
    
    # Add text annotations
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                   ha="center", va="center",
                   color="white" if cm[i, j] > thresh else "black",
                   fontsize=14)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"Figure saved to: {save_path}")
    
    return fig


def plot_parameter_study(
    study_results: Dict,
    figsize: Tuple[int, int] = (10, 4),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot results from a parameter study.
    
    Parameters
    ----------
    study_results : dict
        Results from parameter_study() function
    figsize : tuple, default=(10, 4)
        Figure size
    save_path : str, optional
        Path to save figure
        
    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    param_name = study_results['parameter']
    values = study_results['values']
    accuracies = study_results['accuracies']
    times = study_results['training_times']
    
    # Convert values to strings for categorical plotting
    x_labels = [str(v) for v in values]
    x_pos = range(len(values))
    
    # Accuracy plot
    bars1 = axes[0].bar(x_pos, accuracies, color=COLORS['quantum'], alpha=0.8, edgecolor='black')
    axes[0].set_xlabel(param_name, fontsize=12)
    axes[0].set_ylabel('Accuracy', fontsize=12)
    axes[0].set_title(f'Accuracy vs {param_name}', fontsize=14, fontweight='bold')
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(x_labels)
    axes[0].set_ylim([0, 1.05])
    axes[0].grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, acc in zip(bars1, accuracies):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f'{acc:.3f}', ha='center', va='bottom', fontsize=10)
    
    # Training time plot
    bars2 = axes[1].bar(x_pos, times, color=COLORS['classical'], alpha=0.8, edgecolor='black')
    axes[1].set_xlabel(param_name, fontsize=12)
    axes[1].set_ylabel('Training Time (s)', fontsize=12)
    axes[1].set_title(f'Training Time vs {param_name}', fontsize=14, fontweight='bold')
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(x_labels)
    axes[1].grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, t in zip(bars2, times):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f'{t:.1f}s', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"Figure saved to: {save_path}")
    
    return fig


def plot_comparison_summary(
    results: Dict,
    figsize: Tuple[int, int] = (10, 5),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot a summary comparison of quantum vs classical classifiers.
    
    Parameters
    ----------
    results : dict
        Results from run_experiment() function
    figsize : tuple, default=(10, 5)
        Figure size
    save_path : str, optional
        Path to save figure
        
    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Extract data
    quantum_acc = results['quantum']['metrics']['accuracy']
    classical_results = results['classical']['models']
    
    # Prepare data for plotting
    names = ['Quantum'] + list(classical_results.keys())
    accuracies = [quantum_acc] + [m['accuracy'] for m in classical_results.values()]
    
    # Color bars
    colors = [COLORS['quantum']] + [COLORS['classical']] * len(classical_results)
    
    # Accuracy comparison
    x_pos = range(len(names))
    bars = axes[0].bar(x_pos, accuracies, color=colors, alpha=0.8, edgecolor='black')
    axes[0].set_ylabel('Accuracy', fontsize=12)
    axes[0].set_title('Accuracy Comparison', fontsize=14, fontweight='bold')
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(names, rotation=45, ha='right')
    axes[0].set_ylim([0, 1.05])
    axes[0].grid(True, alpha=0.3, axis='y')
    axes[0].axhline(y=quantum_acc, color=COLORS['quantum'], linestyle='--', alpha=0.5)
    
    # Add value labels
    for bar, acc in zip(bars, accuracies):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f'{acc:.3f}', ha='center', va='bottom', fontsize=9)
    
    # Training time comparison
    quantum_time = results['quantum']['training_time']
    classical_times = results['classical']['training_times']
    
    time_names = ['Quantum'] + list(classical_times.keys())
    times = [quantum_time] + list(classical_times.values())
    
    bars2 = axes[1].bar(range(len(time_names)), times, color=colors, alpha=0.8, edgecolor='black')
    axes[1].set_ylabel('Training Time (s)', fontsize=12)
    axes[1].set_title('Training Time Comparison', fontsize=14, fontweight='bold')
    axes[1].set_xticks(range(len(time_names)))
    axes[1].set_xticklabels(time_names, rotation=45, ha='right')
    axes[1].grid(True, alpha=0.3, axis='y')
    axes[1].set_yscale('log')  # Log scale since quantum is much slower
    
    # Add legend
    legend_elements = [
        Line2D([0], [0], color=COLORS['quantum'], lw=10, label='Quantum'),
        Line2D([0], [0], color=COLORS['classical'], lw=10, label='Classical')
    ]
    axes[0].legend(handles=legend_elements, loc='lower right')
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"Figure saved to: {save_path}")
    
    return fig


def plot_dataset(
    X: np.ndarray,
    y: np.ndarray,
    title: str = "Dataset",
    figsize: Tuple[int, int] = (8, 6),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot a 2D dataset with class labels.
    
    Parameters
    ----------
    X : ndarray of shape (n_samples, 2)
        Feature data
    y : ndarray of shape (n_samples,)
        Labels
    title : str, default="Dataset"
        Plot title
    figsize : tuple, default=(8, 6)
        Figure size
    save_path : str, optional
        Path to save figure
        
    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    for class_idx, (color, marker, label) in enumerate([
        (COLORS['class_0'], 'o', 'Class 0'),
        (COLORS['class_1'], 's', 'Class 1')
    ]):
        mask = y == class_idx
        ax.scatter(
            X[mask, 0], X[mask, 1],
            c=color, marker=marker, label=label,
            edgecolors='white', linewidth=1, s=80, alpha=0.9
        )
    
    ax.set_xlabel('Feature 1', fontsize=12)
    ax.set_ylabel('Feature 2', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal', adjustable='box')
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"Figure saved to: {save_path}")
    
    return fig


def plot_multiple_training_runs(
    histories: List[Dict],
    labels: List[str],
    metric: str = 'accuracy',
    figsize: Tuple[int, int] = (10, 5),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot multiple training runs for comparison.
    
    Parameters
    ----------
    histories : list of dict
        List of training histories
    labels : list of str
        Labels for each run
    metric : str, default='accuracy'
        Metric to plot ('accuracy' or 'loss')
    figsize : tuple, default=(10, 5)
        Figure size
    save_path : str, optional
        Path to save figure
        
    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    colors = plt.cm.viridis(np.linspace(0, 1, len(histories)))
    
    for history, label, color in zip(histories, labels, colors):
        epochs = range(1, len(history[metric]) + 1)
        ax.plot(epochs, history[metric], linewidth=2, label=label, color=color)
    
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel(metric.capitalize(), fontsize=12)
    ax.set_title(f'Training {metric.capitalize()} Comparison', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    if metric == 'accuracy':
        ax.set_ylim([0, 1.05])
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"Figure saved to: {save_path}")
    
    return fig


def create_full_report(
    results: Dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    save_dir: str = ".",
    prefix: str = "qml"
) -> Dict[str, str]:
    """
    Create a full visualization report from experiment results.
    
    Parameters
    ----------
    results : dict
        Results from run_experiment()
    X_train, y_train : ndarray
        Training data
    X_test, y_test : ndarray
        Test data
    save_dir : str, default="."
        Directory to save figures
    prefix : str, default="qml"
        Prefix for saved files
        
    Returns
    -------
    saved_files : dict
        Dictionary mapping figure names to file paths
    """
    import os
    os.makedirs(save_dir, exist_ok=True)
    
    saved_files = {}
    
    print("Creating visualization report...")
    print("=" * 50)
    
    # 1. Dataset visualization
    print("1. Plotting dataset...")
    plot_dataset(
        X_train, y_train,
        title="Training Dataset",
        save_path=os.path.join(save_dir, f"{prefix}_dataset.png")
    )
    saved_files['dataset'] = os.path.join(save_dir, f"{prefix}_dataset.png")
    
    # 2. Training history
    print("2. Plotting training history...")
    plot_training_history(
        results['quantum']['training_history'],
        save_path=os.path.join(save_dir, f"{prefix}_training_history.png")
    )
    saved_files['training_history'] = os.path.join(save_dir, f"{prefix}_training_history.png")
    
    # 3. Decision boundary
    print("3. Plotting decision boundary...")
    plot_decision_boundary(
        results['quantum']['classifier'],
        X_test, y_test,
        title="Quantum Classifier Decision Boundary",
        save_path=os.path.join(save_dir, f"{prefix}_decision_boundary.png")
    )
    saved_files['decision_boundary'] = os.path.join(save_dir, f"{prefix}_decision_boundary.png")
    
    # 4. Confusion matrix
    print("4. Plotting confusion matrix...")
    y_pred = results['quantum']['classifier'].predict(X_test)
    plot_confusion_matrix(
        y_test, y_pred,
        title="Quantum Classifier Confusion Matrix",
        save_path=os.path.join(save_dir, f"{prefix}_confusion_matrix.png")
    )
    saved_files['confusion_matrix'] = os.path.join(save_dir, f"{prefix}_confusion_matrix.png")
    
    # 5. Comparison summary
    print("5. Plotting comparison summary...")
    plot_comparison_summary(
        results,
        save_path=os.path.join(save_dir, f"{prefix}_comparison.png")
    )
    saved_files['comparison'] = os.path.join(save_dir, f"{prefix}_comparison.png")
    
    print("=" * 50)
    print(f"Report complete! {len(saved_files)} figures saved to {save_dir}/")
    
    return saved_files


def test_visualization():
    """Test visualization functions."""
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend for testing
    
    print("Testing Visualization Module...")
    print("=" * 50)
    
    # Import required modules
    from .data_utils import load_moons_dataset, preprocess_data
    from .classifier import QuantumClassifier
    from .training import run_experiment
    
    # Load data
    print("\n1. Loading test data...")
    X, y = load_moons_dataset(n_samples=60, random_state=42)
    X_train, X_test, y_train, y_test, _ = preprocess_data(X, y, random_state=42)
    
    # Test dataset plot
    print("\n2. Testing dataset plot...")
    fig = plot_dataset(X_train, y_train, title="Test Dataset")
    plt.close(fig)
    print("   ✓ Dataset plot works")
    
    # Train a quick classifier
    print("\n3. Training quick classifier...")
    clf = QuantumClassifier(n_qubits=2, n_layers=1)
    clf.fit(X_train, y_train, epochs=5, verbose=False)
    
    # Test decision boundary
    print("\n4. Testing decision boundary plot...")
    fig = plot_decision_boundary(clf, X_test, y_test, resolution=20)
    plt.close(fig)
    print("   ✓ Decision boundary plot works")
    
    # Test training history
    print("\n5. Testing training history plot...")
    fig = plot_training_history(clf.training_history)
    plt.close(fig)
    print("   ✓ Training history plot works")
    
    # Test confusion matrix
    print("\n6. Testing confusion matrix plot...")
    y_pred = clf.predict(X_test)
    fig = plot_confusion_matrix(y_test, y_pred)
    plt.close(fig)
    print("   ✓ Confusion matrix plot works")
    
    # Test comparison (run mini experiment)
    print("\n7. Testing comparison plot...")
    results = run_experiment(
        n_samples=40, n_layers=1, epochs=3, verbose=False
    )
    fig = plot_comparison_summary(results)
    plt.close(fig)
    print("   ✓ Comparison plot works")
    
    print("\n" + "=" * 50)
    print("All visualization tests passed! ✓")


if __name__ == "__main__":
    test_visualization()