"""
Quantum Classifier Package
==========================

A variational quantum classifier (VQC) implementation using PennyLane
for binary classification tasks.

Modules:
--------
- data_utils: Dataset loading and preprocessing utilities
- feature_maps: Quantum feature map implementations
- ansatz: Variational circuit ansätze
- classifier: Main VQC class
- visualization: Plotting utilities
"""

__version__ = "0.1.0"
__author__ = "Mehdi Jenab"

from .data_utils import load_moons_dataset, load_circles_dataset, preprocess_data
from .feature_maps import AngleEncoding, ZZFeatureMap, IQPEncoding, draw_feature_map
from .ansatz import (
    BasicAnsatz,
    StronglyEntanglingAnsatz,
    HardwareEfficientAnsatz,
    draw_ansatz,
    count_cnots
)
from .classifier import QuantumClassifier
from .training import (
    ClassicalBaselines,
    evaluate_classifier,
    run_experiment,
    parameter_study,
    cross_validate
)
from .visualization import (
    plot_decision_boundary,
    plot_decision_boundary_comparison,
    plot_training_history,
    plot_confusion_matrix,
    plot_parameter_study,
    plot_comparison_summary,
    plot_dataset,
    plot_multiple_training_runs,
    create_full_report
)