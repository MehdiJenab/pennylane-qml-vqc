"""
Variational Quantum Classifier
==============================

This module implements the main VQC class that combines:
- Feature map (data encoding)
- Variational ansatz (trainable parameters)
- Measurement and classical post-processing
- Training loop with gradient-based optimization

Circuit Structure
-----------------
|0⟩ → [Feature Map(x)] → [Ansatz(θ)] → Measure ⟨Z⟩ → Classical Post-processing → ŷ

The classifier outputs the expectation value of Pauli-Z on the first qubit,
which is mapped to class probabilities.

References
----------
- Schuld & Petruccione (2021): "Machine Learning with Quantum Computers"
- Havlíček et al. (2019): "Supervised learning with quantum-enhanced feature spaces"
"""

import pennylane as qml
from pennylane import numpy as np
from typing import Optional, Callable, Dict, List, Tuple, Union
import time
from tqdm import tqdm

from .feature_maps import AngleEncoding, ZZFeatureMap, IQPEncoding
from .ansatz import BasicAnsatz, StronglyEntanglingAnsatz, HardwareEfficientAnsatz


class QuantumClassifier:
    """
    Variational Quantum Classifier for Binary Classification
    
    This classifier uses a parameterized quantum circuit to learn
    decision boundaries for binary classification tasks.
    
    Parameters
    ----------
    n_qubits : int
        Number of qubits (should match number of features)
    feature_map : str or object, default='angle'
        Feature map for data encoding:
        - 'angle': AngleEncoding
        - 'zz': ZZFeatureMap
        - 'iqp': IQPEncoding
        - Or pass a custom feature map object
    ansatz : str or object, default='strongly_entangling'
        Variational ansatz:
        - 'basic': BasicAnsatz
        - 'strongly_entangling': StronglyEntanglingAnsatz
        - 'hardware_efficient': HardwareEfficientAnsatz
        - Or pass a custom ansatz object
    n_layers : int, default=2
        Number of ansatz layers
    device : str, default='default.qubit'
        PennyLane device to use
        
    Attributes
    ----------
    params : ndarray
        Trainable parameters of the circuit
    training_history : dict
        Training metrics (loss, accuracy) over epochs
        
    Example
    -------
    >>> clf = QuantumClassifier(n_qubits=2, n_layers=3)
    >>> clf.fit(X_train, y_train, epochs=100)
    >>> predictions = clf.predict(X_test)
    >>> accuracy = clf.score(X_test, y_test)
    """
    
    def __init__(
        self,
        n_qubits: int,
        feature_map: Union[str, object] = 'angle',
        ansatz: Union[str, object] = 'strongly_entangling',
        n_layers: int = 2,
        device: str = 'default.qubit'
    ):
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.device_name = device
        
        # Initialize feature map
        self.feature_map = self._init_feature_map(feature_map)
        
        # Initialize ansatz
        self.ansatz = self._init_ansatz(ansatz)
        
        # Initialize parameters
        self.params = self.ansatz.init_params(seed=None)
        
        # Create quantum device
        self.dev = qml.device(device, wires=n_qubits)
        
        # Build the quantum circuit
        self._build_circuit()
        
        # Training history
        self.training_history = {
            'loss': [],
            'accuracy': [],
            'val_loss': [],
            'val_accuracy': [],
            'time_per_epoch': []
        }
        
        # Flag to track if model has been fitted
        self._is_fitted = False
    
    def _init_feature_map(self, feature_map):
        """Initialize the feature map."""
        if isinstance(feature_map, str):
            feature_map_map = {
                'angle': AngleEncoding(self.n_qubits, rotation='Y'),
                'zz': ZZFeatureMap(self.n_qubits, n_layers=1),
                'iqp': IQPEncoding(self.n_qubits, n_layers=1)
            }
            if feature_map.lower() not in feature_map_map:
                raise ValueError(
                    f"Unknown feature map: {feature_map}. "
                    f"Choose from: {list(feature_map_map.keys())}"
                )
            return feature_map_map[feature_map.lower()]
        return feature_map
    
    def _init_ansatz(self, ansatz):
        """Initialize the ansatz."""
        if isinstance(ansatz, str):
            ansatz_map = {
                'basic': BasicAnsatz(self.n_qubits, n_layers=self.n_layers),
                'strongly_entangling': StronglyEntanglingAnsatz(
                    self.n_qubits, n_layers=self.n_layers, entanglement='linear'
                ),
                'hardware_efficient': HardwareEfficientAnsatz(
                    self.n_qubits, n_layers=self.n_layers
                )
            }
            if ansatz.lower() not in ansatz_map:
                raise ValueError(
                    f"Unknown ansatz: {ansatz}. "
                    f"Choose from: {list(ansatz_map.keys())}"
                )
            return ansatz_map[ansatz.lower()]
        return ansatz
    
    def _build_circuit(self):
        """Build the quantum circuit as a QNode."""
        @qml.qnode(self.dev)
        def circuit(params, x):
            # Encode classical data
            self.feature_map(x)
            # Apply variational ansatz
            self.ansatz(params)
            # Measure expectation value of Z on first qubit
            return qml.expval(qml.PauliZ(0))
        
        self._circuit = circuit
    
    def _forward(self, params: np.ndarray, x: np.ndarray) -> float:
        """
        Forward pass through the quantum circuit.
        
        Parameters
        ----------
        params : ndarray
            Circuit parameters
        x : ndarray
            Single input sample
            
        Returns
        -------
        float
            Expectation value ⟨Z⟩ ∈ [-1, 1]
        """
        return self._circuit(params, x)
    
    def _predict_single(self, params: np.ndarray, x: np.ndarray) -> int:
        """Predict class for a single sample."""
        expval = self._forward(params, x)
        # Map ⟨Z⟩ to class: positive → class 1, negative → class 0
        return 1 if expval >= 0 else 0
    
    def _predict_proba_single(self, params: np.ndarray, x: np.ndarray) -> Tuple[float, float]:
        """Get class probabilities for a single sample."""
        expval = self._forward(params, x)
        # Map ⟨Z⟩ ∈ [-1, 1] to probability ∈ [0, 1]
        prob_class_1 = (expval + 1) / 2
        return (1 - prob_class_1, prob_class_1)
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels for samples.
        
        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Input samples
            
        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            Predicted class labels (0 or 1)
        """
        predictions = []
        for x in X:
            pred = self._predict_single(self.params, x)
            predictions.append(pred)
        return np.array(predictions)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities for samples.
        
        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Input samples
            
        Returns
        -------
        proba : ndarray of shape (n_samples, 2)
            Class probabilities [P(class=0), P(class=1)]
        """
        probas = []
        for x in X:
            proba = self._predict_proba_single(self.params, x)
            probas.append(proba)
        return np.array(probas)
    
    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        Calculate classification accuracy.
        
        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Input samples
        y : ndarray of shape (n_samples,)
            True labels
            
        Returns
        -------
        accuracy : float
            Classification accuracy
        """
        y_pred = self.predict(X)
        return np.mean(y_pred == y)
    
    def _mse_loss(self, params: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
        """
        Mean squared error loss function.
        
        Maps labels {0, 1} to {-1, +1} for comparison with ⟨Z⟩.
        """
        y_mapped = 2 * y - 1  # Map {0,1} to {-1,+1}
        
        total_loss = 0.0
        for i in range(len(X)):
            expval = self._forward(params, X[i])
            total_loss += (expval - y_mapped[i]) ** 2
        
        return total_loss / len(X)
    
    def _cross_entropy_loss(self, params: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
        """
        Binary cross-entropy loss function.
        """
        epsilon = 1e-10  # For numerical stability
        
        total_loss = 0.0
        for i in range(len(X)):
            expval = self._forward(params, X[i])
            prob = (expval + 1) / 2  # Map to [0, 1]
            prob = np.clip(prob, epsilon, 1 - epsilon)
            
            # Binary cross-entropy
            if y[i] == 1:
                total_loss -= np.log(prob)
            else:
                total_loss -= np.log(1 - prob)
        
        return total_loss / len(X)
    
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 100,
        learning_rate: float = 0.1,
        batch_size: Optional[int] = None,
        optimizer: str = 'adam',
        loss: str = 'mse',
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        verbose: bool = True,
        early_stopping: Optional[int] = None
    ) -> 'QuantumClassifier':
        """
        Train the quantum classifier.
        
        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Training data
        y : ndarray of shape (n_samples,)
            Training labels (0 or 1)
        epochs : int, default=100
            Number of training epochs
        learning_rate : float, default=0.1
            Learning rate for optimizer
        batch_size : int, optional
            Batch size for mini-batch training. If None, uses full batch.
        optimizer : str, default='adam'
            Optimizer: 'sgd', 'adam', or 'nesterov'
        loss : str, default='mse'
            Loss function: 'mse' or 'cross_entropy'
        X_val : ndarray, optional
            Validation data
        y_val : ndarray, optional
            Validation labels
        verbose : bool, default=True
            Whether to show progress bar
        early_stopping : int, optional
            Stop if validation loss doesn't improve for this many epochs
            
        Returns
        -------
        self : QuantumClassifier
            Fitted classifier
        """
        # Select loss function
        if loss == 'mse':
            loss_fn = self._mse_loss
        elif loss == 'cross_entropy':
            loss_fn = self._cross_entropy_loss
        else:
            raise ValueError(f"Unknown loss: {loss}")
        
        # Initialize optimizer
        opt = self._get_optimizer(optimizer, learning_rate)
        
        # Make params trainable
        self.params = qml.numpy.array(self.params, requires_grad=True)
        
        # Batch size
        if batch_size is None:
            batch_size = len(X)
        
        # Early stopping setup
        best_val_loss = float('inf')
        patience_counter = 0
        best_params = self.params.copy()
        
        # Training loop
        iterator = range(epochs)
        if verbose:
            iterator = tqdm(iterator, desc="Training")
        
        for epoch in iterator:
            epoch_start = time.time()
            
            # Shuffle data
            indices = np.random.permutation(len(X))
            X_shuffled = X[indices]
            y_shuffled = y[indices]
            
            # Mini-batch training
            epoch_loss = 0.0
            n_batches = (len(X) + batch_size - 1) // batch_size
            
            for batch_idx in range(n_batches):
                start_idx = batch_idx * batch_size
                end_idx = min(start_idx + batch_size, len(X))
                
                X_batch = X_shuffled[start_idx:end_idx]
                y_batch = y_shuffled[start_idx:end_idx]
                
                # Compute gradients and update
                def batch_loss(params):
                    return loss_fn(params, X_batch, y_batch)
                
                self.params, loss_val = opt.step_and_cost(batch_loss, self.params)
                epoch_loss += loss_val
            
            epoch_loss /= n_batches
            epoch_time = time.time() - epoch_start
            
            # Calculate training accuracy
            train_acc = self.score(X, y)
            
            # Record history
            self.training_history['loss'].append(float(epoch_loss))
            self.training_history['accuracy'].append(float(train_acc))
            self.training_history['time_per_epoch'].append(epoch_time)
            
            # Validation
            if X_val is not None and y_val is not None:
                val_loss = loss_fn(self.params, X_val, y_val)
                val_acc = self.score(X_val, y_val)
                self.training_history['val_loss'].append(float(val_loss))
                self.training_history['val_accuracy'].append(float(val_acc))
                
                # Early stopping check
                if early_stopping is not None:
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        best_params = self.params.copy()
                        patience_counter = 0
                    else:
                        patience_counter += 1
                        if patience_counter >= early_stopping:
                            if verbose:
                                print(f"\nEarly stopping at epoch {epoch + 1}")
                            self.params = best_params
                            break
            
            # Update progress bar
            if verbose:
                desc = f"Loss: {epoch_loss:.4f}, Acc: {train_acc:.4f}"
                if X_val is not None:
                    desc += f", Val Acc: {val_acc:.4f}"
                iterator.set_postfix_str(desc)
        
        self._is_fitted = True
        return self
    
    def _get_optimizer(self, optimizer: str, learning_rate: float):
        """Get PennyLane optimizer."""
        optimizers = {
            'sgd': qml.GradientDescentOptimizer(learning_rate),
            'adam': qml.AdamOptimizer(learning_rate),
            'nesterov': qml.NesterovMomentumOptimizer(learning_rate)
        }
        if optimizer.lower() not in optimizers:
            raise ValueError(
                f"Unknown optimizer: {optimizer}. "
                f"Choose from: {list(optimizers.keys())}"
            )
        return optimizers[optimizer.lower()]
    
    def get_params(self) -> np.ndarray:
        """Get current circuit parameters."""
        return self.params
    
    def set_params(self, params: np.ndarray):
        """Set circuit parameters."""
        self.params = qml.numpy.array(params, requires_grad=True)
    
    def draw_circuit(self, sample_input: Optional[np.ndarray] = None) -> str:
        """
        Draw the full circuit (feature map + ansatz).
        
        Parameters
        ----------
        sample_input : ndarray, optional
            Sample input for the circuit
            
        Returns
        -------
        circuit_str : str
            String representation of the circuit
        """
        if sample_input is None:
            sample_input = np.random.uniform(0, np.pi, self.n_qubits)
        
        circuit_str = qml.draw(self._circuit, decimals=2)(self.params, sample_input)
        print(f"\nQuantumClassifier Circuit")
        print(f"Feature Map: {self.feature_map}")
        print(f"Ansatz: {self.ansatz}")
        print("=" * 60)
        print(circuit_str)
        return circuit_str
    
    def summary(self) -> Dict:
        """
        Get a summary of the classifier.
        
        Returns
        -------
        summary : dict
            Dictionary with classifier information
        """
        return {
            'n_qubits': self.n_qubits,
            'n_layers': self.n_layers,
            'feature_map': str(self.feature_map),
            'ansatz': str(self.ansatz),
            'n_params': self.ansatz.n_params,
            'device': self.device_name,
            'is_fitted': self._is_fitted
        }
    
    def __repr__(self):
        return (f"QuantumClassifier(n_qubits={self.n_qubits}, "
                f"n_layers={self.n_layers}, "
                f"n_params={self.ansatz.n_params})")


def test_classifier():
    """Test the QuantumClassifier."""
    print("Testing QuantumClassifier...")
    print("=" * 60)
    
    # Import data utilities
    from .data_utils import load_moons_dataset, preprocess_data
    
    # Load a small dataset
    print("\n1. Loading data...")
    X, y = load_moons_dataset(n_samples=50, noise=0.15)
    X_train, X_test, y_train, y_test, _ = preprocess_data(X, y, test_size=0.3)
    print(f"   Train: {X_train.shape}, Test: {X_test.shape}")
    
    # Create classifier
    print("\n2. Creating classifier...")
    clf = QuantumClassifier(
        n_qubits=2,
        feature_map='angle',
        ansatz='strongly_entangling',
        n_layers=2
    )
    print(f"   {clf}")
    print(f"   Summary: {clf.summary()}")
    
    # Draw circuit
    print("\n3. Drawing circuit...")
    clf.draw_circuit(X_train[0])
    
    # Test predictions before training
    print("\n4. Predictions before training...")
    y_pred = clf.predict(X_test[:5])
    print(f"   Predictions: {y_pred}")
    print(f"   Actual:      {y_test[:5]}")
    
    # Train classifier (few epochs for testing)
    print("\n5. Training classifier (10 epochs)...")
    clf.fit(
        X_train, y_train,
        epochs=10,
        learning_rate=0.1,
        optimizer='adam',
        loss='mse',
        X_val=X_test,
        y_val=y_test,
        verbose=True
    )
    
    # Test predictions after training
    print("\n6. Predictions after training...")
    y_pred = clf.predict(X_test)
    accuracy = clf.score(X_test, y_test)
    print(f"   Test accuracy: {accuracy:.4f}")
    
    # Test probability predictions
    print("\n7. Probability predictions...")
    proba = clf.predict_proba(X_test[:3])
    print(f"   Probabilities:\n{proba}")
    
    print("\n" + "=" * 60)
    print("QuantumClassifier tests passed! ✓")
    
    return clf


if __name__ == "__main__":
    test_classifier()