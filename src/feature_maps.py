"""
Quantum Feature Maps
====================

This module implements various quantum feature maps for encoding
classical data into quantum states.

Theory Background
-----------------
Feature maps transform classical data x into quantum states |φ(x)⟩.
The choice of feature map determines the "quantum kernel":

    K(x, x') = |⟨φ(x)|φ(x')⟩|²

More expressive feature maps can capture more complex patterns,
but may also be harder to train (barren plateaus).

Implemented Feature Maps
------------------------
1. AngleEncoding: Basic encoding using single-qubit rotations
2. ZZFeatureMap: Encoding with entanglement (IBM-style)
3. IQPEncoding: Instantaneous Quantum Polynomial encoding

References
----------
- Havlíček et al. (2019): "Supervised learning with quantum-enhanced feature spaces"
- Schuld & Petruccione (2021): "Machine Learning with Quantum Computers"
"""

import pennylane as qml
from pennylane import numpy as np
from typing import Optional, Literal, List
import matplotlib.pyplot as plt


class AngleEncoding:
    """
    Angle Encoding Feature Map
    
    Encodes classical data into quantum states using rotation gates.
    Each feature is encoded as a rotation angle on a separate qubit.
    
    Circuit Structure (for 2 features):
    -----------------------------------
    |0⟩ ─── Rgate(x₁) ───
    |0⟩ ─── Rgate(x₂) ───
    
    Parameters
    ----------
    n_qubits : int
        Number of qubits (should match number of features)
    rotation : str, default='Y'
        Rotation gate to use: 'X', 'Y', or 'Z'
        
    Attributes
    ----------
    n_qubits : int
        Number of qubits in the circuit
    rotation : str
        Type of rotation gate used
        
    Example
    -------
    >>> feature_map = AngleEncoding(n_qubits=2, rotation='Y')
    >>> # Use inside a QNode:
    >>> feature_map(x)  # x is array of shape (2,)
    """
    
    def __init__(
        self, 
        n_qubits: int, 
        rotation: Literal['X', 'Y', 'Z'] = 'Y'
    ):
        self.n_qubits = n_qubits
        self.rotation = rotation.upper()
        
        # Select rotation gate
        self.rotation_gates = {
            'X': qml.RX,
            'Y': qml.RY,
            'Z': qml.RZ
        }
        
        if self.rotation not in self.rotation_gates:
            raise ValueError(f"rotation must be 'X', 'Y', or 'Z', got {rotation}")
        
        self.gate = self.rotation_gates[self.rotation]
    
    def __call__(self, x: np.ndarray):
        """
        Apply the angle encoding to the quantum circuit.
        
        Parameters
        ----------
        x : ndarray of shape (n_features,)
            Input features to encode. Should have length == n_qubits.
        """
        if len(x) != self.n_qubits:
            raise ValueError(
                f"Input has {len(x)} features but circuit has {self.n_qubits} qubits"
            )
        
        for i in range(self.n_qubits):
            self.gate(x[i], wires=i)
    
    def __repr__(self):
        return f"AngleEncoding(n_qubits={self.n_qubits}, rotation='{self.rotation}')"


class ZZFeatureMap:
    """
    ZZ Feature Map with Entanglement
    
    This feature map creates correlations between features using
    ZZ interactions (controlled phase gates). It's based on the
    encoding used in Havlíček et al. (2019).
    
    Circuit Structure (1 layer, 2 qubits):
    --------------------------------------
    |0⟩ ─── H ─── RZ(x₁) ─── ●──────────── RZ(x₁·x₂) ───
                             │
    |0⟩ ─── H ─── RZ(x₂) ─── X ─── RZ(x₁·x₂) ─── X ───
    
    The ZZ interaction encodes: exp(i·x₁·x₂·ZZ) which creates
    entanglement that depends on the product of features.
    
    Parameters
    ----------
    n_qubits : int
        Number of qubits (should match number of features)
    n_layers : int, default=1
        Number of repetitions of the feature map
    entanglement : str, default='linear'
        Entanglement pattern: 'linear' or 'full'
        
    Example
    -------
    >>> feature_map = ZZFeatureMap(n_qubits=2, n_layers=2)
    >>> # Use inside a QNode:
    >>> feature_map(x)  # x is array of shape (2,)
    """
    
    def __init__(
        self, 
        n_qubits: int, 
        n_layers: int = 1,
        entanglement: Literal['linear', 'full'] = 'linear'
    ):
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.entanglement = entanglement
        
        # Pre-compute entanglement pairs
        self.entanglement_pairs = self._get_entanglement_pairs()
    
    def _get_entanglement_pairs(self) -> List[tuple]:
        """Get pairs of qubits to entangle based on pattern."""
        if self.entanglement == 'linear':
            # Connect adjacent qubits: (0,1), (1,2), ...
            return [(i, i + 1) for i in range(self.n_qubits - 1)]
        elif self.entanglement == 'full':
            # Connect all pairs: (0,1), (0,2), (1,2), ...
            pairs = []
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    pairs.append((i, j))
            return pairs
        else:
            raise ValueError(f"Unknown entanglement pattern: {self.entanglement}")
    
    def __call__(self, x: np.ndarray):
        """
        Apply the ZZ feature map to the quantum circuit.
        
        Parameters
        ----------
        x : ndarray of shape (n_features,)
            Input features to encode. Should have length == n_qubits.
        """
        if len(x) != self.n_qubits:
            raise ValueError(
                f"Input has {len(x)} features but circuit has {self.n_qubits} qubits"
            )
        
        for _ in range(self.n_layers):
            # First layer: Hadamard + RZ encoding
            for i in range(self.n_qubits):
                qml.Hadamard(wires=i)
                qml.RZ(2 * x[i], wires=i)  # Factor of 2 for convention
            
            # Second layer: ZZ entanglement
            for i, j in self.entanglement_pairs:
                # ZZ gate: exp(i·θ·Z⊗Z) implemented with CNOTs
                # This encodes the product of features
                qml.CNOT(wires=[i, j])
                qml.RZ(2 * x[i] * x[j], wires=j)
                qml.CNOT(wires=[i, j])
    
    def __repr__(self):
        return (f"ZZFeatureMap(n_qubits={self.n_qubits}, "
                f"n_layers={self.n_layers}, entanglement='{self.entanglement}')")


class IQPEncoding:
    """
    IQP (Instantaneous Quantum Polynomial) Encoding
    
    A more expressive feature map that uses diagonal gates only.
    This encoding is classically hard to simulate, potentially
    offering quantum advantage for certain problems.
    
    Circuit Structure (1 layer, 2 qubits):
    --------------------------------------
    |0⟩ ─── H ─── RZ(x₁) ─── ●────────── ─── H ───
                             │
    |0⟩ ─── H ─── RZ(x₂) ─── RZ(x₁·x₂) ─── H ───
    
    Parameters
    ----------
    n_qubits : int
        Number of qubits (should match number of features)
    n_layers : int, default=1
        Number of repetitions of the feature map
        
    References
    ----------
    Shepherd & Bremner (2009): "Temporally unstructured quantum computation"
    """
    
    def __init__(self, n_qubits: int, n_layers: int = 1):
        self.n_qubits = n_qubits
        self.n_layers = n_layers
    
    def __call__(self, x: np.ndarray):
        """
        Apply the IQP encoding to the quantum circuit.
        
        Parameters
        ----------
        x : ndarray of shape (n_features,)
            Input features to encode. Should have length == n_qubits.
        """
        if len(x) != self.n_qubits:
            raise ValueError(
                f"Input has {len(x)} features but circuit has {self.n_qubits} qubits"
            )
        
        for layer in range(self.n_layers):
            # Hadamard layer
            for i in range(self.n_qubits):
                qml.Hadamard(wires=i)
            
            # Single-qubit Z rotations
            for i in range(self.n_qubits):
                qml.RZ(x[i], wires=i)
            
            # Two-qubit ZZ interactions (all pairs)
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CRZ(x[i] * x[j], wires=[i, j])
            
            # Final Hadamard layer (only on last layer for measurement)
            if layer == self.n_layers - 1:
                for i in range(self.n_qubits):
                    qml.Hadamard(wires=i)
    
    def __repr__(self):
        return f"IQPEncoding(n_qubits={self.n_qubits}, n_layers={self.n_layers})"


def draw_feature_map(
    feature_map,
    sample_input: Optional[np.ndarray] = None,
    show: bool = True,
    save_path: Optional[str] = None
) -> str:
    """
    Draw a quantum feature map circuit.
    
    Parameters
    ----------
    feature_map : AngleEncoding, ZZFeatureMap, or IQPEncoding
        The feature map to visualize
    sample_input : ndarray, optional
        Sample input to use for the circuit. If None, uses random values.
    show : bool, default=True
        Whether to print the circuit diagram
    save_path : str, optional
        Path to save the circuit diagram as text file
        
    Returns
    -------
    circuit_str : str
        String representation of the circuit
    """
    n_qubits = feature_map.n_qubits
    
    # Create sample input if not provided
    if sample_input is None:
        sample_input = np.random.uniform(0, np.pi, n_qubits)
    
    # Create a device and QNode just for drawing
    dev = qml.device('default.qubit', wires=n_qubits)
    
    @qml.qnode(dev)
    def circuit(x):
        feature_map(x)
        return qml.state()
    
    # Draw the circuit
    circuit_str = qml.draw(circuit, decimals=2)(sample_input)
    
    if show:
        print(f"\n{feature_map}")
        print("=" * 50)
        print(circuit_str)
    
    if save_path:
        with open(save_path, 'w') as f:
            f.write(f"{feature_map}\n")
            f.write("=" * 50 + "\n")
            f.write(circuit_str)
        print(f"Circuit saved to: {save_path}")
    
    return circuit_str


def compare_feature_maps(x: np.ndarray):
    """
    Compare different feature maps on the same input.
    
    Parameters
    ----------
    x : ndarray
        Input features to encode
        
    Returns
    -------
    results : dict
        Dictionary with state vectors for each feature map
    """
    n_qubits = len(x)
    dev = qml.device('default.qubit', wires=n_qubits)
    
    feature_maps = {
        'AngleEncoding': AngleEncoding(n_qubits, rotation='Y'),
        'ZZFeatureMap': ZZFeatureMap(n_qubits, n_layers=1),
        'IQPEncoding': IQPEncoding(n_qubits, n_layers=1)
    }
    
    results = {}
    
    for name, fm in feature_maps.items():
        @qml.qnode(dev)
        def circuit(x):
            fm(x)
            return qml.state()
        
        state = circuit(x)
        results[name] = {
            'state': state,
            'probabilities': np.abs(state) ** 2
        }
        
        print(f"\n{name}:")
        print(f"  State vector shape: {state.shape}")
        print(f"  Probabilities: {np.abs(state)**2}")
    
    return results


def test_feature_maps():
    """Test all feature map implementations."""
    print("Testing Feature Maps...")
    print("=" * 50)
    
    # Test input
    x = np.array([0.5, 1.2])
    
    # Test AngleEncoding
    print("\n1. Testing AngleEncoding...")
    angle_enc = AngleEncoding(n_qubits=2, rotation='Y')
    print(f"   {angle_enc}")
    draw_feature_map(angle_enc, x, show=True)
    
    # Test ZZFeatureMap
    print("\n2. Testing ZZFeatureMap...")
    zz_map = ZZFeatureMap(n_qubits=2, n_layers=1, entanglement='linear')
    print(f"   {zz_map}")
    draw_feature_map(zz_map, x, show=True)
    
    # Test ZZFeatureMap with full entanglement
    print("\n3. Testing ZZFeatureMap (full entanglement, 3 qubits)...")
    x3 = np.array([0.5, 1.2, 0.8])
    zz_map_full = ZZFeatureMap(n_qubits=3, n_layers=1, entanglement='full')
    print(f"   {zz_map_full}")
    draw_feature_map(zz_map_full, x3, show=True)
    
    # Test IQPEncoding
    print("\n4. Testing IQPEncoding...")
    iqp_enc = IQPEncoding(n_qubits=2, n_layers=1)
    print(f"   {iqp_enc}")
    draw_feature_map(iqp_enc, x, show=True)
    
    # Compare outputs
    print("\n5. Comparing feature map outputs...")
    compare_feature_maps(x)
    
    print("\n" + "=" * 50)
    print("All feature map tests passed! ✓")


if __name__ == "__main__":
    test_feature_maps()