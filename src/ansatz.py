"""
Variational Ansatz Designs
==========================

This module implements parameterized quantum circuits (ansätze) that form
the trainable part of the variational quantum classifier.

Theory Background
-----------------
The ansatz is a parameterized quantum circuit U(θ) that transforms the
encoded quantum state. During training, the parameters θ are optimized
to minimize a cost function.

Key considerations for ansatz design:
1. Expressibility: Can the ansatz represent the target function?
2. Trainability: Does it suffer from barren plateaus?
3. Entanglement: How are qubits correlated?

Implemented Ansätze
-------------------
1. BasicAnsatz: Simple rotation layers (no entanglement)
2. StronglyEntanglingAnsatz: Rotations + CNOT entanglement
3. HardwareEfficientAnsatz: Designed for near-term quantum devices

References
----------
- Cerezo et al. (2021): "Variational quantum algorithms"
- Schuld et al. (2020): "Circuit-centric quantum classifiers"
"""

import pennylane as qml
from pennylane import numpy as np
from typing import Optional, Literal, List, Tuple
import warnings


class BasicAnsatz:
    """
    Basic Ansatz with Rotation Gates Only
    
    A simple ansatz using single-qubit rotations without entanglement.
    Good for baseline comparisons and understanding, but limited
    expressibility for complex problems.
    
    Circuit Structure (1 layer, 2 qubits):
    --------------------------------------
    ─── RY(θ₀) ─── RZ(θ₁) ───
    ─── RY(θ₂) ─── RZ(θ₃) ───
    
    Parameters
    ----------
    n_qubits : int
        Number of qubits in the circuit
    n_layers : int, default=1
        Number of rotation layers
    rotations : list, default=['Y', 'Z']
        Rotation gates to apply per layer
        
    Attributes
    ----------
    n_params : int
        Total number of trainable parameters
    """
    
    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 1,
        rotations: List[str] = None
    ):
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.rotations = rotations or ['Y', 'Z']
        
        # Map rotation names to gates
        self.rotation_gates = {
            'X': qml.RX,
            'Y': qml.RY,
            'Z': qml.RZ
        }
        
        # Validate rotations
        for rot in self.rotations:
            if rot.upper() not in self.rotation_gates:
                raise ValueError(f"Invalid rotation: {rot}")
        
        # Calculate total number of parameters
        self.n_params = n_qubits * n_layers * len(self.rotations)
    
    def __call__(self, params: np.ndarray):
        """
        Apply the ansatz to the quantum circuit.
        
        Parameters
        ----------
        params : ndarray
            Trainable parameters. Shape should be (n_layers, n_qubits, n_rotations)
            or flattened to (n_params,)
        """
        # Reshape params if flattened
        if params.ndim == 1:
            params = params.reshape(self.n_layers, self.n_qubits, len(self.rotations))
        
        for layer in range(self.n_layers):
            for qubit in range(self.n_qubits):
                for rot_idx, rot in enumerate(self.rotations):
                    gate = self.rotation_gates[rot.upper()]
                    gate(params[layer, qubit, rot_idx], wires=qubit)
    
    def init_params(self, seed: Optional[int] = None) -> np.ndarray:
        """
        Initialize parameters randomly.
        
        Parameters
        ----------
        seed : int, optional
            Random seed for reproducibility
            
        Returns
        -------
        params : ndarray of shape (n_layers, n_qubits, n_rotations)
            Initialized parameters
        """
        if seed is not None:
            np.random.seed(seed)
        
        # Small random initialization helps avoid barren plateaus
        return np.random.uniform(
            -np.pi/4, np.pi/4,
            size=(self.n_layers, self.n_qubits, len(self.rotations))
        )
    
    def __repr__(self):
        return (f"BasicAnsatz(n_qubits={self.n_qubits}, n_layers={self.n_layers}, "
                f"rotations={self.rotations}, n_params={self.n_params})")


class StronglyEntanglingAnsatz:
    """
    Strongly Entangling Ansatz
    
    A highly expressive ansatz with rotations and CNOT entanglement.
    Each layer consists of:
    1. Single-qubit rotations (RY, RZ) on all qubits
    2. CNOT ladder connecting all qubits
    
    Circuit Structure (1 layer, 3 qubits):
    --------------------------------------
    ─── RY(θ₀) ─── RZ(θ₁) ─── ●───────────────
                              │
    ─── RY(θ₂) ─── RZ(θ₃) ─── X ─── ●─────────
                                    │
    ─── RY(θ₄) ─── RZ(θ₅) ───────── X ─── ●───
                                          │
                                    (wraps to qubit 0)
    
    Parameters
    ----------
    n_qubits : int
        Number of qubits in the circuit
    n_layers : int, default=1
        Number of entangling layers
    entanglement : str, default='linear'
        Entanglement pattern: 'linear', 'circular', or 'full'
        
    Attributes
    ----------
    n_params : int
        Total number of trainable parameters (2 * n_qubits * n_layers)
    """
    
    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 1,
        entanglement: Literal['linear', 'circular', 'full'] = 'linear'
    ):
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.entanglement = entanglement
        
        # 2 rotation parameters per qubit per layer (RY and RZ)
        self.n_params = 2 * n_qubits * n_layers
        
        # Pre-compute entanglement pairs
        self.entanglement_pairs = self._get_entanglement_pairs()
    
    def _get_entanglement_pairs(self) -> List[Tuple[int, int]]:
        """Get CNOT pairs based on entanglement pattern."""
        if self.entanglement == 'linear':
            # Chain: 0→1, 1→2, 2→3, ...
            return [(i, i + 1) for i in range(self.n_qubits - 1)]
        
        elif self.entanglement == 'circular':
            # Chain + wrap: 0→1, 1→2, ..., (n-1)→0
            pairs = [(i, i + 1) for i in range(self.n_qubits - 1)]
            if self.n_qubits > 2:
                pairs.append((self.n_qubits - 1, 0))
            return pairs
        
        elif self.entanglement == 'full':
            # All pairs
            pairs = []
            for i in range(self.n_qubits):
                for j in range(self.n_qubits):
                    if i != j:
                        pairs.append((i, j))
            return pairs
        
        else:
            raise ValueError(f"Unknown entanglement pattern: {self.entanglement}")
    
    def __call__(self, params: np.ndarray):
        """
        Apply the ansatz to the quantum circuit.
        
        Parameters
        ----------
        params : ndarray
            Trainable parameters. Shape: (n_layers, n_qubits, 2) or flattened
        """
        # Reshape params if flattened
        if params.ndim == 1:
            params = params.reshape(self.n_layers, self.n_qubits, 2)
        
        for layer in range(self.n_layers):
            # Rotation layer
            for qubit in range(self.n_qubits):
                qml.RY(params[layer, qubit, 0], wires=qubit)
                qml.RZ(params[layer, qubit, 1], wires=qubit)
            
            # Entanglement layer
            for control, target in self.entanglement_pairs:
                qml.CNOT(wires=[control, target])
    
    def init_params(
        self,
        seed: Optional[int] = None,
        strategy: Literal['uniform', 'normal', 'zeros'] = 'uniform'
    ) -> np.ndarray:
        """
        Initialize parameters.
        
        Parameters
        ----------
        seed : int, optional
            Random seed for reproducibility
        strategy : str, default='uniform'
            Initialization strategy:
            - 'uniform': Uniform in [-π/4, π/4]
            - 'normal': Normal with small std
            - 'zeros': All zeros (identity-like)
            
        Returns
        -------
        params : ndarray of shape (n_layers, n_qubits, 2)
            Initialized parameters
        """
        if seed is not None:
            np.random.seed(seed)
        
        shape = (self.n_layers, self.n_qubits, 2)
        
        if strategy == 'uniform':
            return np.random.uniform(-np.pi/4, np.pi/4, size=shape)
        elif strategy == 'normal':
            return np.random.normal(0, 0.1, size=shape)
        elif strategy == 'zeros':
            return np.zeros(shape)
        else:
            raise ValueError(f"Unknown initialization strategy: {strategy}")
    
    def __repr__(self):
        return (f"StronglyEntanglingAnsatz(n_qubits={self.n_qubits}, "
                f"n_layers={self.n_layers}, entanglement='{self.entanglement}', "
                f"n_params={self.n_params})")


class HardwareEfficientAnsatz:
    """
    Hardware-Efficient Ansatz
    
    Designed for near-term quantum devices (NISQ). Uses native gates
    that are efficient on real hardware: single-qubit rotations and
    nearest-neighbor CNOTs.
    
    Circuit Structure (1 layer, 3 qubits):
    --------------------------------------
    ─── RY(θ₀) ─── RZ(θ₁) ─── ●─────────── RY(θ₆) ───
                              │
    ─── RY(θ₂) ─── RZ(θ₃) ─── X ─── ●───── RY(θ₇) ───
                                    │
    ─── RY(θ₄) ─── RZ(θ₅) ───────── X ──── RY(θ₈) ───
    
    Parameters
    ----------
    n_qubits : int
        Number of qubits
    n_layers : int, default=1
        Number of layers
    final_rotation : bool, default=True
        Whether to add a final rotation layer
        
    Attributes
    ----------
    n_params : int
        Total number of trainable parameters
    """
    
    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 1,
        final_rotation: bool = True
    ):
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.final_rotation = final_rotation
        
        # Parameters per layer: 2 rotations per qubit
        # Plus optional final rotation layer: 1 rotation per qubit
        params_per_layer = 2 * n_qubits
        self.n_params = params_per_layer * n_layers
        if final_rotation:
            self.n_params += n_qubits
    
    def __call__(self, params: np.ndarray):
        """
        Apply the ansatz to the quantum circuit.
        
        Parameters
        ----------
        params : ndarray
            Trainable parameters (flattened or structured)
        """
        # Flatten if needed
        if params.ndim > 1:
            params = params.flatten()
        
        if len(params) != self.n_params:
            raise ValueError(
                f"Expected {self.n_params} parameters, got {len(params)}"
            )
        
        idx = 0
        
        for layer in range(self.n_layers):
            # Rotation sublayer
            for qubit in range(self.n_qubits):
                qml.RY(params[idx], wires=qubit)
                idx += 1
                qml.RZ(params[idx], wires=qubit)
                idx += 1
            
            # Entanglement sublayer (linear nearest-neighbor)
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])
        
        # Final rotation layer
        if self.final_rotation:
            for qubit in range(self.n_qubits):
                qml.RY(params[idx], wires=qubit)
                idx += 1
    
    def init_params(self, seed: Optional[int] = None) -> np.ndarray:
        """
        Initialize parameters randomly.
        
        Parameters
        ----------
        seed : int, optional
            Random seed
            
        Returns
        -------
        params : ndarray of shape (n_params,)
            Initialized parameters
        """
        if seed is not None:
            np.random.seed(seed)
        
        return np.random.uniform(-np.pi/4, np.pi/4, size=self.n_params)
    
    def __repr__(self):
        return (f"HardwareEfficientAnsatz(n_qubits={self.n_qubits}, "
                f"n_layers={self.n_layers}, final_rotation={self.final_rotation}, "
                f"n_params={self.n_params})")


def draw_ansatz(
    ansatz,
    params: Optional[np.ndarray] = None,
    show: bool = True
) -> str:
    """
    Draw an ansatz circuit.
    
    Parameters
    ----------
    ansatz : BasicAnsatz, StronglyEntanglingAnsatz, or HardwareEfficientAnsatz
        The ansatz to visualize
    params : ndarray, optional
        Parameters to use. If None, uses initialized random params.
    show : bool, default=True
        Whether to print the circuit
        
    Returns
    -------
    circuit_str : str
        String representation of the circuit
    """
    if params is None:
        params = ansatz.init_params(seed=42)
    
    dev = qml.device('default.qubit', wires=ansatz.n_qubits)
    
    @qml.qnode(dev)
    def circuit(p):
        ansatz(p)
        return qml.state()
    
    circuit_str = qml.draw(circuit, decimals=2)(params)
    
    if show:
        print(f"\n{ansatz}")
        print("=" * 60)
        print(circuit_str)
    
    return circuit_str


def count_cnots(ansatz) -> int:
    """
    Count the number of CNOT gates in an ansatz.
    
    Useful for estimating circuit depth and hardware requirements.
    
    Parameters
    ----------
    ansatz : ansatz object
        The ansatz to analyze
        
    Returns
    -------
    n_cnots : int
        Number of CNOT gates per forward pass
    """
    if isinstance(ansatz, BasicAnsatz):
        return 0
    elif isinstance(ansatz, StronglyEntanglingAnsatz):
        return len(ansatz.entanglement_pairs) * ansatz.n_layers
    elif isinstance(ansatz, HardwareEfficientAnsatz):
        return (ansatz.n_qubits - 1) * ansatz.n_layers
    else:
        warnings.warn(f"Unknown ansatz type: {type(ansatz)}")
        return -1


def test_ansatze():
    """Test all ansatz implementations."""
    print("Testing Variational Ansätze...")
    print("=" * 60)
    
    # Test BasicAnsatz
    print("\n1. Testing BasicAnsatz...")
    basic = BasicAnsatz(n_qubits=2, n_layers=2, rotations=['Y', 'Z'])
    print(f"   {basic}")
    params = basic.init_params(seed=42)
    print(f"   Params shape: {params.shape}")
    draw_ansatz(basic, params, show=True)
    
    # Test StronglyEntanglingAnsatz (linear)
    print("\n2. Testing StronglyEntanglingAnsatz (linear)...")
    strong_linear = StronglyEntanglingAnsatz(n_qubits=3, n_layers=2, entanglement='linear')
    print(f"   {strong_linear}")
    print(f"   CNOT count: {count_cnots(strong_linear)}")
    params = strong_linear.init_params(seed=42)
    draw_ansatz(strong_linear, params, show=True)
    
    # Test StronglyEntanglingAnsatz (circular)
    print("\n3. Testing StronglyEntanglingAnsatz (circular)...")
    strong_circular = StronglyEntanglingAnsatz(n_qubits=3, n_layers=1, entanglement='circular')
    print(f"   {strong_circular}")
    print(f"   Entanglement pairs: {strong_circular.entanglement_pairs}")
    params = strong_circular.init_params(seed=42)
    draw_ansatz(strong_circular, params, show=True)
    
    # Test HardwareEfficientAnsatz
    print("\n4. Testing HardwareEfficientAnsatz...")
    hw_efficient = HardwareEfficientAnsatz(n_qubits=3, n_layers=2, final_rotation=True)
    print(f"   {hw_efficient}")
    print(f"   CNOT count: {count_cnots(hw_efficient)}")
    params = hw_efficient.init_params(seed=42)
    draw_ansatz(hw_efficient, params, show=True)
    
    # Test gradient computation
    print("\n5. Testing gradient computation...")
    dev = qml.device('default.qubit', wires=2)
    ansatz = StronglyEntanglingAnsatz(n_qubits=2, n_layers=1)
    
    @qml.qnode(dev)
    def circuit(params):
        ansatz(params)
        return qml.expval(qml.PauliZ(0))
    
    params = ansatz.init_params(seed=42)
    params_flat = params.flatten()
    
    # Make params require grad
    params_flat = np.array(params_flat, requires_grad=True)
    
    output = circuit(params_flat.reshape(ansatz.n_layers, ansatz.n_qubits, 2))
    print(f"   Circuit output: {output:.4f}")
    
    grad_fn = qml.grad(circuit)
    grads = grad_fn(params_flat.reshape(ansatz.n_layers, ansatz.n_qubits, 2))
    print(f"   Gradients shape: {grads.shape}")
    print(f"   Gradients: {grads.flatten()}")
    
    print("\n" + "=" * 60)
    print("All ansatz tests passed! ✓")


if __name__ == "__main__":
    test_ansatze()