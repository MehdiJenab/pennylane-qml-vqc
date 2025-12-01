"""
Unit Tests for Variational Ansätze
"""

import pytest
import numpy as np
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pennylane as qml
from src.ansatz import (
    BasicAnsatz,
    StronglyEntanglingAnsatz,
    HardwareEfficientAnsatz,
    draw_ansatz,
    count_cnots
)


class TestBasicAnsatz:
    """Tests for BasicAnsatz."""
    
    def test_initialization(self):
        """Test that BasicAnsatz initializes correctly."""
        ansatz = BasicAnsatz(n_qubits=2, n_layers=2, rotations=['Y', 'Z'])
        assert ansatz.n_qubits == 2
        assert ansatz.n_layers == 2
        assert ansatz.rotations == ['Y', 'Z']
        assert ansatz.n_params == 2 * 2 * 2  # n_qubits * n_layers * n_rotations
    
    def test_default_rotations(self):
        """Test default rotations are Y and Z."""
        ansatz = BasicAnsatz(n_qubits=2, n_layers=1)
        assert ansatz.rotations == ['Y', 'Z']
    
    def test_invalid_rotation(self):
        """Test that invalid rotation raises error."""
        with pytest.raises(ValueError):
            BasicAnsatz(n_qubits=2, rotations=['Y', 'W'])
    
    def test_param_initialization(self):
        """Test parameter initialization."""
        ansatz = BasicAnsatz(n_qubits=2, n_layers=2)
        params = ansatz.init_params(seed=42)
        
        assert params.shape == (2, 2, 2)  # (n_layers, n_qubits, n_rotations)
        assert np.all(params >= -np.pi/4)
        assert np.all(params <= np.pi/4)
    
    def test_reproducible_init(self):
        """Test that same seed gives same params."""
        ansatz = BasicAnsatz(n_qubits=2, n_layers=2)
        params1 = ansatz.init_params(seed=42)
        params2 = ansatz.init_params(seed=42)
        assert np.allclose(params1, params2)
    
    def test_circuit_execution(self):
        """Test that the ansatz runs without error."""
        ansatz = BasicAnsatz(n_qubits=2, n_layers=2)
        dev = qml.device('default.qubit', wires=2)
        
        @qml.qnode(dev)
        def circuit(params):
            ansatz(params)
            return qml.state()
        
        params = ansatz.init_params(seed=42)
        state = circuit(params)
        
        # State should be normalized
        assert np.isclose(np.sum(np.abs(state)**2), 1.0)
    
    def test_flattened_params(self):
        """Test that flattened params work."""
        ansatz = BasicAnsatz(n_qubits=2, n_layers=1)
        dev = qml.device('default.qubit', wires=2)
        
        @qml.qnode(dev)
        def circuit(params):
            ansatz(params)
            return qml.state()
        
        params_flat = np.random.uniform(-np.pi, np.pi, size=ansatz.n_params)
        state = circuit(params_flat)
        
        assert np.isclose(np.sum(np.abs(state)**2), 1.0)


class TestStronglyEntanglingAnsatz:
    """Tests for StronglyEntanglingAnsatz."""
    
    def test_initialization(self):
        """Test initialization."""
        ansatz = StronglyEntanglingAnsatz(n_qubits=3, n_layers=2, entanglement='linear')
        assert ansatz.n_qubits == 3
        assert ansatz.n_layers == 2
        assert ansatz.entanglement == 'linear'
        assert ansatz.n_params == 2 * 3 * 2  # 2 rotations * n_qubits * n_layers
    
    def test_linear_entanglement(self):
        """Test linear entanglement pairs."""
        ansatz = StronglyEntanglingAnsatz(n_qubits=4, entanglement='linear')
        expected = [(0, 1), (1, 2), (2, 3)]
        assert ansatz.entanglement_pairs == expected
    
    def test_circular_entanglement(self):
        """Test circular entanglement pairs."""
        ansatz = StronglyEntanglingAnsatz(n_qubits=4, entanglement='circular')
        expected = [(0, 1), (1, 2), (2, 3), (3, 0)]
        assert ansatz.entanglement_pairs == expected
    
    def test_full_entanglement(self):
        """Test full entanglement pairs."""
        ansatz = StronglyEntanglingAnsatz(n_qubits=3, entanglement='full')
        # Should have all n*(n-1) directed pairs
        assert len(ansatz.entanglement_pairs) == 3 * 2
    
    def test_invalid_entanglement(self):
        """Test that invalid entanglement raises error."""
        with pytest.raises(ValueError):
            StronglyEntanglingAnsatz(n_qubits=2, entanglement='invalid')
    
    def test_init_strategies(self):
        """Test different initialization strategies."""
        ansatz = StronglyEntanglingAnsatz(n_qubits=2, n_layers=1)
        
        # Uniform
        params_uniform = ansatz.init_params(seed=42, strategy='uniform')
        assert params_uniform.shape == (1, 2, 2)
        
        # Normal
        params_normal = ansatz.init_params(seed=42, strategy='normal')
        assert params_normal.shape == (1, 2, 2)
        
        # Zeros
        params_zeros = ansatz.init_params(strategy='zeros')
        assert np.allclose(params_zeros, 0)
    
    def test_circuit_execution(self):
        """Test that the ansatz runs."""
        ansatz = StronglyEntanglingAnsatz(n_qubits=3, n_layers=2)
        dev = qml.device('default.qubit', wires=3)
        
        @qml.qnode(dev)
        def circuit(params):
            ansatz(params)
            return qml.state()
        
        params = ansatz.init_params(seed=42)
        state = circuit(params)
        
        assert np.isclose(np.sum(np.abs(state)**2), 1.0)
    
    def test_creates_entanglement(self):
        """Test that the ansatz creates entangled states."""
        ansatz = StronglyEntanglingAnsatz(n_qubits=2, n_layers=1)
        dev = qml.device('default.qubit', wires=2)
        
        @qml.qnode(dev)
        def circuit(params):
            ansatz(params)
            return qml.state()
        
        # Non-zero params should create entanglement
        params = np.array([[[np.pi/4, np.pi/4], [np.pi/4, np.pi/4]]])
        state = circuit(params)
        
        # Multiple basis states should have non-zero amplitude
        nonzero = np.sum(np.abs(state) > 0.01)
        assert nonzero > 1


class TestHardwareEfficientAnsatz:
    """Tests for HardwareEfficientAnsatz."""
    
    def test_initialization(self):
        """Test initialization."""
        ansatz = HardwareEfficientAnsatz(n_qubits=3, n_layers=2, final_rotation=True)
        assert ansatz.n_qubits == 3
        assert ansatz.n_layers == 2
        assert ansatz.final_rotation == True
        # 2 rotations * 3 qubits * 2 layers + 3 final rotations
        assert ansatz.n_params == 2 * 3 * 2 + 3
    
    def test_without_final_rotation(self):
        """Test without final rotation layer."""
        ansatz = HardwareEfficientAnsatz(n_qubits=3, n_layers=2, final_rotation=False)
        assert ansatz.n_params == 2 * 3 * 2  # No extra final layer
    
    def test_param_count_mismatch(self):
        """Test that wrong param count raises error."""
        ansatz = HardwareEfficientAnsatz(n_qubits=2, n_layers=1)
        dev = qml.device('default.qubit', wires=2)
        
        @qml.qnode(dev)
        def circuit(params):
            ansatz(params)
            return qml.state()
        
        wrong_params = np.zeros(10)  # Wrong number
        with pytest.raises(ValueError):
            circuit(wrong_params)
    
    def test_circuit_execution(self):
        """Test that the ansatz runs."""
        ansatz = HardwareEfficientAnsatz(n_qubits=3, n_layers=2)
        dev = qml.device('default.qubit', wires=3)
        
        @qml.qnode(dev)
        def circuit(params):
            ansatz(params)
            return qml.state()
        
        params = ansatz.init_params(seed=42)
        state = circuit(params)
        
        assert np.isclose(np.sum(np.abs(state)**2), 1.0)


class TestCountCnots:
    """Tests for CNOT counting utility."""
    
    def test_basic_has_no_cnots(self):
        """BasicAnsatz should have no CNOTs."""
        ansatz = BasicAnsatz(n_qubits=3, n_layers=2)
        assert count_cnots(ansatz) == 0
    
    def test_strongly_entangling_cnots(self):
        """Test CNOT count for StronglyEntanglingAnsatz."""
        # Linear: n_qubits-1 CNOTs per layer
        ansatz = StronglyEntanglingAnsatz(n_qubits=4, n_layers=2, entanglement='linear')
        expected = 3 * 2  # (n_qubits-1) * n_layers
        assert count_cnots(ansatz) == expected
    
    def test_hardware_efficient_cnots(self):
        """Test CNOT count for HardwareEfficientAnsatz."""
        ansatz = HardwareEfficientAnsatz(n_qubits=4, n_layers=3)
        expected = 3 * 3  # (n_qubits-1) * n_layers
        assert count_cnots(ansatz) == expected


class TestDrawAnsatz:
    """Tests for ansatz drawing."""
    
    def test_draw_basic(self):
        """Test drawing BasicAnsatz."""
        ansatz = BasicAnsatz(n_qubits=2, n_layers=1)
        circuit_str = draw_ansatz(ansatz, show=False)
        assert isinstance(circuit_str, str)
        assert len(circuit_str) > 0
    
    def test_draw_strongly_entangling(self):
        """Test drawing StronglyEntanglingAnsatz."""
        ansatz = StronglyEntanglingAnsatz(n_qubits=2, n_layers=1)
        circuit_str = draw_ansatz(ansatz, show=False)
        assert isinstance(circuit_str, str)
    
    def test_draw_hardware_efficient(self):
        """Test drawing HardwareEfficientAnsatz."""
        ansatz = HardwareEfficientAnsatz(n_qubits=2, n_layers=1)
        circuit_str = draw_ansatz(ansatz, show=False)
        assert isinstance(circuit_str, str)


class TestGradients:
    """Tests for gradient computation through ansätze."""
    
    def test_basic_gradients(self):
        """Test gradients through BasicAnsatz."""
        ansatz = BasicAnsatz(n_qubits=2, n_layers=1)
        dev = qml.device('default.qubit', wires=2)
        
        @qml.qnode(dev)
        def circuit(params):
            ansatz(params)
            return qml.expval(qml.PauliZ(0))
        
        params = qml.numpy.array(ansatz.init_params(seed=42), requires_grad=True)
        
        grad_fn = qml.grad(circuit)
        grads = grad_fn(params)
        
        # Gradients should exist and have correct shape
        assert grads.shape == params.shape
    
    def test_strongly_entangling_gradients(self):
        """Test gradients through StronglyEntanglingAnsatz."""
        ansatz = StronglyEntanglingAnsatz(n_qubits=2, n_layers=1)
        dev = qml.device('default.qubit', wires=2)
        
        @qml.qnode(dev)
        def circuit(params):
            ansatz(params)
            return qml.expval(qml.PauliZ(0))
        
        params = qml.numpy.array(ansatz.init_params(seed=42), requires_grad=True)
        
        grad_fn = qml.grad(circuit)
        grads = grad_fn(params)
        
        assert grads.shape == params.shape
        # At least some gradients should be non-zero
        assert np.any(np.abs(grads) > 1e-10)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])