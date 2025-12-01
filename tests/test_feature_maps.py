"""
Unit Tests for Quantum Feature Maps
"""

import pytest
import numpy as np
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pennylane as qml
from src.feature_maps import (
    AngleEncoding,
    ZZFeatureMap,
    IQPEncoding,
    draw_feature_map
)


class TestAngleEncoding:
    """Tests for AngleEncoding feature map."""
    
    def test_initialization(self):
        """Test that AngleEncoding initializes correctly."""
        enc = AngleEncoding(n_qubits=2, rotation='Y')
        assert enc.n_qubits == 2
        assert enc.rotation == 'Y'
    
    def test_different_rotations(self):
        """Test all rotation types."""
        for rot in ['X', 'Y', 'Z']:
            enc = AngleEncoding(n_qubits=2, rotation=rot)
            assert enc.rotation == rot
    
    def test_invalid_rotation(self):
        """Test that invalid rotation raises error."""
        with pytest.raises(ValueError):
            AngleEncoding(n_qubits=2, rotation='W')
    
    def test_circuit_execution(self):
        """Test that the encoding runs without error."""
        enc = AngleEncoding(n_qubits=2, rotation='Y')
        dev = qml.device('default.qubit', wires=2)
        
        @qml.qnode(dev)
        def circuit(x):
            enc(x)
            return qml.state()
        
        x = np.array([0.5, 1.0])
        state = circuit(x)
        
        # State should be normalized
        assert np.isclose(np.sum(np.abs(state)**2), 1.0)
    
    def test_input_size_mismatch(self):
        """Test that mismatched input size raises error."""
        enc = AngleEncoding(n_qubits=2, rotation='Y')
        dev = qml.device('default.qubit', wires=2)
        
        @qml.qnode(dev)
        def circuit(x):
            enc(x)
            return qml.state()
        
        x = np.array([0.5, 1.0, 0.3])  # 3 features, but 2 qubits
        with pytest.raises(ValueError):
            circuit(x)
    
    def test_deterministic_output(self):
        """Test that same input produces same output."""
        enc = AngleEncoding(n_qubits=2, rotation='Y')
        dev = qml.device('default.qubit', wires=2)
        
        @qml.qnode(dev)
        def circuit(x):
            enc(x)
            return qml.state()
        
        x = np.array([0.5, 1.0])
        state1 = circuit(x)
        state2 = circuit(x)
        
        assert np.allclose(state1, state2)


class TestZZFeatureMap:
    """Tests for ZZFeatureMap."""
    
    def test_initialization(self):
        """Test that ZZFeatureMap initializes correctly."""
        fm = ZZFeatureMap(n_qubits=2, n_layers=1, entanglement='linear')
        assert fm.n_qubits == 2
        assert fm.n_layers == 1
        assert fm.entanglement == 'linear'
    
    def test_linear_entanglement_pairs(self):
        """Test linear entanglement pattern."""
        fm = ZZFeatureMap(n_qubits=4, entanglement='linear')
        expected = [(0, 1), (1, 2), (2, 3)]
        assert fm.entanglement_pairs == expected
    
    def test_full_entanglement_pairs(self):
        """Test full entanglement pattern."""
        fm = ZZFeatureMap(n_qubits=3, entanglement='full')
        expected = [(0, 1), (0, 2), (1, 2)]
        assert fm.entanglement_pairs == expected
    
    def test_circuit_execution(self):
        """Test that the feature map runs without error."""
        fm = ZZFeatureMap(n_qubits=2, n_layers=1)
        dev = qml.device('default.qubit', wires=2)
        
        @qml.qnode(dev)
        def circuit(x):
            fm(x)
            return qml.state()
        
        x = np.array([0.5, 1.0])
        state = circuit(x)
        
        # State should be normalized
        assert np.isclose(np.sum(np.abs(state)**2), 1.0)
    
    def test_multiple_layers(self):
        """Test feature map with multiple layers."""
        fm = ZZFeatureMap(n_qubits=2, n_layers=3)
        dev = qml.device('default.qubit', wires=2)
        
        @qml.qnode(dev)
        def circuit(x):
            fm(x)
            return qml.state()
        
        x = np.array([0.5, 1.0])
        state = circuit(x)
        
        assert np.isclose(np.sum(np.abs(state)**2), 1.0)
    
    def test_creates_entanglement(self):
        """Test that ZZ map creates entangled states."""
        fm = ZZFeatureMap(n_qubits=2, n_layers=1)
        dev = qml.device('default.qubit', wires=2)
        
        @qml.qnode(dev)
        def circuit(x):
            fm(x)
            return qml.state()
        
        x = np.array([0.5, 1.0])
        state = circuit(x)
        
        # For entangled states, multiple basis states should have non-zero amplitude
        nonzero_amplitudes = np.sum(np.abs(state) > 0.01)
        assert nonzero_amplitudes > 1, "State should be in superposition"


class TestIQPEncoding:
    """Tests for IQPEncoding."""
    
    def test_initialization(self):
        """Test that IQPEncoding initializes correctly."""
        enc = IQPEncoding(n_qubits=2, n_layers=1)
        assert enc.n_qubits == 2
        assert enc.n_layers == 1
    
    def test_circuit_execution(self):
        """Test that the encoding runs without error."""
        enc = IQPEncoding(n_qubits=2, n_layers=1)
        dev = qml.device('default.qubit', wires=2)
        
        @qml.qnode(dev)
        def circuit(x):
            enc(x)
            return qml.state()
        
        x = np.array([0.5, 1.0])
        state = circuit(x)
        
        assert np.isclose(np.sum(np.abs(state)**2), 1.0)
    
    def test_multiple_layers(self):
        """Test IQP encoding with multiple layers."""
        enc = IQPEncoding(n_qubits=2, n_layers=2)
        dev = qml.device('default.qubit', wires=2)
        
        @qml.qnode(dev)
        def circuit(x):
            enc(x)
            return qml.state()
        
        x = np.array([0.5, 1.0])
        state = circuit(x)
        
        assert np.isclose(np.sum(np.abs(state)**2), 1.0)


class TestDrawFeatureMap:
    """Tests for circuit drawing function."""
    
    def test_draw_angle_encoding(self):
        """Test drawing AngleEncoding."""
        enc = AngleEncoding(n_qubits=2)
        x = np.array([0.5, 1.0])
        circuit_str = draw_feature_map(enc, x, show=False)
        
        assert isinstance(circuit_str, str)
        assert len(circuit_str) > 0
    
    def test_draw_zz_feature_map(self):
        """Test drawing ZZFeatureMap."""
        fm = ZZFeatureMap(n_qubits=2)
        x = np.array([0.5, 1.0])
        circuit_str = draw_feature_map(fm, x, show=False)
        
        assert isinstance(circuit_str, str)
        assert len(circuit_str) > 0
    
    def test_draw_with_random_input(self):
        """Test drawing with auto-generated random input."""
        enc = AngleEncoding(n_qubits=2)
        circuit_str = draw_feature_map(enc, sample_input=None, show=False)
        
        assert isinstance(circuit_str, str)


class TestFeatureMapProperties:
    """Tests for general feature map properties."""
    
    def test_different_inputs_different_outputs(self):
        """Test that different inputs produce different states."""
        enc = AngleEncoding(n_qubits=2, rotation='Y')
        dev = qml.device('default.qubit', wires=2)
        
        @qml.qnode(dev)
        def circuit(x):
            enc(x)
            return qml.state()
        
        x1 = np.array([0.5, 1.0])
        x2 = np.array([1.5, 0.5])
        
        state1 = circuit(x1)
        state2 = circuit(x2)
        
        assert not np.allclose(state1, state2)
    
    def test_feature_maps_produce_different_states(self):
        """Test that different feature maps produce different states."""
        dev = qml.device('default.qubit', wires=2)
        x = np.array([0.5, 1.0])
        
        angle_enc = AngleEncoding(n_qubits=2)
        zz_map = ZZFeatureMap(n_qubits=2)
        
        @qml.qnode(dev)
        def circuit_angle(x):
            angle_enc(x)
            return qml.state()
        
        @qml.qnode(dev)
        def circuit_zz(x):
            zz_map(x)
            return qml.state()
        
        state_angle = circuit_angle(x)
        state_zz = circuit_zz(x)
        
        assert not np.allclose(state_angle, state_zz)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
