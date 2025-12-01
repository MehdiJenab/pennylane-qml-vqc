#!/usr/bin/env python3
"""
Step 1 Verification Script
==========================

This script verifies that:
1. All dependencies are installed correctly
2. Data loading and preprocessing works
3. Basic visualizations can be generated

Run this from the quantum_classifier directory:
    python verify_setup.py
"""

import sys

def check_imports():
    """Check that all required packages are installed."""
    print("Checking dependencies...")
    print("=" * 50)
    
    packages = {
        'pennylane': 'PennyLane',
        'numpy': 'NumPy',
        'sklearn': 'Scikit-learn',
        'matplotlib': 'Matplotlib',
        'scipy': 'SciPy'
    }
    
    all_good = True
    for module, name in packages.items():
        try:
            imported = __import__(module)
            version = getattr(imported, '__version__', 'unknown')
            print(f"  ✓ {name}: {version}")
        except ImportError:
            print(f"  ✗ {name}: NOT INSTALLED")
            all_good = False
    
    return all_good


def check_data_utils():
    """Test data utilities."""
    print("\nTesting data utilities...")
    print("=" * 50)
    
    try:
        from src.data_utils import (
            load_moons_dataset,
            load_circles_dataset,
            preprocess_data,
            get_dataset_summary
        )
        
        # Load moons dataset
        X_moons, y_moons = load_moons_dataset(n_samples=200)
        print(f"  ✓ Moons dataset loaded: {X_moons.shape}")
        
        # Load circles dataset
        X_circles, y_circles = load_circles_dataset(n_samples=200)
        print(f"  ✓ Circles dataset loaded: {X_circles.shape}")
        
        # Preprocess
        X_train, X_test, y_train, y_test, scaler = preprocess_data(X_moons, y_moons)
        print(f"  ✓ Data preprocessed: train={X_train.shape}, test={X_test.shape}")
        print(f"    Feature range: [{X_train.min():.3f}, {X_train.max():.3f}]")
        
        # Summary
        summary = get_dataset_summary(X_train, y_train)
        print(f"  ✓ Class distribution: {summary['class_distribution']}")
        
        return True
        
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False


def check_visualization():
    """Test visualization (saves to file instead of displaying)."""
    print("\nTesting visualization...")
    print("=" * 50)
    
    try:
        import matplotlib
        matplotlib.use('Agg')  # Non-interactive backend
        
        from src.data_utils import load_moons_dataset, load_circles_dataset, visualize_dataset
        
        # Create moons visualization
        X_moons, y_moons = load_moons_dataset(n_samples=200)
        fig1 = visualize_dataset(
            X_moons, y_moons, 
            title="Moons Dataset",
            save_path="moons_dataset.png"
        )
        print("  ✓ Moons visualization saved: moons_dataset.png")
        
        # Create circles visualization
        X_circles, y_circles = load_circles_dataset(n_samples=200)
        fig2 = visualize_dataset(
            X_circles, y_circles,
            title="Circles Dataset", 
            save_path="circles_dataset.png"
        )
        print("  ✓ Circles visualization saved: circles_dataset.png")
        
        return True
        
    except Exception as e:
        print(f"  ✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def check_pennylane():
    """Test basic PennyLane functionality."""
    print("\nTesting PennyLane...")
    print("=" * 50)
    
    try:
        import pennylane as qml
        import numpy as np
        
        # Create a simple quantum device
        dev = qml.device('default.qubit', wires=2)
        
        @qml.qnode(dev)
        def test_circuit(params):
            qml.RY(params[0], wires=0)
            qml.RY(params[1], wires=1)
            qml.CNOT(wires=[0, 1])
            return qml.expval(qml.PauliZ(0))
        
        # Run the circuit
        params = np.array([0.5, 0.3])
        result = test_circuit(params)
        print(f"  ✓ PennyLane circuit executed: ⟨Z⟩ = {result:.4f}")
        
        # Test gradient computation
        grad_fn = qml.grad(test_circuit)
        grads = grad_fn(params)
        print(f"  ✓ Gradients computed: {grads}")
        
        return True
        
    except Exception as e:
        print(f"  ✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all verification checks."""
    print("\n" + "=" * 50)
    print("  QUANTUM CLASSIFIER - SETUP VERIFICATION")
    print("=" * 50 + "\n")
    
    results = {
        'Dependencies': check_imports(),
        'Data Utilities': check_data_utils(),
        'Visualization': check_visualization(),
        'PennyLane': check_pennylane()
    }
    
    # Summary
    print("\n" + "=" * 50)
    print("  SUMMARY")
    print("=" * 50)
    
    all_passed = True
    for name, passed in results.items():
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"  {name}: {status}")
        if not passed:
            all_passed = False
    
    print("\n" + "=" * 50)
    if all_passed:
        print("  🎉 All checks passed! Ready for Step 2.")
    else:
        print("  ⚠️  Some checks failed. Please fix issues above.")
    print("=" * 50 + "\n")
    
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
