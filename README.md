# Variational Quantum Classifier (VQC)

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/PennyLane-0.38+-green.svg" alt="PennyLane">
  <img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License">
  <img src="https://img.shields.io/badge/Tests-Passing-brightgreen.svg" alt="Tests">
</p>

<p align="center">
  <b>A quantum machine learning classifier built from scratch using PennyLane</b>
</p>

---

## 🎯 Overview

This project implements a **Variational Quantum Classifier (VQC)** that demonstrates hybrid quantum-classical machine learning. The classifier uses parameterized quantum circuits to learn decision boundaries for binary classification tasks.

### Key Features

- 🔬 **Multiple quantum feature maps** (Angle, ZZ, IQP encoding)
- 🧠 **Configurable variational ansätze** (Basic, Strongly Entangling, Hardware-Efficient)
- 📊 **Comprehensive visualization** (decision boundaries, training curves, comparisons)
- 🏆 **Classical baseline comparisons** (SVM, Logistic Regression, MLP)
- 📓 **Interactive Jupyter tutorial**
- ✅ **Fully tested** (80+ unit tests)

---

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone git@github.com:MehdiJenab/pennylane-qml-vqc.git
cd pennylane-qml-vqc

# Create virtual environment (recommended)
conda create -n quantum python=3.10
conda activate quantum

# If conda isn't installed, use Python venv instead
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Verify installation
PYTHONPATH=. python verify_setup.py
```

### Basic Usage

```python
from src import QuantumClassifier, load_moons_dataset, preprocess_data

# Load and preprocess data
X, y = load_moons_dataset(n_samples=200)
X_train, X_test, y_train, y_test, _ = preprocess_data(X, y)

# Create and train classifier
clf = QuantumClassifier(n_qubits=2, n_layers=3, feature_map='zz')
clf.fit(X_train, y_train, epochs=50, learning_rate=0.1)

# Evaluate
accuracy = clf.score(X_test, y_test)
print(f"Accuracy: {accuracy:.2%}")
```

---

## 📁 Project Structure

```
pennylane-qml-vqc/
├── README.md                    # This file
├── requirements.txt             # Dependencies
├── verify_setup.py             # Installation verification
├── .gitignore
│
├── src/                        # Source code
│   ├── __init__.py
│   ├── data_utils.py           # Dataset loading & preprocessing
│   ├── feature_maps.py         # Quantum feature map implementations
│   ├── ansatz.py               # Variational circuit ansätze
│   ├── classifier.py           # Main QuantumClassifier class
│   ├── training.py             # Training utilities & baselines
│   └── visualization.py        # Plotting functions
│
├── notebooks/                  # Jupyter notebooks
│   └── VQC_Tutorial.ipynb      # Comprehensive tutorial
│
└── tests/                      # Unit tests
    ├── test_data_utils.py
    ├── test_feature_maps.py
    ├── test_ansatz.py
    ├── test_classifier.py
    ├── test_training.py
    └── test_visualization.py
```

---

## 🔬 How It Works

### Circuit Architecture

```
|0⟩ ─── [Feature Map(x)] ─── [Ansatz(θ)] ─── Measure ⟨Z⟩ ─── ŷ
```

1. **Data Encoding**: Classical data is encoded into quantum states using feature maps
2. **Variational Circuit**: Parameterized gates transform the encoded state
3. **Measurement**: Expectation value ⟨Z⟩ determines the classification

### Feature Maps

| Feature Map | Description | Use Case |
|-------------|-------------|----------|
| `AngleEncoding` | Simple rotation encoding | Baseline, fast |
| `ZZFeatureMap` | Entangling encoding | Non-linear patterns |
| `IQPEncoding` | Diagonal gate encoding | Complex patterns |

### Ansätze

| Ansatz | Description | Parameters |
|--------|-------------|------------|
| `BasicAnsatz` | Rotations only | 2 × n_qubits × n_layers |
| `StronglyEntanglingAnsatz` | Rotations + CNOTs | 2 × n_qubits × n_layers |
| `HardwareEfficientAnsatz` | NISQ-friendly | Varies |

---

## 📊 Results

### Decision Boundary Comparison

The quantum classifier learns non-linear decision boundaries on the moons dataset:

```
Quantum Classifier: 85-95% accuracy (varies with configuration)
SVM (RBF):          85-90% accuracy
Logistic Regression: 80-85% accuracy
```

### Training Convergence

Typical training shows convergence within 30-50 epochs with Adam optimizer.

---

## 🧪 Running Tests

```bash
# Run all tests
PYTHONPATH=. pytest tests/ -v

# Run specific test file
PYTHONPATH=. pytest tests/test_classifier.py -v

# Run with coverage
PYTHONPATH=. pytest tests/ -v --cov=src
```

---

## 📓 Tutorial

For a comprehensive walkthrough, open the Jupyter notebook:

```bash
cd notebooks
jupyter notebook VQC_Tutorial.ipynb
```

The tutorial covers:
1. Data loading and preprocessing
2. Understanding quantum feature maps
3. Designing variational ansätze
4. Training and optimization
5. Evaluation and visualization
6. Comparison with classical methods

---

## 🔧 Configuration Options

### QuantumClassifier Parameters

```python
QuantumClassifier(
    n_qubits=2,                        # Number of qubits (= features)
    feature_map='zz',                  # 'angle', 'zz', or 'iqp'
    ansatz='strongly_entangling',      # 'basic', 'strongly_entangling', 'hardware_efficient'
    n_layers=3,                        # Ansatz depth
    device='default.qubit'             # PennyLane device
)
```

### Training Parameters

```python
clf.fit(
    X_train, y_train,
    epochs=100,                        # Training iterations
    learning_rate=0.1,                 # Step size
    optimizer='adam',                  # 'sgd', 'adam', 'nesterov'
    loss='mse',                        # 'mse' or 'cross_entropy'
    batch_size=None,                   # None for full batch
    X_val=X_test, y_val=y_test,       # Validation data
    early_stopping=10                  # Patience for early stopping
)
```

---

## 🔮 Future Improvements

- [ ] Quantum kernel methods
- [ ] Noise simulation for NISQ devices
- [ ] Barren plateau analysis
- [ ] Multi-class classification
- [ ] Real hardware execution (IBM Quantum, Amazon Braket)
- [ ] Streamlit interactive demo

---

## 📚 References

1. Schuld, M., & Petruccione, F. (2021). *Machine Learning with Quantum Computers*. Springer.

2. Havlíček, V., et al. (2019). Supervised learning with quantum-enhanced feature spaces. *Nature*, 567(7747), 209-212.

3. Cerezo, M., et al. (2021). Variational quantum algorithms. *Nature Reviews Physics*, 3(9), 625-644.

4. [PennyLane QML Documentation](https://pennylane.ai/qml/)

---

## 📄 License

MIT License - see [LICENSE](LICENSE) file for details.

---

## 👤 Author

**Mehdi Jenab**

- GitHub: [@MehdiJenab](https://github.com/MehdiJenab)
- LinkedIn: [Mehdi Jenab, PhD](https://www.linkedin.com/in/mehdi-jenab-phd/)

---

<p align="center">
  Made with ❤️ and quantum superposition
</p>
