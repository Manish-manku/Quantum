# pip install pennylane scikit-learn
import pennylane as qml
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# 1. Load data (keep only 2 classes)
X, y = load_iris(return_X_y=True)
mask = y < 2
X, y = X[mask], y[mask]

# 2. Scale features to [0, pi] for angle encoding
X = MinMaxScaler((0, np.pi)).fit_transform(X)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42)

# 3. Quantum kernel circuit (4 features = 4 qubits)
n = 4
dev = qml.device("default.qubit", wires=n)

@qml.qnode(dev)
def kernel_circuit(x1, x2):
    qml.AngleEmbedding(x1, wires=range(n))
    qml.adjoint(qml.AngleEmbedding)(x2, wires=range(n))
    return qml.probs(wires=range(n))

def kernel(x1, x2):
    return kernel_circuit(x1, x2)[0]   # probability of the all-zeros state

def kernel_matrix(A, B):
    return np.array([[kernel(a, b) for b in B] for a in A])

# 4. Train SVM with the quantum kernel
svm = SVC(kernel="precomputed")
svm.fit(kernel_matrix(Xtr, Xtr), ytr)

# 5. Test
pred = svm.predict(kernel_matrix(Xte, Xtr))
print("Test samples:", len(yte))
print("QSVM accuracy:", accuracy_score(yte, pred))