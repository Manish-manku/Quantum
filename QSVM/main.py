import pennylane as qml
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay

# 1. Load Iris data (only 2 classes: setosa and versicolor)
X, y = load_iris(return_X_y=True)
X, y = X[y < 2], y[y < 2]

# 2. Scale features to [0, pi] and split into train/test
X = MinMaxScaler((0, np.pi)).fit_transform(X)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42)
order = np.argsort(ytr)                      # sort by class so the heatmap shows blocks
Xtr, ytr = Xtr[order], ytr[order]

# 3. Quantum kernel circuit (4 features = 4 qubits)
n = 4
dev = qml.device("default.qubit", wires=n)

@qml.qnode(dev)
def kernel_circuit(x1, x2):
    qml.AngleEmbedding(x1, wires=range(n))
    qml.adjoint(qml.AngleEmbedding)(x2, wires=range(n))
    return qml.probs(wires=range(n))

def kernel_matrix(A, B):
    return np.array([[kernel_circuit(a, b)[0] for b in B] for a in A])

# 4. Train QSVM (quantum kernel + classical SVM)
K_train = kernel_matrix(Xtr, Xtr)
K_test = kernel_matrix(Xte, Xtr)
qsvm = SVC(kernel="precomputed").fit(K_train, ytr)
q_pred = qsvm.predict(K_test)

# 5. Classical SVM for comparison
csvm = SVC(kernel="rbf").fit(Xtr, ytr)
c_pred = csvm.predict(Xte)

q_acc = accuracy_score(yte, q_pred)
c_acc = accuracy_score(yte, c_pred)
print("Test samples:", len(yte))
print("QSVM accuracy:", q_acc)
print("Classical SVM accuracy:", c_acc)

# 6. Plots: kernel matrix, confusion matrix, accuracy comparison
fig, ax = plt.subplots(1, 3, figsize=(15, 4))

im = ax[0].imshow(K_train, cmap="viridis")
ax[0].set_title("Quantum Kernel Matrix (train)")
plt.colorbar(im, ax=ax[0])

ConfusionMatrixDisplay.from_predictions(yte, q_pred, ax=ax[1], colorbar=False)
ax[1].set_title("QSVM Confusion Matrix")

ax[2].bar(["QSVM", "Classical SVM"], [q_acc, c_acc], color=["purple", "orange"])
ax[2].set_ylim(0, 1.1)
ax[2].set_title("Accuracy Comparison")

plt.tight_layout()
plt.savefig("qsvm_result.png")
plt.show()