import pennylane as qml
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# 1. Load Iris data (only 2 classes: setosa and versicolor)
X, y = load_iris(return_X_y=True)
X, y = X[y < 2], y[y < 2]

# 2. Scale features to [0, pi] and split into train/test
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

def kernel_matrix(A, B):
    return np.array([[kernel_circuit(a, b)[0] for b in B] for a in A])

# 4. Train QSVM (quantum kernel + classical SVM)
K_train = kernel_matrix(Xtr, Xtr)
K_test = kernel_matrix(Xte, Xtr)
q_pred = SVC(kernel="precomputed").fit(K_train, ytr).predict(K_test)

# 5. Classical SVM for comparison
c_pred = SVC(kernel="rbf").fit(Xtr, ytr).predict(Xte)

q_acc = accuracy_score(yte, q_pred)
c_acc = accuracy_score(yte, c_pred)
print("Test samples:", len(yte))
print("QSVM accuracy:", q_acc)
print("Classical SVM accuracy:", c_acc)

# 6. Accuracy vs number of training samples (reuses the kernel matrices)
sizes = [10, 20, 30, 50, 70]
accs = []
for m in sizes:
    model = SVC(kernel="precomputed").fit(K_train[:m, :m], ytr[:m])
    accs.append(accuracy_score(yte, model.predict(K_test[:, :m])))

# 7. Three easy graphs
fig, ax = plt.subplots(1, 3, figsize=(15, 4))

# Graph 1: Scatter plot (petal length vs petal width) of test data
ax[0].scatter(Xte[q_pred == 0, 2], Xte[q_pred == 0, 3], c="blue", label="Setosa")
ax[0].scatter(Xte[q_pred == 1, 2], Xte[q_pred == 1, 3], c="red", label="Versicolor")
ax[0].set_xlabel("Petal length (scaled)")
ax[0].set_ylabel("Petal width (scaled)")
ax[0].set_title("QSVM Predicted Classes")
ax[0].legend()

# Graph 2: Bar chart comparing accuracy
ax[1].bar(["QSVM", "Classical SVM"], [q_acc, c_acc], color=["purple", "orange"])
ax[1].set_ylim(0, 1.1)
ax[1].set_ylabel("Accuracy")
ax[1].set_title("Accuracy Comparison")

# Graph 3: Line graph of accuracy vs training size
ax[2].plot(sizes, accs, marker="o", color="green")
ax[2].set_ylim(0, 1.1)
ax[2].set_xlabel("Number of training samples")
ax[2].set_ylabel("Accuracy")
ax[2].set_title("QSVM Accuracy vs Training Size")

plt.tight_layout()
plt.savefig("qsvm_result.png")
plt.show()