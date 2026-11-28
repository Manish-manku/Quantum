"""Variational Quantum Classifier (VQC) built with PennyLane's default.qubit simulator."""

import time

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp


class QuantumClassifier:
    """Hybrid quantum-classical classifier.

    Quantum part  : 4-qubit circuit (angle embedding + trainable entangling layers).
    Classical part: softmax / cross-entropy loss and the Adam optimizer, which
                    update the circuit weights on the CPU.
    """

    def __init__(self, n_qubits=4, n_classes=3, n_layers=3, epochs=40,
                 batch_size=15, learning_rate=0.1, logit_scale=3.0, seed=42):
        self.n_qubits = n_qubits
        self.n_classes = n_classes
        self.n_layers = n_layers
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.logit_scale = logit_scale
        self.seed = seed

        self.history = {"loss": [], "accuracy": []}
        self.training_time = 0.0

        self.device = qml.device("default.qubit", wires=n_qubits)
        self._circuit = qml.QNode(self._circuit_function, self.device,
                                  interface="autograd", diff_method="backprop")

        shape = qml.StronglyEntanglingLayers.shape(n_layers=n_layers, n_wires=n_qubits)
        rng = np.random.default_rng(seed)
        self.weights = pnp.array(rng.uniform(0, 2 * np.pi, size=shape), requires_grad=True)

    # ----------------------------------------------------------------- circuit
    def _circuit_function(self, weights, features):
        qml.AngleEmbedding(features, wires=range(self.n_qubits), rotation="Y")
        qml.StronglyEntanglingLayers(weights, wires=range(self.n_qubits))
        return tuple(qml.expval(qml.PauliZ(i)) for i in range(self.n_classes))

    def draw_circuit(self):
        """Return a text drawing of the circuit (one sample input)."""
        sample = pnp.array(np.linspace(0.2, 2.8, self.n_qubits), requires_grad=False)
        return qml.draw(self._circuit)(self.weights, sample)

    # ------------------------------------------------------- forward and loss
    def _logits(self, weights, features):
        outputs = self._circuit(weights, features)
        return pnp.stack(list(outputs), axis=1) * self.logit_scale

    def _loss(self, weights, features, one_hot):
        logits = self._logits(weights, features)
        log_probs = logits - pnp.log(pnp.sum(pnp.exp(logits), axis=1, keepdims=True))
        return -pnp.mean(pnp.sum(one_hot * log_probs, axis=1))

    # ---------------------------------------------------------------- predict
    def predict_proba(self, X):
        features = pnp.array(X, requires_grad=False)
        logits = np.array(self._logits(self.weights, features))
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        return exp / exp.sum(axis=1, keepdims=True)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

    # -------------------------------------------------------------------- fit
    def fit(self, X, y, verbose=True):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        one_hot_all = np.eye(self.n_classes)[y]
        optimizer = qml.AdamOptimizer(stepsize=self.learning_rate)
        rng = np.random.default_rng(self.seed)
        n_samples = len(X)

        start = time.time()
        for epoch in range(1, self.epochs + 1):
            order = rng.permutation(n_samples)
            for begin in range(0, n_samples, self.batch_size):
                idx = order[begin:begin + self.batch_size]
                batch_x = pnp.array(X[idx], requires_grad=False)
                batch_y = pnp.array(one_hot_all[idx], requires_grad=False)
                self.weights = optimizer.step(
                    lambda w: self._loss(w, batch_x, batch_y), self.weights)

            full_x = pnp.array(X, requires_grad=False)
            full_y = pnp.array(one_hot_all, requires_grad=False)
            loss = float(self._loss(self.weights, full_x, full_y))
            accuracy = float(np.mean(self.predict(X) == y))
            self.history["loss"].append(loss)
            self.history["accuracy"].append(accuracy)

            if verbose and (epoch == 1 or epoch % 5 == 0 or epoch == self.epochs):
                print(f"   Epoch {epoch:3d}/{self.epochs} | loss = {loss:.4f} | "
                      f"train accuracy = {accuracy * 100:5.1f}%")

        self.training_time = time.time() - start
        return self
