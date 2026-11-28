"""Quantum Machine Learning practical: Iris classification with a Variational
Quantum Classifier (PennyLane simulator) compared against a classical SVM."""

import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

try:
    import matplotlib
    matplotlib.use("Agg")  # save figures to files; no GUI window needed
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.datasets import load_iris
    from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                                 classification_report, confusion_matrix)
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import MinMaxScaler, StandardScaler
    from sklearn.svm import SVC

    from quantum_classifier import QuantumClassifier
except ImportError as error:
    print("\n[ERROR] A required library is missing:", error)
    print("Install everything with:  python -m pip install -r requirements.txt")
    print("or simply run:            run.bat")
    sys.exit(1)

SEED = 42
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


def banner(text):
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70)


def load_and_preprocess():
    iris = load_iris()
    X, y = iris.data, iris.target
    print(f"Samples: {X.shape[0]} | Features: {X.shape[1]} | Classes: {list(iris.target_names)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=SEED, stratify=y)

    # Fit scalers on training data only, then map features to [0, pi] for angle encoding.
    standard = StandardScaler().fit(X_train)
    minmax = MinMaxScaler(feature_range=(0, np.pi)).fit(standard.transform(X_train))

    def transform(data):
        return np.clip(minmax.transform(standard.transform(data)), 0, np.pi)

    print(f"Training samples: {len(X_train)} | Testing samples: {len(X_test)}")
    return transform(X_train), transform(X_test), y_train, y_test, iris.target_names


def plot_accuracy(results, path):
    names = list(results.keys())
    values = [results[n] * 100 for n in names]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    bars = ax.bar(names, values, color=["#6a5acd", "#2e8b57"])
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 1, f"{value:.2f}%",
                ha="center", fontweight="bold")
    ax.set_ylim(0, 110)
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Accuracy Comparison on Iris Test Set")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(matrices, class_names, path):
    fig, axes = plt.subplots(1, len(matrices), figsize=(11, 4.5))
    for ax, (title, matrix) in zip(axes, matrices.items()):
        ConfusionMatrixDisplay(matrix, display_labels=class_names).plot(
            ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_training(history, path):
    epochs = np.arange(1, len(history["loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.plot(epochs, history["loss"], color="#d2691e", marker="o", markersize=3)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-entropy loss")
    ax1.set_title("VQC Training Loss")
    ax1.grid(alpha=0.3)
    ax2.plot(epochs, np.array(history["accuracy"]) * 100, color="#6a5acd",
             marker="o", markersize=3)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Training accuracy (%)")
    ax2.set_ylim(0, 105)
    ax2.set_title("VQC Training Accuracy")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    np.random.seed(SEED)

    banner("STEP 1: Load and preprocess the Iris dataset")
    X_train, X_test, y_train, y_test, class_names = load_and_preprocess()

    banner("STEP 2: Train the Variational Quantum Classifier (4 qubits, simulator)")
    vqc = QuantumClassifier(n_qubits=4, n_classes=3, n_layers=3, epochs=40,
                            batch_size=15, learning_rate=0.1, seed=SEED)
    try:
        print("Circuit diagram:\n" + vqc.draw_circuit() + "\n")
    except Exception:
        pass  # drawing is optional and must never stop the practical
    vqc.fit(X_train, y_train)
    print(f"Quantum training finished in {vqc.training_time:.1f} seconds.")

    banner("STEP 3: Train the classical baseline (SVM with RBF kernel)")
    start = time.time()
    svm = SVC(kernel="rbf", random_state=SEED).fit(X_train, y_train)
    svm_time = time.time() - start
    print(f"Classical training finished in {svm_time:.3f} seconds.")

    banner("STEP 4: Evaluate both models on the test set")
    predictions = {
        "Quantum VQC": vqc.predict(X_test),
        "Classical SVM": svm.predict(X_test),
    }
    accuracies, matrices = {}, {}
    for name, y_pred in predictions.items():
        accuracies[name] = accuracy_score(y_test, y_pred)
        matrices[name] = confusion_matrix(y_test, y_pred)
        print(f"\n--- {name} ---")
        print(f"Test accuracy: {accuracies[name] * 100:.2f}%")
        print("Confusion matrix:")
        print(matrices[name])
        print(classification_report(y_test, y_pred, target_names=class_names, digits=3))

    banner("STEP 5: Summary")
    print(f"{'Model':<16}{'Test accuracy':>15}{'Training time':>16}")
    print(f"{'Quantum VQC':<16}{accuracies['Quantum VQC'] * 100:>14.2f}%{vqc.training_time:>15.1f}s")
    print(f"{'Classical SVM':<16}{accuracies['Classical SVM'] * 100:>14.2f}%{svm_time:>15.3f}s")

    banner("STEP 6: Generate graphs")
    files = {
        "accuracy_comparison.png": lambda p: plot_accuracy(accuracies, p),
        "confusion_matrices.png": lambda p: plot_confusion(matrices, class_names, p),
        "training_results.png": lambda p: plot_training(vqc.history, p),
    }
    for filename, make_plot in files.items():
        path = os.path.join(OUTPUT_DIR, filename)
        make_plot(path)
        print(f"Saved: {path}")

    print("\nPractical completed successfully.")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\n[ERROR] The practical stopped unexpectedly: {error}")
        sys.exit(1)
