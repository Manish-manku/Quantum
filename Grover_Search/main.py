"""Grover's Search Algorithm practical (Qiskit, local simulator).

Defaults run with no arguments:  python main.py
Optional settings:               python main.py --qubits 5 --target 10110 --shots 2048
"""

import argparse
import math
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

try:
    import matplotlib
    matplotlib.use("Agg")  # save the graph to a file; no GUI window needed
    import matplotlib.pyplot as plt
    from qiskit import QuantumCircuit, transpile
    from qiskit.providers.basic_provider import BasicSimulator
except ImportError as error:
    print("\n[ERROR] A required library is missing:", error)
    print("Install everything with:  python -m pip install -r requirements.txt")
    print("or simply run:            run.bat")
    sys.exit(1)

# ----------------------------------------------------------------------------
# Default configuration (can be overridden from the command line)
# ----------------------------------------------------------------------------
NUM_QUBITS = 4          # search space has 2**NUM_QUBITS items (allowed: 2 to 5)
TARGET = "1011"         # secret item, written as a binary string of NUM_QUBITS bits
SHOTS = 1024            # number of times the circuit is measured
SEED = 42               # makes the simulator results repeatable
OUTPUT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "grover_results.png")


def banner(text):
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70)


def parse_arguments():
    parser = argparse.ArgumentParser(description="Grover's search on a local Qiskit simulator")
    parser.add_argument("--qubits", type=int, default=NUM_QUBITS, help="number of qubits (2 to 5)")
    parser.add_argument("--target", type=str, default=None,
                        help="secret binary string, e.g. 1011 (default depends on --qubits)")
    parser.add_argument("--shots", type=int, default=SHOTS, help="number of measurements")
    return parser.parse_args()


def validate(num_qubits, target, shots):
    if not 2 <= num_qubits <= 5:
        raise ValueError("The number of qubits must be between 2 and 5.")
    if len(target) != num_qubits or any(bit not in "01" for bit in target):
        raise ValueError(f"The target must be a binary string of exactly {num_qubits} bits, e.g. "
                         f"'{'1' * num_qubits}'. You entered '{target}'.")
    if shots < 1:
        raise ValueError("The number of shots must be at least 1.")


def optimal_iterations(num_qubits):
    """Grover's optimal number of iterations: floor(pi/4 * sqrt(N))."""
    return max(1, math.floor(math.pi / 4 * math.sqrt(2 ** num_qubits)))


def multi_controlled_z(circuit, num_qubits):
    """Flip the phase of the |11...1> state (Z gate controlled by all other qubits)."""
    last = num_qubits - 1
    circuit.h(last)
    circuit.mcx(list(range(last)), last)
    circuit.h(last)


def apply_oracle(circuit, num_qubits, target):
    """Oracle: flips the phase of the target state only.

    Qiskit orders bits right-to-left, so qubit i holds character target[n-1-i].
    Qubits whose target bit is 0 are wrapped in X gates so the target becomes |11...1>.
    """
    zero_qubits = [i for i in range(num_qubits) if target[num_qubits - 1 - i] == "0"]
    for qubit in zero_qubits:
        circuit.x(qubit)
    multi_controlled_z(circuit, num_qubits)
    for qubit in zero_qubits:
        circuit.x(qubit)


def apply_diffuser(circuit, num_qubits):
    """Grover diffusion operator: inversion about the average amplitude."""
    qubits = list(range(num_qubits))
    for qubit in qubits:
        circuit.h(qubit)
    for qubit in qubits:
        circuit.x(qubit)
    multi_controlled_z(circuit, num_qubits)
    for qubit in qubits:
        circuit.x(qubit)
    for qubit in qubits:
        circuit.h(qubit)


def build_grover_circuit(num_qubits, target, iterations):
    circuit = QuantumCircuit(num_qubits, name="Grover")
    for qubit in range(num_qubits):          # uniform superposition over all items
        circuit.h(qubit)
    for _ in range(iterations):              # one oracle query per iteration
        apply_oracle(circuit, num_qubits, target)
        apply_diffuser(circuit, num_qubits)
    circuit.measure_all()
    return circuit


def run_circuit(circuit, shots):
    backend = BasicSimulator()
    compiled = transpile(circuit, backend)
    result = backend.run(compiled, shots=shots, seed_simulator=SEED).result()
    return result.get_counts()


def full_probabilities(counts, num_qubits, shots):
    states = [format(i, f"0{num_qubits}b") for i in range(2 ** num_qubits)]
    return states, [counts.get(state, 0) / shots for state in states]


def classical_search(num_qubits, target):
    """Brute-force search: test every item in order and count the oracle queries."""
    queries = 0
    for value in range(2 ** num_qubits):
        queries += 1
        if format(value, f"0{num_qubits}b") == target:
            return value, queries
    raise RuntimeError("Target not found in the search space.")


def success_by_iterations(num_qubits, target, shots, max_iterations):
    """Measured success probability of Grover's search for 0..max_iterations iterations."""
    probabilities = []
    for iterations in range(max_iterations + 1):
        counts = run_circuit(build_grover_circuit(num_qubits, target, iterations), shots)
        probabilities.append(counts.get(target, 0) / shots)
    return probabilities


def make_graph(states, probabilities, target, iteration_curve, optimal, classical_queries,
               classical_average, grover_queries, path):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    colors = ["#d62728" if state == target else "#4c72b0" for state in states]
    axes[0].bar(states, probabilities, color=colors)
    axes[0].set_title(f"Measurement Probabilities (target = {target}, red)")
    axes[0].set_xlabel("Search state")
    axes[0].set_ylabel("Probability")
    axes[0].set_ylim(0, 1.05)
    axes[0].tick_params(axis="x", rotation=90)

    axes[1].plot(range(len(iteration_curve)), iteration_curve, marker="o", color="#2e8b57")
    axes[1].axvline(optimal, color="#d62728", linestyle="--", label=f"Optimal = {optimal}")
    axes[1].set_title("Success Probability vs Grover Iterations")
    axes[1].set_xlabel("Number of Grover iterations")
    axes[1].set_ylabel("Probability of measuring the target")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    labels = ["Classical\n(worst case)", "Classical\n(average)", "Grover\n(oracle queries)"]
    values = [len(states), classical_average, grover_queries]
    bars = axes[2].bar(labels, values, color=["#8c564b", "#ff7f0e", "#6a5acd"])
    for bar, value in zip(bars, values):
        axes[2].text(bar.get_x() + bar.get_width() / 2, value + 0.1, f"{value:g}",
                     ha="center", fontweight="bold")
    axes[2].set_title("Number of Oracle Queries")
    axes[2].set_ylabel("Queries")
    axes[2].set_ylim(0, max(values) * 1.2)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    args = parse_arguments()
    num_qubits = args.qubits
    target = args.target if args.target is not None else (
        TARGET if num_qubits == NUM_QUBITS else "1" * num_qubits)
    shots = args.shots
    validate(num_qubits, target, shots)

    search_space = 2 ** num_qubits
    iterations = optimal_iterations(num_qubits)

    banner("STEP 1: Create the search space")
    print(f"Qubits: {num_qubits} | Search space size N = 2^{num_qubits} = {search_space} items")
    print(f"Items: {', '.join(format(i, f'0{num_qubits}b') for i in range(search_space))}")
    print(f"Secret target item: {target} (decimal {int(target, 2)})")

    banner("STEP 2: Build the Grover circuit")
    print("Hadamard gates -> superposition of all items")
    print(f"Optimal number of Grover iterations: floor(pi/4 * sqrt(N)) = {iterations}")
    circuit = build_grover_circuit(num_qubits, target, iterations)
    try:
        print(circuit.draw(output="text", fold=120))
    except Exception:
        print("(Circuit drawing is not available in this terminal.)")
    print(f"Circuit depth: {circuit.depth()} | Total gates: {sum(circuit.count_ops().values())}")

    banner("STEP 3: Run on the local simulator and measure")
    counts = run_circuit(circuit, shots)
    states, probabilities = full_probabilities(counts, num_qubits, shots)
    print(f"Shots: {shots}")
    print(f"{'State':<10}{'Counts':>8}{'Probability':>14}")
    for state, probability in sorted(zip(states, probabilities), key=lambda item: -item[1]):
        if counts.get(state, 0) > 0:
            marker = "  <-- target" if state == target else ""
            print(f"{state:<10}{counts[state]:>8}{probability * 100:>13.2f}%{marker}")

    banner("STEP 4: Identify the marked item")
    found = max(counts, key=counts.get)
    success_probability = counts.get(target, 0) / shots
    print(f"Target item           : {target}")
    print(f"Most measured item    : {found}")
    print(f"Search success prob.  : {success_probability * 100:.2f}%")
    print("Result                : " + ("SUCCESS - Grover's search found the marked item."
                                         if found == target else "FAILED - target not found."))

    banner("STEP 5: Compare with classical brute-force search")
    classical_index, classical_queries = classical_search(num_qubits, target)
    classical_average = (search_space + 1) / 2
    print(f"Classical search found {target} at index {classical_index} "
          f"after {classical_queries} oracle queries.")
    print(f"{'Method':<32}{'Oracle queries':>16}")
    print(f"{'Classical (this target)':<32}{classical_queries:>16}")
    print(f"{'Classical (average case)':<32}{classical_average:>16g}")
    print(f"{'Classical (worst case)':<32}{search_space:>16}")
    print(f"{'Grover (every run)':<32}{iterations:>16}")

    banner("STEP 6: Generate the graph")
    curve = success_by_iterations(num_qubits, target, shots, 2 * iterations + 1)
    make_graph(states, probabilities, target, curve, iterations, classical_queries,
               classical_average, iterations, OUTPUT_FILE)
    print(f"Saved: {OUTPUT_FILE}")
    print("\nPractical completed successfully.")


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        print(f"\n[INPUT ERROR] {error}")
        sys.exit(1)
    except Exception as error:
        print(f"\n[ERROR] The practical stopped unexpectedly: {error}")
        sys.exit(1)
