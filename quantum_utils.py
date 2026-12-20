import itertools

import numpy as np


def entangling_pairs(n_qubits, entanglement="linear"):
    if entanglement == "linear":
        return [(i, i + 1) for i in range(n_qubits - 1)]
    if entanglement == "circular":
        pairs = [(i, i + 1) for i in range(n_qubits - 1)]
        if n_qubits > 2:
            pairs.append((n_qubits - 1, 0))
        return pairs
    if entanglement == "full":
        return list(itertools.combinations(range(n_qubits), 2))
    raise ValueError("entanglement must be 'linear', 'circular' or 'full'")


def build_feature_map_circuit(n_qubits=4, reps=2, entanglement="linear"):
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector

    x = ParameterVector("x", n_qubits)
    circuit = QuantumCircuit(n_qubits, name="ZZFeatureMap")
    pairs = entangling_pairs(n_qubits, entanglement)
    for _ in range(reps):
        for qubit in range(n_qubits):
            circuit.h(qubit)
        for qubit in range(n_qubits):
            circuit.p(2.0 * x[qubit], qubit)
        for i, j in pairs:
            circuit.cx(i, j)
            circuit.p(2.0 * (np.pi - x[i]) * (np.pi - x[j]), j)
            circuit.cx(i, j)
        circuit.barrier()
    return circuit, x


def statevectors_qiskit(X, reps=2, entanglement="linear"):
    from qiskit.quantum_info import Statevector

    X = np.atleast_2d(np.asarray(X, dtype=float))
    circuit, params = build_feature_map_circuit(X.shape[1], reps, entanglement)
    states = []
    for row in X:
        bound = circuit.assign_parameters(dict(zip(params, row)))
        states.append(Statevector.from_instruction(bound).data)
    return np.asarray(states, dtype=complex)


def _hadamard_all(n_qubits):
    h = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2.0)
    matrix = np.array([[1.0]])
    for _ in range(n_qubits):
        matrix = np.kron(matrix, h)
    return matrix


def statevectors_numpy(X, reps=2, entanglement="linear"):
    X = np.atleast_2d(np.asarray(X, dtype=float))
    n_qubits = X.shape[1]
    dim = 2 ** n_qubits
    basis = np.arange(dim)
    bits = ((basis[:, None] >> np.arange(n_qubits)[None, :]) & 1).astype(float)
    pairs = entangling_pairs(n_qubits, entanglement)

    phase = 2.0 * (X @ bits.T)
    if pairs:
        parity = np.stack([np.abs(bits[:, i] - bits[:, j]) for i, j in pairs], axis=1)
        pair_angle = np.stack([(np.pi - X[:, i]) * (np.pi - X[:, j]) for i, j in pairs], axis=1)
        phase = phase + 2.0 * (pair_angle @ parity.T)
    diagonal = np.exp(1j * phase)

    hadamard = _hadamard_all(n_qubits)
    state = np.zeros((X.shape[0], dim), dtype=complex)
    state[:, 0] = 1.0
    for _ in range(reps):
        state = state @ hadamard.T
        state = state * diagonal
    return state


def fidelity_kernel(states_a, states_b):
    return np.abs(states_a @ states_b.conj().T) ** 2


def predict_with_bundle(bundle, angles, chunk=4000):
    angles = np.atleast_2d(np.asarray(angles, dtype=float))
    svc = bundle["svc"]
    train_states = bundle["train_states"]
    labels, scores = [], []
    for start in range(0, angles.shape[0], chunk):
        block = angles[start:start + chunk]
        states = statevectors_numpy(block, bundle["reps"], bundle["entanglement"])
        kernel = fidelity_kernel(states, train_states)
        labels.append(svc.predict(kernel))
        scores.append(svc.decision_function(kernel))
    return np.concatenate(labels).astype(int), np.concatenate(scores)


def draw_feature_map(n_qubits=4, reps=2, entanglement="linear"):
    try:
        circuit, _ = build_feature_map_circuit(n_qubits, reps, entanglement)
    except Exception as error:
        return "message", f"Install Qiskit to see the circuit diagram ({error})."

    dark_style = {
        "backgroundcolor": "#17132f",
        "textcolor": "#f2eaff",
        "gatetextcolor": "#ffffff",
        "subtextcolor": "#e6dcf5",
        "linecolor": "#e6dcf5",
        "creglinecolor": "#e6dcf5",
        "gatefacecolor": "#7a3fd1",
        "barrierfacecolor": "#68527f",
        "displaycolor": {
            "h": ("#4d9dff", "#ffffff"),
            "p": ("#bd4fae", "#ffffff"),
            "cx": ("#ff69c8", "#ffffff"),
        },
    }
    for style in (dark_style, None):
        try:
            kwargs = {"output": "mpl", "fold": 30, "scale": 0.8}
            if style is not None:
                kwargs["style"] = style
            fig = circuit.draw(**kwargs)
            fig.patch.set_facecolor("#17132f")
            return "figure", fig
        except Exception:
            continue
    try:
        return "text", str(circuit.draw(output="text", fold=120))
    except Exception as error:
        return "message", f"Circuit diagram unavailable ({error})."
