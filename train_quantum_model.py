"""
train_quantum_model.py  -  Train the CIPHERGUARD Quantum SVM (QSVM).

Run once from the project folder (the one that contains app.py, scaler.pkl, pca.pkl):

    python train_quantum_model.py --data creditcard.csv

What it does
  1. Takes a small BALANCED subset of creditcard.csv (genuine + fraud).
  2. Reuses your existing scaler.pkl and pca.pkl  ->  4 PCA features per transaction.
  3. Rescales the 4 features to angles in [0, pi * bandwidth] and encodes them into a
     4-qubit quantum state with a ZZ feature map (Qiskit).
  4. Builds the quantum kernel matrix  K(x, y) = |<phi(x)|phi(y)>|^2  (exact simulation).
  5. Trains an SVM on that kernel. The kernel bandwidth and C are chosen by 5-fold
     cross-validation on the TRAINING data only (the test split is never used for tuning).
  6. Trains a Classical RBF-SVM on the SAME data/split for a fair comparison.
  7. Saves:  qsvm_model.joblib, qsvm_results.csv, qsvm_confusion_matrix.csv

Your original files (svm_model.pkl, model_results.csv, confusion_matrix.csv) are NOT touched.
"""
import argparse
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

import quantum_utils as qutil

BASE_DIR = Path(__file__).resolve().parent
FEATURE_COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


def parse_args():
    parser = argparse.ArgumentParser(description="Train the CIPHERGUARD Quantum SVM")
    parser.add_argument("--data", default="creditcard.csv", help="path to creditcard.csv")
    parser.add_argument("--per-class", type=int, default=400,
                        help="samples per class (genuine and fraud). Max fraud rows in the dataset is 492")
    parser.add_argument("--reps", type=int, default=2, help="feature-map repetitions")
    parser.add_argument("--entanglement", default="linear", choices=["linear", "circular", "full"])
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def metrics_row(name, y_true, y_pred, scores):
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1 Score": f1_score(y_true, y_pred, zero_division=0),
        "PR-AUC": average_precision_score(y_true, scores),
    }


def main():
    args = parse_args()
    started = time.time()

    # ---- 1. load data -----------------------------------------------------
    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = (Path.cwd() / data_path) if (Path.cwd() / data_path).is_file() else (BASE_DIR / data_path)
    if not data_path.is_file():
        sys.exit(f"Dataset not found: {data_path}\nUse  --data path/to/creditcard.csv")
    print(f"[1/7] Loading {data_path} ...")
    df = pd.read_csv(data_path)
    missing = [c for c in FEATURE_COLUMNS + ["Class"] if c not in df.columns]
    if missing:
        sys.exit("Dataset is missing columns: " + ", ".join(missing))

    # ---- 2. balanced subset + existing scaler/PCA --------------------------
    fraud = df[df["Class"] == 1]
    genuine = df[df["Class"] == 0]
    n_each = min(args.per_class, len(fraud), len(genuine))
    subset = pd.concat([
        fraud.sample(n=n_each, random_state=args.seed),
        genuine.sample(n=n_each, random_state=args.seed),
    ]).sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    print(f"[2/7] Balanced subset: {n_each} fraud + {n_each} genuine = {len(subset)} transactions")

    for needed in ("scaler.pkl", "pca.pkl"):
        if not (BASE_DIR / needed).is_file():
            sys.exit(f"{needed} not found next to this script ({BASE_DIR}).")
    scaler = joblib.load(BASE_DIR / "scaler.pkl")
    pca_model = joblib.load(BASE_DIR / "pca.pkl")
    reduced = pca_model.transform(scaler.transform(subset[FEATURE_COLUMNS]))
    n_qubits = reduced.shape[1]
    y = subset["Class"].astype(int).to_numpy()

    X_train_r, X_test_r, y_train, y_test = train_test_split(
        reduced, y, test_size=args.test_size, stratify=y, random_state=args.seed
    )
    print(f"[3/7] {n_qubits} PCA features -> {n_qubits} qubits | train={len(y_train)} test={len(y_test)}")

    # ---- 3. choose kernel bandwidth + C by cross-validation (train data only) ----
    print(f"[4/7] Tuning the quantum kernel (reps={args.reps}, entanglement={args.entanglement}) ...")
    best = None
    for bandwidth in (0.1, 0.25, 0.5, 1.0):
        scaler_q = MinMaxScaler(feature_range=(0.0, float(np.pi) * bandwidth)).fit(X_train_r)
        states = qutil.statevectors_numpy(scaler_q.transform(X_train_r), args.reps, args.entanglement)
        K = qutil.fidelity_kernel(states, states)
        search = GridSearchCV(SVC(kernel="precomputed"), {"C": [0.1, 1, 10, 100]}, cv=5, scoring="f1")
        search.fit(K, y_train)
        print(f"      bandwidth={bandwidth:<5} best C={search.best_params_['C']:<6} CV F1={search.best_score_:.4f}")
        if best is None or search.best_score_ > best["score"]:
            best = {"score": search.best_score_, "bandwidth": bandwidth, "C": search.best_params_["C"], "scaler": scaler_q}
    minmax = best["scaler"]
    A_train = minmax.transform(X_train_r)
    A_test = minmax.transform(X_test_r)
    print(f"      -> chosen bandwidth={best['bandwidth']}  C={best['C']}")

    # ---- 4. final quantum states + kernel (Qiskit) -------------------------
    print("[5/7] Simulating the final quantum circuits and training the Quantum SVM ...")
    try:
        train_states = qutil.statevectors_qiskit(A_train, args.reps, args.entanglement)
        test_states = qutil.statevectors_qiskit(A_test, args.reps, args.entanglement)
        engine = "Qiskit statevector simulation"
        check = qutil.statevectors_numpy(A_test[:20], args.reps, args.entanglement)
        diff = np.abs(qutil.fidelity_kernel(check, check) -
                      qutil.fidelity_kernel(test_states[:20], test_states[:20])).max()
        print(f"      Qiskit vs fast simulator kernel difference: {diff:.2e}")
    except ImportError:
        print("      Qiskit is not installed -> using the built-in exact simulator (pip install qiskit)")
        train_states = qutil.statevectors_numpy(A_train, args.reps, args.entanglement)
        test_states = qutil.statevectors_numpy(A_test, args.reps, args.entanglement)
        engine = "built-in exact statevector simulator"

    K_train = qutil.fidelity_kernel(train_states, train_states)
    K_test = qutil.fidelity_kernel(test_states, train_states)
    grid = GridSearchCV(SVC(kernel="precomputed"), {"C": [0.1, 1, 10, 100]}, cv=5, scoring="f1")
    grid.fit(K_train, y_train)
    qsvc = grid.best_estimator_
    q_pred = qsvc.predict(K_test)
    q_score = qsvc.decision_function(K_test)

    # ---- 5. classical baseline on the SAME split --------------------------
    print("[6/7] Training the Classical RBF-SVM baseline on the same data ...")
    grid_c = GridSearchCV(SVC(kernel="rbf", gamma="scale"), {"C": [0.1, 1, 10, 100]}, cv=5, scoring="f1")
    grid_c.fit(A_train, y_train)
    c_pred = grid_c.predict(A_test)
    c_score = grid_c.decision_function(A_test)

    # ---- 6. save -----------------------------------------------------------
    results = pd.DataFrame([
        metrics_row("Classical SVM", y_test, c_pred, c_score),
        metrics_row("Quantum SVM", y_test, q_pred, q_score),
    ])
    cm_c = confusion_matrix(y_test, c_pred, labels=[0, 1])
    cm_q = confusion_matrix(y_test, q_pred, labels=[0, 1])
    cm_df = pd.DataFrame({
        "Classical_Genuine": cm_c[:, 0], "Classical_Fraud": cm_c[:, 1],
        "Quantum_Genuine": cm_q[:, 0], "Quantum_Fraud": cm_q[:, 1],
    })

    bundle = {
        "svc": qsvc,
        "minmax": minmax,
        "train_states": train_states,
        "kernel_train": K_train.astype(np.float32),
        "y_train": y_train,
        "n_qubits": int(n_qubits),
        "reps": int(args.reps),
        "entanglement": args.entanglement,
        "bandwidth": float(best["bandwidth"]),
        "best_C": float(grid.best_params_["C"]),
        "cv_f1": float(grid.best_score_),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "per_class": int(n_each),
        "seed": int(args.seed),
        "simulator": engine,
    }
    joblib.dump(bundle, BASE_DIR / "qsvm_model.joblib")
    results.to_csv(BASE_DIR / "qsvm_results.csv", index=False)
    cm_df.to_csv(BASE_DIR / "qsvm_confusion_matrix.csv", index=False)

    print("[7/7] Saved qsvm_model.joblib, qsvm_results.csv, qsvm_confusion_matrix.csv")
    print("\nResults on the held-out test split (balanced subset):")
    print(results.round(4).to_string(index=False))
    print(f"\nBest C (quantum) = {bundle['best_C']} | CV F1 = {bundle['cv_f1']:.4f} | "
          f"support vectors = {int(qsvc.n_support_.sum())}")
    print(f"Simulator: {engine} | total time {time.time() - started:.1f}s")
    print("\nNow run:  streamlit run app.py")


if __name__ == "__main__":
    main()
