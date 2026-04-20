import numpy as np
import csv
import os
from quantum_model.full_circuit import build_full_circuit
from quantum_model.hardware_run import run_on_ibm
from quantum_model.counts_to_prediction import get_probability_from_counts


def train_vqc(X_train, y_train, iterations=20):

    # ---- Absolute path for results folder ----
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir = os.path.join(base_dir, "results")

    os.makedirs(results_dir, exist_ok=True)

    log_path = os.path.join(results_dir, "training_log.csv")

    # ---- Fresh random initialization for 6-qubit PQC ----
    theta = np.random.rand(12)

    alpha = 0.1
    delta = 0.1

    with open(log_path, mode='w', newline='') as file:

        writer = csv.writer(file)
        writer.writerow(["Iteration", "Loss+", "Loss-", "Theta"])
        file.flush()

        for k in range(iterations):

            print(f"\nIteration {k+1}")

            # SPSA perturbation vector
            delta_k = 2*np.random.randint(0, 2, size=12) - 1

            theta_plus = theta + delta * delta_k
            theta_minus = theta - delta * delta_k

            sample = X_train[k % len(X_train)]
            label = y_train.iloc[k % len(y_train)]

            qc_plus = build_full_circuit(sample, theta_plus)
            qc_minus = build_full_circuit(sample, theta_minus)

            counts_plus = run_on_ibm(qc_plus)
            prob_plus = get_probability_from_counts(counts_plus)

            counts_minus = run_on_ibm(qc_minus)
            prob_minus = get_probability_from_counts(counts_minus)

            loss_plus = (label - prob_plus)**2
            loss_minus = (label - prob_minus)**2

            gk = (loss_plus - loss_minus) / (2 * delta) * delta_k

            theta = theta - alpha * gk

            writer.writerow([k+1, loss_plus, loss_minus, theta.tolist()])
            file.flush()

            print("Updated Theta:", theta)

    return theta
