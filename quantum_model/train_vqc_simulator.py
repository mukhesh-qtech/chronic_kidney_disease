import numpy as np

from preprocessing.preprocess import load_and_preprocess
from quantum_model.full_circuit import build_full_circuit
from quantum_model.simulator_run import run_on_simulator
from quantum_model.counts_to_prediction import get_probability_from_counts


def train_vqc_simulator(X_train, y_train, iterations=25):

    theta = np.random.rand(12)

    alpha = 0.1
    delta = 0.1

    for k in range(iterations):

        print(f"\nIteration {k+1}")

        delta_k = 2*np.random.randint(0,2,size=12)-1

        theta_plus = theta + delta * delta_k
        theta_minus = theta - delta * delta_k

        sample = X_train[k % len(X_train)]
        label = y_train.iloc[k % len(y_train)]

        qc_plus = build_full_circuit(sample, theta_plus)
        qc_minus = build_full_circuit(sample, theta_minus)

        counts_plus = run_on_simulator(qc_plus)
        prob_plus = get_probability_from_counts(counts_plus)

        counts_minus = run_on_simulator(qc_minus)
        prob_minus = get_probability_from_counts(counts_minus)

        loss_plus = (label - prob_plus)**2
        loss_minus = (label - prob_minus)**2

        gk = (loss_plus - loss_minus) / (2 * delta) * delta_k

        theta = theta - alpha * gk

        print("Loss:", (loss_plus + loss_minus)/2)

    return theta


if __name__ == "__main__":

    X_train, _, y_train, _ = load_and_preprocess()

    theta = train_vqc_simulator(X_train, y_train)

    print("\nFinal Theta:", theta)