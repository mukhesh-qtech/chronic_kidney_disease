from preprocessing.preprocess import load_and_preprocess
from quantum_model.full_circuit import build_full_circuit
from quantum_model.simulator_run import run_on_simulator
from quantum_model.counts_to_prediction import predict_from_counts

from sklearn.metrics import accuracy_score


def evaluate_simulator(X_test, y_test, theta):

    predictions = []

    for i in range(40):

        print(f"Simulator Testing Sample {i+1}")

        qc = build_full_circuit(X_test[i], theta)

        counts = run_on_simulator(qc)

        pred, _ = predict_from_counts(counts)

        predictions.append(pred)

    acc = accuracy_score(y_test[:40], predictions)

    return acc


if __name__ == "__main__":

    _, X_test, _, y_test = load_and_preprocess()

    # 🔴 paste your simulator theta here
    theta = [
        1.00927942, 0.62402334, 0.08053411, 0.09303011,
        0.46351438, 0.47843576, 0.27229477, -0.07689725,
        -0.1076431, 0.37832885, -0.00840062, 0.03413404
    ]

    accuracy = evaluate_simulator(X_test, y_test, theta)

    print("\nSimulator Accuracy:", accuracy)