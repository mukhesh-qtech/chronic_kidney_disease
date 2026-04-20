from quantum_model.full_circuit import build_full_circuit
from quantum_model.hardware_run import run_on_ibm
from quantum_model.counts_to_prediction import predict_from_counts
from sklearn.metrics import accuracy_score

def evaluate_quantum(X_test, y_test, theta):

    predictions = []

    test_samples = 40

    for i in range(test_samples):

        print(f"Testing Sample {i+1}")

        qc = build_full_circuit(X_test[i], theta)

        counts = run_on_ibm(qc)

        pred, _ = predict_from_counts(counts)

        predictions.append(pred)

    acc = accuracy_score(y_test[:test_samples], predictions)

    return acc
