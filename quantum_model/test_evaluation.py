from preprocessing.preprocess import load_and_preprocess
from quantum_model.evaluate_vqc import evaluate_quantum

theta = [1.2154778137651616, 0.024247277658023814, 0.6573748595238199, 0.41244315037516666, 0.9030787372663992, 0.9324177238530352, 0.4278420773780133, 0.5268120697833546, 0.05718795169520985, 0.7614066910302212, 0.16621479329516642, 0.8817332400654591]

_, X_test, _, y_test = load_and_preprocess()

accuracy = evaluate_quantum(X_test, y_test, theta)

print("\nQuantum Model Accuracy (40 Samples):", accuracy)
