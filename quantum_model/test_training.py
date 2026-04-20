from preprocessing.preprocess import load_and_preprocess
from quantum_model.train_vqc import train_vqc

X_train, _, y_train, _ = load_and_preprocess()

theta = train_vqc(X_train, y_train, iterations=25)

print("\nFinal Trained Theta:", theta)
