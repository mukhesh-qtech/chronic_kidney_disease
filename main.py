from preprocessing.preprocess import load_and_preprocess
from classical_models.classical_train import train_classical_models
from evaluation.metrics import evaluate

X_train, X_test, y_train, y_test = load_and_preprocess()

svm, rf = train_classical_models(X_train, y_train)

print("SVM Results:")
print(evaluate(svm, X_test, y_test))

print("\nRandom Forest Results:")
print(evaluate(rf, X_test, y_test))
