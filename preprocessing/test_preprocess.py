from preprocess import load_and_preprocess
import numpy as np

X_train, X_test, y_train, y_test = load_and_preprocess()

print("Train Shape:", X_train.shape)
print("Test Shape:", X_test.shape)

print("\nSample Training Features:")
print(X_train[:5])

print("\nSample Training Labels:")
print(y_train.head())

print("\nCheck Missing Values in Train:", np.isnan(X_train).sum())
print("Check Missing Values in Test:", np.isnan(X_test).sum())

print("\nUnique Labels in Train:", set(y_train))
print("Unique Labels in Test:", set(y_test))
