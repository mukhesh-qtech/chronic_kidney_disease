import numpy as np
from preprocessing.preprocess import load_and_preprocess

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


def train_and_evaluate():

    # Load data (already PCA → 6 features)
    X_train, X_test, y_train, y_test = load_and_preprocess()

    results = {}

    # -------------------------------
    # 1. Logistic Regression
    # -------------------------------
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train, y_train)

    y_pred_lr = lr.predict(X_test)
    acc_lr = accuracy_score(y_test, y_pred_lr)

    results["Logistic Regression"] = acc_lr
    print("Logistic Regression Accuracy:", acc_lr)

    # -------------------------------
    # 2. SVM
    # -------------------------------
    svm = SVC(kernel='rbf')
    svm.fit(X_train, y_train)

    y_pred_svm = svm.predict(X_test)
    acc_svm = accuracy_score(y_test, y_pred_svm)

    results["SVM"] = acc_svm
    print("SVM Accuracy:", acc_svm)

    # -------------------------------
    # 3. Random Forest
    # -------------------------------
    rf = RandomForestClassifier(n_estimators=100)
    rf.fit(X_train, y_train)

    y_pred_rf = rf.predict(X_test)
    acc_rf = accuracy_score(y_test, y_pred_rf)

    results["Random Forest"] = acc_rf
    print("Random Forest Accuracy:", acc_rf)

    return results


if __name__ == "__main__":
    train_and_evaluate()