from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

def train_classical_models(X_train, y_train):

    svm = SVC(probability=True)
    rf = RandomForestClassifier()

    svm.fit(X_train, y_train)
    rf.fit(X_train, y_train)

    return svm, rf
