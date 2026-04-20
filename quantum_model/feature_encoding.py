from qiskit import QuantumCircuit

def encode_features(x):

    qc = QuantumCircuit(6)

    for i in range(6):
        qc.ry(x[i], i)

    return qc
