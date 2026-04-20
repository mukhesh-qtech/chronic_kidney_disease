from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector

def create_vqc():

    num_qubits = 6

    theta = ParameterVector('θ', length=12)

    qc = QuantumCircuit(num_qubits)

    # ----- Layer 1 -----
    for i in range(num_qubits):
        qc.ry(theta[i], i)

    # Entanglement
    for i in range(num_qubits - 1):
        qc.cx(i, i+1)

    # ----- Layer 2 -----
    for i in range(num_qubits):
        qc.rz(theta[i+6], i)

    # Reverse entanglement
    for i in reversed(range(num_qubits - 1)):
        qc.cx(i+1, i)

    qc.measure_all()

    return qc, theta
