from qiskit_aer import AerSimulator
from qiskit import transpile


def run_on_simulator(qc, shots=1024):

    simulator = AerSimulator()

    qc = transpile(qc, simulator)

    job = simulator.run(qc, shots=shots)
    result = job.result()

    counts = result.get_counts()

    return counts