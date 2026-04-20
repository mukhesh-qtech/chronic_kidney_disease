from qiskit import transpile
from qiskit_ibm_runtime import Sampler
from quantum_model.ibm_service import get_ibm_service

def run_on_ibm(circuit, shots=1024):

    service = get_ibm_service()

    backend = service.least_busy(operational=True, simulator=False)

    print("Running on:", backend.name)

    transpiled = transpile(circuit, backend)

    sampler = Sampler(backend)

    job = sampler.run([transpiled], shots=shots)

    print("Job ID:", job.job_id())
    print("Waiting for result...")

    result = job.result()

    counts = result[0].data.meas.get_counts()

    return counts
