import os
from dotenv import load_dotenv
from qiskit_ibm_runtime import QiskitRuntimeService

load_dotenv()

def get_ibm_service():

    api_key = os.getenv("IBM_API_KEY")
    instance = os.getenv("IBM_INSTANCE_CRN")

    service = QiskitRuntimeService(
        channel="ibm_cloud",
        token=api_key,
        instance=instance
    )

    return service
