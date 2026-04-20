from quantum_model.feature_encoding import encode_features
from quantum_model.vqc_model import create_vqc

def build_full_circuit(x, theta_values):

    encoding = encode_features(x)
    vqc, theta = create_vqc()

    full_qc = encoding.compose(vqc)

    full_qc = full_qc.assign_parameters(
        {theta[i]: theta_values[i] for i in range(len(theta))}
    )

    return full_qc
