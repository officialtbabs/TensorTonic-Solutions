import numpy as np

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Returns a NumPy array of shape (seq_len, d_model).
    """
    # Write code here
    return np.fromfunction(lambda i, j: np.where(j % 2 == 0, np.sin(i / (base ** (j / d_model))), np.cos(i / (base ** ((j - 1) / d_model)))), (seq_len, d_model))