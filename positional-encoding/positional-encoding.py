import numpy as np

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Returns a NumPy array of shape (seq_len, d_model).
    """
    # Write code here
    pos = np.arange(seq_len).reshape((-1, 1))

    even_frequencies = 1 / base ** (np.arange(0, d_model, 2) / d_model)
    odd_frequencies = 1 / base ** ((np.arange(1, d_model, 2) - 1) / d_model)

    result = np.zeros((seq_len, d_model))

    result[:, 0::2] = np.sin(pos * even_frequencies)
    result[:, 1::2] = np.cos(pos * odd_frequencies)
    
    return result