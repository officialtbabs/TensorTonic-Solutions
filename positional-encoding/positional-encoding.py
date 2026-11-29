import numpy as np

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Returns a NumPy array of shape (seq_len, d_model).
    """
    # Write code here
    pos = np.arange(seq_len)[:, np.newaxis]
    i = np.arange(0, d_model, 2)

    frequencies = 1 / base ** (i / d_model)

    result = np.zeros((seq_len, d_model))

    result[:, 0::2] = np.sin(pos * frequencies)
    result[:, 1::2] = np.cos(pos * frequencies[:d_model // 2])
    
    return result