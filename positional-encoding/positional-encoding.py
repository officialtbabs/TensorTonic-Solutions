import numpy as np

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Returns a NumPy array of shape (seq_len, d_model).
    """
    # Write code here
    result = np.zeros((seq_len, d_model))

    half_d = d_model // 2
    inv_freq = np.exp(np.arange(0, half_d * 2, 2) * -(np.log(base) / d_model))

    pos = np.arange(seq_len)
    scaled_pos = np.outer(pos, inv_freq)
    
    result[:, 0:half_d*2:2] = np.sin(scaled_pos)
    result[:, 1:half_d*2:2] = np.cos(scaled_pos)
    
    if d_model % 2 == 1:
        last_freq = 1 / (base ** ((d_model - 1) / d_model))
        result[:, -1] = np.sin(pos * last_freq)
    
    return result