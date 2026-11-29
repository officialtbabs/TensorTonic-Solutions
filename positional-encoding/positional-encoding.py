import numpy as np

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Returns a NumPy array of shape (seq_len, d_model).
    """
    # Write code here
    half_d = d_model // 2
    
    freq_indices = np.arange(half_d) * (2.0 / d_model)
    inv_freq = 1.0 / (base ** freq_indices)
    
    pos = np.arange(seq_len)[:, np.newaxis]
    angles = pos * inv_freq
    
    result = np.zeros((seq_len, d_model))
    
    view = result[:, :half_d * 2].reshape(seq_len, half_d, 2)
    view[:, :, 0] = np.sin(angles)
    view[:, :, 1] = np.cos(angles)
 
    if d_model % 2 == 1:
        result[:, -1] = np.sin(pos.ravel() / (base ** ((d_model - 1) / d_model)))
        
    return result