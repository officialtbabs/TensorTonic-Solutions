import numpy as np

def pad_sequences(seqs: list, pad_value: int = 0, max_len: int | None = None) -> np.ndarray:
    """
    Returns: np.ndarray of shape (N, L) where:
      N = len(seqs)
      L = max_len if provided else max(len(seq) for seq in seqs) or 0
    """
    # Your code here
    N = len(seqs)
    L = max_len if max_len else max((len(seq) for seq in seqs), default=0)

    padded_array = np.full((N, L), pad_value,  dtype=int)


    for i, seq in enumerate(seqs):
        length_to_replace = min(len(seq), L)
        
        padded_array[i, :length_to_replace] = seq[:length_to_replace]
    
        
    return padded_array