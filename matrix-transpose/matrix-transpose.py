import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    # Write code here
    elements = np.asarray(A)
    rows, cols = elements.shape
    
    i, j = np.indices((cols, rows))

    return elements[j, i]