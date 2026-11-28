import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    # Write code here
    elements = np.array(A)
    rows, cols = elements.shape
    
    transpose = np.full((cols, rows), 0)

    for i, element in enumerate(elements):
        for j, input in enumerate(element):
            transpose[j][i] = elements[i][j]

    return transpose