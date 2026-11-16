import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """
    # Write code here
    number_of_samples = X.shape[0]
    number_of_features = X.shape[1]
    w = np.zeros(number_of_features)
    b = 0
    count = 0

    while(count < steps):
        z = (X @ w) + b
        p = _sigmoid(z)
        error_vector = p - y

        loss = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    
        gradient_w =  (1/number_of_samples) * (X.T @ error_vector)
        gradient_b = np.mean(error_vector)
    
        w = w - (lr * gradient_w)
        b = b - (lr * gradient_b)

        count += 1

    return (w, b)
