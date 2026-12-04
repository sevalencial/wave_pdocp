import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm

Array = NDArray[np.float64]

def compute_gramian(
    A: Array, B: Array, A_adj: Array, B_adj: Array, final_time: float,
    *, method: str = "van_loan", Q: Array | None = None,
    R: Array | None = None, n_subintervals: int = 320,
    sinc_n: int = 32, strip_half_width: float = np.pi / 2,
    exponential_action: str = "expm",
) -> Array:
    """Backward-compatible matrix API; Van Loan remains the default."""
    if method == "sinc":
        from .gramian_sinc import compute_gramian_sinc

        if Q is None or R is None:
            raise ValueError("Sinc requiere los productos internos Q y R")
        return compute_gramian_sinc(
            A, B, Q, R, final_time, sinc_n, strip_half_width,
            exponential_action=exponential_action,
        )
    if method == "simpson":
        from .gramian_simpson import compute_gramian_simpson

        if Q is None or R is None:
            raise ValueError("Simpson requiere los productos internos Q y R")
        return compute_gramian_simpson(A, B, Q, R, final_time, n_subintervals)
    if method != "van_loan":
        raise ValueError(f"Método de Gramiano desconocido: {method}")
    return compute_gramian_van_loan(A, B, A_adj, B_adj, final_time)


def compute_gramian_van_loan(
    A: Array, B: Array, A_adj: Array, B_adj: Array, final_time: float
) -> Array:
    n_state = A.shape[0]
    
    G = B @ B_adj
    zero = np.zeros_like(A)
    
    block_matrix = np.block([
        [A, G],
        [zero, -A_adj]
    ])
    
    E = expm(final_time * block_matrix)
    
    upper_right = E[:n_state, n_state:]
    exp_adj = expm(final_time * A_adj)
    
    W = upper_right @ exp_adj
    
    return W
