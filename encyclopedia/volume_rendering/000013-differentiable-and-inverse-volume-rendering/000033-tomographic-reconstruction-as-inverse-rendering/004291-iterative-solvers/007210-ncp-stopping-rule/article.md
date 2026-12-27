# NCP Stopping Rule

Also called: Normalised Cumulative Periodogram Stopping Rule

## Overview
The NCP Stopping Rule is a termination criterion for iterative tomographic reconstruction algorithms that halts the process when the reconstruction residual behaves like white noise [S1]. It distinguishes itself from fixed-iteration or simple residual-norm methods by adapting to the specific noise level in the projection data, ensuring the algorithm stops near the optimal solution without overfitting to noise [S1].

## How it works
**Inputs and Outputs**
*   **Inputs:** The current reconstruction estimate $x_k$, the projection data $b$, the system matrix $A$, and the maximum iteration count $N_{max}$ [S1].
*   **Outputs:** A boolean flag indicating termination or the iteration index $k$ where termination occurs [S1].

**Data Structures**
*   $r_k \in \mathbb{R}^n$: The residual vector at iteration $k$ [S1].
*   $\hat{r} \in \mathbb{C}^n$: The Discrete Fourier Transform (DFT) of the residual [S1].
*   $\hat{p} \in \mathbb{R}^q$: The periodogram vector, where $q = \lceil n/2 \rceil$ [S1].
*   $c \in \mathbb{R}^q$: The Normalised Cumulative Periodogram (NCP) vector [S1].
*   $c_{white} \in \mathbb{R}^q$: The reference line for white noise [S1].

**Numbered Steps**
1.  **Compute Residual:** Calculate the residual vector $r_k = b - A x_k$ [S1]. Note: In implementations using libraries like ASTRA, the residual norm may be available during the update step, but the full vector must be explicitly calculated for the NCP check [S1].
2.  **Compute DFT:** Calculate the Discrete Fourier Transform of the residual: $\hat{r} = \text{DFT}(r_k)$ [S1].
3.  **Compute Periodogram:** Calculate the periodogram $\hat{p}$ using the squared absolute values of the DFT coefficients [S1]. Only approximately half of the elements are used because the power spectrum of a real vector is symmetric around the midpoint [S1]:
    $$ \hat{p}_i = |\hat{r}_i|^2, \quad i=1, 2, \dots, q $$
    where $q = \lceil n/2 \rceil$ [S1].
4.  **Compute NCP:** Calculate the Normalised Cumulative Periodogram $c_j(r_k)$ for $j=1, \dots, q$ [S1]. The DC component (first element of $\hat{p}$) is excluded from the summation to ensure the curve starts at $(0,0)$ [S1]:
    $$ c_j(r_k) = \frac{\sum_{i=2}^{j+1} \hat{p}_i}{\sum_{i=2}^{q+1} \hat{p}_i}, \quad j=1, 2, \dots, q $$
5.  **Compute Distance to White Noise:** Calculate the $\ell_2$-norm distance $r_{NCP}$ between the computed NCP $c(r_k)$ and the expected white noise line $c_{white}$, which is a straight line ranging from $(0,0)$ to $(q,1)$ [S1]:
    $$ r_{NCP}(k) = \| c(r_k) - c_{white} \|_2 $$
6.  **Check Termination:** Terminate the reconstruction if two iterations on either side of the current $r_{NCP}(k)$ are larger than $r_{NCP}(k)$ [S1]. This requires storing the $r_{NCP}$ values for the current and previous iterations [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dft(x):
    """Standard DFT implementation for self-containment."""
    n = len(x)
    result = []
    for k in range(n):
        val = complex(0, 0)
        for m in range(n):
            angle = -2.0 * math.pi * k * m / n
            val += x[m] * complex(math.cos(angle), math.sin(angle))
        result.append(val)
    return result

def ncp_stopping_rule(residual, max_iterations):
    """
    Implements the NCP stopping rule for iterative reconstruction.
    
    Args:
        residual (list[float]): The residual r_k = b - A * x_k.
        max_iterations (int): N_max to prevent infinite loops.
        
    Returns:
        bool: True if the algorithm should terminate, False otherwise.
    """
    n = len(residual)
    q = math.ceil(n / 2)
    r_ncp_history = []
    
    for k in range(max_iterations):
        # Step 1 & 2: DFT of residual
        r_hat = dft(residual)
        
        # Step 3: Periodogram (1-based index i=1..q maps to 0-based index 0..q-1)
        p_hat = [abs(r_hat[i])**2 for i in range(q)]
        
        # Step 4: NCP
        # Denominator normalizes by total power excluding DC.
        # The source formula sums to q+1, but p is defined only up to q.
        # We sum all available periodogram values excluding the DC component (index 0).
        total_power = sum(p_hat[1:])
        
        c = []
        cumulative = 0.0
        for j in range(1, q + 1):
            # Numerator accumulates p_{j+1}, which is p_hat[j] in 0-based indexing
            if j < len(p_hat):
                cumulative += p_hat[j]
            
            # c_white at index j is j/q
            c_white_val = j / q
            c_val = cumulative / total_power if total_power != 0 else 0.0
            c.append(c_val)
        
        # Step 5: Distance to white noise
        r_ncp = math.sqrt(sum((c[j-1] - (j/q))**2 for j in range(1, q + 1)))
        
        r_ncp_history.append(r_ncp)
        
        # Step 6: Termination check
        # "Terminate when two iterations on either side of the current r_NCP(k) 
        # are larger than r_NCP(k)."
        if len(r_ncp_history) >= 5:
            current = r_ncp_history[-1]
            left1, left2 = r_ncp_history[-2], r_ncp_history[-3]
            right1, right2 = r_ncp_history[-4], r_ncp_history[-5]
            if left1 > current and left2 > current and right1 > current and right2 > current:
                return True
                
    return False
```

**Parameters**
*   $N_{max}$: Maximum number of iterations to prevent the algorithm from failing to terminate [S1].
*   $q = \lceil n/2 \rceil$: Number of periodogram elements [S1].

**Edge Cases and Pitfalls**
*   **Multiple Minima:** $r_{NCP}$ may exhibit multiple minima at low noise levels [S1]. The algorithm must iterate beyond the first detected minimum to ensure it is not stopping prematurely at a local minimum [S1].
*   **Computational Cost:** The method is computationally demanding because the residual $r_k$ and its DFT must be calculated after every iteration [S1]. Parallelization (e.g., via CUDA/CuPy) is recommended for the Fourier transform [S1].
*   **Residual Access:** If using libraries like ASTRA, the residual vector must be explicitly calculated after the SIRT update, as the library may only expose the norm [S1].

## Subtopics

### SIRT (Simultaneous Iterative Reconstruction Technique)
A common iterative solver used in conjunction with the NCP stopping rule [S1]. It updates all voxels simultaneously using all projections [S1, 3101-sirt-simultaneous-iterative-reconstruction-technique.md].

### Iterative Solvers
The parent module containing common iterative algorithms for solving tomography reconstruction problems [S1, 10781-iterative-solvers.md].

## Operating characteristics
*   **Time Complexity:** High per-iteration cost due to the explicit calculation of the residual vector and its Discrete Fourier Transform after every step [S1].
*   **Memory Complexity:** Requires storing the residual vector $r_k$ and the history of $r_{NCP}$ values for the stopping check [S1].
*   **Strengths:** Adapts to the noise level in the projection data, stopping the algorithm close to the optimal solution without requiring knowledge of the ground truth [S1].
*   **Limitations:** Computationally expensive compared to simple norm-based stopping criteria [S1].
*   **When to Use:** When the noise level in the projection data is unknown or variable, and computational resources allow for per-iteration DFT calculations [S1].

## Background
The NCP stopping rule was proposed as a method to minimize the reconstruction error without access to the ground truth, based on the assumption that the residual should resemble white noise when the reconstruction is optimal [S1]. It is particularly useful in dynamic imaging of multiphase flow, where noise levels can vary [S1]. The implementation described in the primary source utilizes the ASTRA toolbox for forward projection and CuPy for accelerated Fourier transforms [S1].

## Sources
[S1] Improved dynamic imaging of multiphase flow by constrained tomographic reconstruction., https://doi.org/10.1038/s41598-021-91776-1, fetched 2026-10-26
