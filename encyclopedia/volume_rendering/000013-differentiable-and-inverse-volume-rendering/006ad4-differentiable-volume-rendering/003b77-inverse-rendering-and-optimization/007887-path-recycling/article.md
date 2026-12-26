# Path Recycling
## Overview
Path Recycling is a Monte Carlo inverse rendering technique that stores light paths sampled in previous optimization iterations and reuses them in subsequent iterations to reduce runtime and eliminate the randomness of path size [S1, unofficial]. It differs from standard Monte Carlo inverse rendering by avoiding the resampling of light paths at every gradient step, instead correcting for the change in scene parameters using a probability density function (PDF) ratio [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs:** Ground-truth measurements $I^{\text{gl}}$ (size $N_d$), step size $\alpha$, initial scene parameters $\mathcal{M}^0$, total iterations $\mathcal{T}$, resampling interval $N_r$, number of paths $N$, number of measurements $N_d$, and number of unknown parameters $N_u$ [S1, unofficial].
*   **Outputs:** Estimated scene parameters $\hat{\mathcal{M}}$ [S1, unofficial].

**Data Structures**
*   **Light Paths:** A set of $N$ light paths $\{\bar{x}^i\}_{i=1}^N$ [S1, unofficial]. Each path $\bar{x}^i$ is a sequence of vertices in the scene [S1, unofficial]. The paths are sorted by size (number of vertices) to enable parallel processing on GPU architectures [S1, unofficial].
*   **Scene Parameters:** $\mathcal{M}^t$ representing the current estimate of the scene properties at iteration $t$ [S1, unofficial].
*   **Reference Parameters:** $\mathcal{M}_{\text{ref}}$, storing the parameters used to sample the current set of recycled paths [S1, unofficial].

**Numbered Steps**
1.  Initialize scene parameters $\mathcal{M}^0$ [S1, unofficial].
2.  For each iteration $t = 1, 2, \dots, \mathcal{T}$:
    a.  If $(t \bmod N_r == 0)$: sample $N$ new light paths $\{\bar{x}^i\}_{i=1}^N \sim \mu_d(\bar{x}|\mathcal{M}^t)$ for each measurement $d$, sort the paths by size, and set $\mathcal{M}_{\text{ref}} \leftarrow \mathcal{M}^t$ [S1, unofficial].
    b.  Compute the forward simulation estimate $I^{(t)} \leftarrow \hat{\mathcal{F}}(\mathcal{M}^t|\mathcal{M}_{\text{ref}})$ using the recycled paths [S1, unofficial].
    c.  For each unknown parameter $v = 1, 2, \dots, N_u$: compute the gradient estimate $\mathcal{G} \leftarrow \frac{\partial \hat{\mathcal{F}}(\mathcal{M}^t|\mathcal{M}_{\text{ref}})}{\partial m_v}$ and update $m_v^{(t+1)} \leftarrow m_v^{(t)} - \alpha \cdot \sum_{d=1}^{N_d} (I_d - I_d^{\text{gl}}) \mathcal{G}_d$ [S1, unofficial].

**Formulas**
The forward model estimator using recycled paths is defined as [S1, unofficial]:
$$
\hat{\mathcal{F}}_d(\mathcal{M}^t|\mathcal{M}_{\text{ref}}) \triangleq \frac{1}{N} \sum_{i=1}^N \frac{f_d(\bar{x}^i|\mathcal{M}^t)}{\mu_d(\bar{x}^i|\mathcal{M}^t)} r_d(\bar{x}^i, \mathcal{M}^t|\mathcal{M}_{\text{ref}})
$$
where $f_d(\bar{x}^i|\mathcal{M}^t)$ is the path contribution (radiance) of path $\bar{x}^i$ under current parameters $\mathcal{M}^t$ [S1, unofficial], and $\mu_d(\bar{x}^i|\mathcal{M}^t)$ is the probability density function of sampling path $\bar{x}^i$ under current parameters $\mathcal{M}^t$ [S1, unofficial].

The path recycling correction factor is defined as [S1, unofficial]:
$$
r_d(\bar{x}, \mathcal{M}^t|\mathcal{M}_{\text{ref}}) \triangleq \frac{\mu_d(\bar{x}|\mathcal{M}^t)}{\mu_d(\bar{x}|\mathcal{M}_{\text{ref}})}
$$
This ratio corrects for the discrepancy between the distribution used to sample the paths ($\mathcal{M}_{\text{ref}}$) and the current distribution ($\mathcal{M}^t$) [S1, unofficial].

The gradient estimator for parameter $m_v$ is defined as [S1, unofficial]:
$$
\frac{\partial \hat{\mathcal{F}}_d(\mathcal{M}^t|\mathcal{M}_{\text{ref}})}{\partial m_v} \triangleq \frac{1}{N} \sum_{i=1}^N \frac{f_d(\bar{x}^i|\mathcal{M}^t) S_{v,d}(\bar{x}^i|\mathcal{M}^t)}{\mu_d(\bar{x}^i|\mathcal{M}^t)} r_d(\bar{x}^i, \mathcal{M}^t|\mathcal{M}_{\text{ref}})
$$
where $S_{v,d}(\bar{x}^i|\mathcal{M}^t)$ represents the derivative of the path contribution with respect to parameter $m_v$ [S1, unofficial].

**Parameters**
*   $N_r$: Number of iterations between resampling new light paths [S1, unofficial]. Typical values are not given in the sources.

**Edge Cases and Pitfalls**
*   **Estimation Error:** The estimation error of the recycled path estimators increases with the discrepancy between the current parameters $\mathcal{M}^t$ and the reference parameters $\mathcal{M}_{\text{ref}}$ [S1, unofficial].
*   **Small Steps Assumption:** The method relies on the property that gradient-based optimization changes unknowns only slightly in each iteration, maintaining the usefulness of paths from previous iterations [S1, unofficial].
*   **Noise Variance:** Path recycling increases noise variance per light path compared to traditional methods [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def path_recycling_inverse_rendering(I_gl, alpha, M_0, T, N_r, N, N_d, N_u):
    """
    Perform inverse rendering using path recycling.
    
    Args:
        I_gl: Ground-truth measurements (array of size N_d)
        alpha: Step size for gradient descent
        M_0: Initial scene parameters (array of size N_u)
        T: Total number of iterations
        N_r: Resampling interval
        N: Number of light paths to sample
        N_d: Number of measurements
        N_u: Number of unknown parameters
        
    Returns:
        M_hat: Estimated scene parameters
    """
    M = M_0.copy()
    M_ref = None
    paths = None
    
    for t in range(1, T + 1):
        # Resample paths if needed
        if t % N_r == 0:
            paths = sample_light_paths(N, M, N_d)
            paths = sort_paths_by_size(paths)
            M_ref = M.copy()
        
        # Compute forward simulation estimate using recycled paths
        I_t = [0.0] * N_d
        for d in range(N_d):
            sum_val = 0.0
            for i in range(N):
                x = paths[i][d]
                f_d = compute_contribution(x, M, d)
                mu_d = compute_pdf(x, M, d)
                r_d = mu_d / compute_pdf(x, M_ref, d)
                sum_val += (f_d / mu_d) * r_d
            I_t[d] = sum_val / N
        
        # Compute gradients and update parameters
        for v in range(N_u):
            G = [0.0] * N_d
            for d in range(N_d):
                sum_grad = 0.0
                for i in range(N):
                    x = paths[i][d]
                    f_d = compute_contribution(x, M, d)
                    mu_d = compute_pdf(x, M, d)
                    S_v_d = compute_derivative(x, M, v, d)
                    r_d = mu_d / compute_pdf(x, M_ref, d)
                    sum_grad += (f_d * S_v_d / mu_d) * r_d
                G[d] = sum_grad / N
            
            error_sum = 0.0
            for d in range(N_d):
                error_sum += (I_t[d] - I_gl[d]) * G[d]
            M[v] = M[v] - alpha * error_sum
                
    return M

def sample_light_paths(N, M, N_d):
    # Implementation of path sampling is not detailed in the source [S1, unofficial].
    pass

def sort_paths_by_size(paths):
    # Sorts paths by the number of vertices to enable parallel GPU processing
    return sorted(paths, key=lambda p: len(p))

def compute_contribution(path, M, d):
    # Computes f_d(path|M) for measurement d
    pass

def compute_pdf(path, M, d):
    # Computes mu_d(path|M) for measurement d
    pass

def compute_derivative(path, M, v, d):
    # Computes S_{v,d}(path|M) for parameter v and measurement d
    pass
```

## Operating characteristics
*   **Time Complexity:** Reduces runtime for inverse problems by avoiding path resampling at every iteration [S1, unofficial].
*   **Memory Complexity:** Requires storing the light paths from the last resampling step [S1, unofficial].
*   **Measured Performance:** Demonstrated efficiency for volumetric scattering tomography and reflectometry [S1, unofficial].
*   **Strengths:** Eliminates randomness of path size, speeds up gradient optimization for inverse problems [S1, unofficial].
*   **Limitations:** Increases noise variance per light path compared to traditional methods [S1, unofficial]. Estimation error increases with parameter discrepancy [S1, unofficial].
*   **When to Use:** Inverse rendering problems where gradient-based optimization is used and scene parameters change slowly between iterations [S1, unofficial].
*   **When Not to Use:** Forward rendering where per-path noise efficiency is critical, as recycling increases noise variance per path compared to traditional sampling [S1, unofficial].

## Background
Path Recycling was introduced in the paper "Accelerating Inverse Rendering By Using a GPU and Reuse of Light Paths" [S1, unofficial]. The method is part of a broader effort to accelerate inverse rendering algorithms on GPU architectures by interleaving path sorting and path recycling steps [S1, unofficial]. It builds on the principles of differentiable volume rendering [43-differentiable-volume-rendering.md] [G].

## Sources
[S1] Accelerating Inverse Rendering By Using a GPU and Reuse of Light Paths, https://doi.org/10.48550/arxiv.2110.00085, fetched 2026-10-26 (unofficial)
