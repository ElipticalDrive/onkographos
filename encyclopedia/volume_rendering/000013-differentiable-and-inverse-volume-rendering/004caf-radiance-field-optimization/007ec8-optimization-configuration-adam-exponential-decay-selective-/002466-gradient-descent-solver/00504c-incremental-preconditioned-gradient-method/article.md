# Incremental Preconditioned Gradient Method

Also called: Incremental ART, Incremental Preconditioned Gradient Method for Reflective Tomography, Online Learning for Reflective Tomography

## Overview
The Incremental Preconditioned Gradient Method is an online learning algorithm for reflective tomography that incrementally updates a voxel model $\phi \in \mathbb{R}^N$ to minimize modeling error against a sequence of observed frames [S1]. It solves the global least-squares optimization problem by applying preconditioned gradient descent steps to individual data frames one at a time [S1]. It distinguishes itself from batch solvers by processing data sequentially (frame-driven) and using a specific preconditioner derived from the projection matrix structure to prioritize high-frequency spatial information (surfaces) [S1].

## How it works
**Inputs:**
- Training dataset: A set of $S$ camera configurations $\{C_s\}_{s=1}^S$ and corresponding observed images $\{g_s\}_{s=1}^S$, where $g_s \in \mathbb{R}^{M_s}$ and $M_s$ is the number of pixels in frame $s$ [S1].
- Voxel grid: Defined by a bounding box with corners $a, b \in \mathbb{R}^3$ and voxel side length $h$ [S1].
- Parameters: Learning rate $\omega$, regularization $\sigma$, inner solver tolerance, stopping criteria [S1].

**Outputs:**
- Updated voxel model $\phi \in \mathbb{R}^N$, where $N$ is the number of voxels [S1].

**Data Structures:**
- $\phi$: Vector of size $N$, storing voxel values. Initialized to zero [S1].
- $g_s$: Vector of size $M_s$, storing pixel intensities for frame $s$ [S1].
- $X_C$: Linear projection operator mapping $\phi$ to image space [S1]. Implementation uses ray-tracing accumulation over the voxel grid [G].

**Formulas:**
The cost function $J$ for a single occurrence $(C, g)$ is defined as [S1]:
$$ J(\phi, C, g) = \frac{1}{2} (X_C X_C^* + \sigma I)^{-\frac{1}{2}} (X_C \phi - g) $$
where $\sigma > 0$ is a regularization parameter [S1].

The gradient of $J$ with respect to $\phi$ is [S1]:
$$ \frac{\partial J}{\partial \phi}(\phi, C, g) = X_C^* (X_C X_C^* + \sigma I)^{-1} (X_C \phi - g) $$

The model update for iteration $k$, using frame $s_k$, is [S1]:
$$ \phi^{(k+1)} = \phi^{(k)} - \omega \frac{\partial J}{\partial \phi}(\phi^{(k)}, C_{s_k}, g_{s_k}) $$
where $\omega > 0$ is the learning rate [S1].

The global problem solved incrementally is [S1]:
$$ \inf_{\phi \in \mathbb{R}^N} \sum_{s=1}^S J(\phi, C_s, g_s) $$

**Parameters:**
- $\omega$: Relaxation parameter. Suggested value $\omega = 0.5$ for reflective tomography to prioritize high-frequency spatial information (surfaces) [S1]. Standard ART uses smaller values like $0.05$ [S1].
- $\sigma$: Regularization parameter. Chosen on the order of $Lh$, where $L$ is the characteristic length of the box (e.g., diagonal $L = \|b-a\|$) and $h$ is the voxel side length [S1].
- Inner solver tolerance: For the conjugate gradient solver used to approximate the inverse terms, a relative residual tolerance of $1\%$ and a maximum bound of $10$ iterations are used [S1].
- Stopping criterion: Either a fixed number of cycles $\kappa$ (e.g., $\kappa=2$) or a decay rate threshold $\tau$ (e.g., $\tau=5\%$) on the RMSE between successive cycles, with a safety bound $\kappa_{max}$ (e.g., $\kappa_{max}=8$) [S1].
- Ray ordering: To simulate random ordering, use a step $p$ relatively prime to $S$: $s_{k+1} - 1 = (s_k + p - 1) \pmod S$, starting with $s_0 = 1$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def incremental_preconditioned_gradient_method(S, cameras, images, box_corners, voxel_size, 
                                               omega, sigma, kappa_max, tau_threshold):
    # 1. Initialize voxel model
    N = calculate_voxel_count(box_corners, voxel_size)
    phi = [0.0] * N
    
    # 2. Determine ray ordering step p (relatively prime to S)
    p = find_relatively_prime_step(S)
    
    # 3. Initialize frame index (0-based, corresponds to s_0 = 1)
    idx = 0
    prev_rmse = float('inf')
    cycle_count = 0
    
    while cycle_count < kappa_max:
        # 4. Iterate through all S frames (one cycle)
        for _ in range(S):
            C = cameras[idx]
            g = images[idx]
            
            # 5. Compute residual v = X_C phi - g
            v = forward_projection(phi, C)
            for i in range(len(g)):
                v[i] -= g[i]
            
            # 6. Solve (X_C X_C^* + sigma I) y = v using Conjugate Gradient
            # Inner solver: 1% relative residual tolerance, max 10 iterations [S1]
            y = conjugate_gradient_solve(phi, C, sigma, v, rel_tol=0.01, max_iter=10)
            
            # 7. Compute gradient = X_C^* y
            gradient = backprojection(y, C)
            
            # 8. Update model: phi = phi - omega * gradient
            for i in range(N):
                phi[i] -= omega * gradient[i]
            
            # 9. Select next frame: s_{k+1} - 1 = (s_k + p - 1) mod S
            # In 0-based indexing: idx_{k+1} = (idx_k + p) mod S
            idx = (idx + p) % S
            
        # End of one cycle
        cycle_count += 1
        
        # 10. Check stopping criterion: decay rate of RMSE between successive cycles [S1]
        current_rmse = compute_rmse(phi, cameras, images)
        
        if cycle_count > 1:
            decay_rate = (prev_rmse - current_rmse) / prev_rmse
            if decay_rate <= tau_threshold:
                break
        
        prev_rmse = current_rmse

    return phi

def calculate_voxel_count(box_corners, voxel_size):
    a, b = box_corners
    n1 = math.ceil((b[0] - a[0]) / voxel_size)
    n2 = math.ceil((b[1] - a[1]) / voxel_size)
    n3 = math.ceil((b[2] - a[2]) / voxel_size)
    return n1 * n2 * n3

def find_relatively_prime_step(S):
    if S <= 1:
        return 1
    for p in range(2, S):
        if math.gcd(p, S) == 1:
            return p
    return 1

def forward_projection(phi, C):
    # Computes X_C phi via ray-tracing accumulation over the voxel grid [G]
    # Returns vector of size M_s
    M_s = len(C.rays)
    out = [0.0] * M_s
    for i, ray in enumerate(C.rays):
        acc = 0.0
        for t in ray.sample_points:
            acc += phi[ray.voxel_index(t)]
        out[i] = acc
    return out

def backprojection(v, C):
    # Computes X_C^* v via ray-tracing accumulation over the voxel grid [G]
    # Returns vector of size N
    N = len(v) # Assumed equal to voxel count for simplicity in this linear operator
    out = [0.0] * N
    for i, ray in enumerate(C.rays):
        for t in ray.sample_points:
            out[ray.voxel_index(t)] += v[i]
    return out

def conjugate_gradient_solve(phi, C, sigma, b, rel_tol=0.01, max_iter=10):
    # Inner solver for the preconditioned term (X_C X_C^* + sigma I) y = b [G]
    N = len(b)
    x = [0.0] * N
    r = list(b)
    p = list(r)
    rs_old = sum(r[i]*r[i] for i in range(N))
    
    for i in range(max_iter):
        Ap = matvec_A(phi, C, sigma, p)
        pAp = sum(p[i]*Ap[i] for i in range(N))
        if pAp == 0:
            break
        alpha = rs_old / pAp
        for j in range(N):
            x[j] += alpha * p[j]
            r[j] -= alpha * Ap[j]
        rs_new = sum(r[j]*r[j] for j in range(N))
        if math.sqrt(rs_new) / math.sqrt(sum(b[j]*b[j] for j in range(N))) < rel_tol:
            break
        beta = rs_new / rs_old
        for j in range(N):
            p[j] = r[j] + beta * p[j]
        rs_old = rs_new
    return x

def matvec_A(phi, C, sigma, x):
    # Computes (X_C X_C^* + sigma I) x
    # First compute X_C^* x via backprojection
    Xt_x = backprojection(x, C)
    # Then compute X_C (X_C^* x) via forward projection
    XtX_x = forward_projection(Xt_x, C)
    # Add regularization term sigma * x
    for i in range(len(x)):
        XtX_x[i] += sigma * x[i]
    return XtX_x

def compute_rmse(phi, cameras, images):
    # Computes RMSE over all training frames [S1]
    total_sq_error = 0.0
    total_pixels = 0
    for C, g in zip(cameras, images):
        pred = forward_projection(phi, C)
        for i in range(len(g)):
            diff = pred[i] - g[i]
            total_sq_error += diff * diff
        total_pixels += len(g)
    return math.sqrt(total_sq_error / total_pixels)
```

**Edge Cases and Pitfalls:**
- Precision: The method relies on double precision for $\phi$ to maintain accuracy, consuming $8N$ bytes [S1].
- Boundary Conditions: The bounding box must contain the scene; voxel size $h$ should satisfy $h \ge r$ (object space resolution) to ensure well-resolved MIP images [S1].
- Degenerate Input: If $S=1$, the ordering step $p$ is trivial. The regularization $\sigma$ is chosen on the order of $Lh$ to balance the magnitude of the projection matrix entries [S1].

## Operating characteristics
- **Time Complexity:** One cycle of $S$ iterations costs $O(M n)$ operations, where $M = S m^2$ is the total number of pixels and $n$ estimates the number of diagonal voxels (or contributing voxels per ray) [S1]. One iteration costs $O(22 m^2 n)$ [S1].
- **Memory Complexity:** Dominated by the unknown $\phi \in \mathbb{R}^N$, requiring $8N$ bytes for double precision [S1]. Total RAM usage is approximately $16N$ bytes including intermediate steps [S1].
- **Performance:** The method is efficient for large-scale tomography due to its frame-driven approach, loading only one image at a time [S1].
- **Strengths:** Handles large datasets incrementally; preconditioning improves convergence for reflective tomography by emphasizing surfaces [S1].
- **Limitations:** Requires careful tuning of $\omega$ and $\sigma$ [S1].
- **When to use:** Reflective tomography reconstruction where data arrives sequentially or memory is limited [S1].

## Background
The Incremental Preconditioned Gradient Method was introduced as an online learning approach for reflective tomography [S1]. It adapts the Algebraic Reconstruction Technique (ART) by incorporating a preconditioner derived from the projection matrix structure to solve a least-squares cost function incrementally [S1]. The method was proposed to address multiview reconstruction problems where high-frequency spatial information (surfaces) must be prioritized [S1].

## Sources
[S1] Flexible algebraic technique for multiview reconstruction: incremental learning in reflective tomography, https://doi.org/10.1117/1.OE.58.10.103102, fetched 2026-10-26
