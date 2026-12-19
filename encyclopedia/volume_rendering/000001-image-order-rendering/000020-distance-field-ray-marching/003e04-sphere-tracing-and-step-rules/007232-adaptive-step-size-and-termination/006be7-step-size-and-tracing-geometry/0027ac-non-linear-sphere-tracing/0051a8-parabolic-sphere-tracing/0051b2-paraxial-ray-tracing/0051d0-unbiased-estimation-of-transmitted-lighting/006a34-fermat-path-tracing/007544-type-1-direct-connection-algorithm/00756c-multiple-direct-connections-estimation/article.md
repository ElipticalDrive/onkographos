# Multiple direct connections estimation


## Overview
Multiple direct connections estimation is an unbiased Monte Carlo technique for computing total throughput when multiple stationary refractive paths exist between two points in a heterogeneous medium [S1]. It extends the Type-1 Direct Connection Algorithm by estimating the inverse probability of sampling each stationary path, ensuring the sum of contributions from all possible paths is correctly accounted for [S1]. Unlike biased estimators that assume a single dominant path, this method handles path multiplicity by resampling initial velocities until a new distinct path is found or convergence fails [S1].

## How it works
**Inputs:** Start vertex $\mathbf{x}$ inside the medium, end vertex $\mathbf{y}$ on the medium boundary, refractive index $n(\mathbf{x})$ and its gradient $\nabla n(\mathbf{x})$, parameter $\kappa(\mathbf{x})$, and convergence threshold $\epsilon$ [S1].
**Outputs:** Total throughput estimate $\tau$ and the stationary path $\mathbf{p}$ [S1].
**Data Structures:** $\mathbf{v}$ (current initial velocity), $\mathbf{p}$ (current stationary path), $1/p(\mathbf{p})$ (inverse probability accumulator) [S1].
**Steps:**
1. Sample initial velocity $\mathbf{v} \sim \text{Unif(sphere)}$ [S1].
2. Solve the Boundary Value Problem (BVP) to find the stationary path $\mathbf{p}$ corresponding to $\mathbf{v}$ using gradient descent: $\mathbf{p} = \text{Gradient Descent}(\text{ray}(\mathbf{x}, \mathbf{v}), \mathbf{y}, n, \nabla n, \kappa)$ [S1]. The derivatives $\partial \mathbf{x}_{s^*} / \partial \mathbf{v}_0$ required for the gradient descent are computed via symplectic integration parallel to ray tracing [S1].
3. Initialize the inverse probability accumulator: $1/p(\mathbf{p}) = 1$ [S1].
4. Loop: Sample a new initial velocity $\mathbf{v} \sim \text{Unif(sphere)}$ [S1]. Solve the BVP to get a new path $\mathbf{p}^*$ [S1]. If $\|\mathbf{p}^* - \mathbf{p}\| < \epsilon$, break the loop [S1]. Else, increment the inverse probability: $1/p(\mathbf{p}) = 1/p(\mathbf{p}) + 1$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def multiple_direct_connections(x, y, n, grad_n, kappa, epsilon):
    # 1. Sample initial velocity
    v = sample_uniform_sphere()
    
    # 2. Solve BVP for stationary path p using gradient descent [S1]
    # Ray integration and BVP solver implementation details are not given in the sources.
    p = gradient_descent_bvp(ray(x, v), y, n, grad_n, kappa)
    
    # 3. Initialize inverse probability accumulator
    inv_prob = 1.0
    
    # 4. Loop
    while True:
        # Sample new initial velocity
        v_new = sample_uniform_sphere()
        
        # Solve BVP for new path p*
        p_star = gradient_descent_bvp(ray(x, v_new), y, n, grad_n, kappa)
        
        # Check convergence to current path
        if norm(p_star - p) < epsilon:
            break
            
        # Increment inverse probability
        inv_prob += 1.0
        
    return inv_prob, p

def sample_uniform_sphere():
    # Standard uniform sampling on the unit sphere [G]
    u1, u2 = random.random(), random.random()
    z = 2 * u1 - 1
    r = (1 - z**2)**0.5
    theta = 2 * math.pi * u2
    return (r * math.cos(theta), r * math.sin(theta), z)

def norm(v):
    # Standard Euclidean norm [G]
    return (v[0]**2 + v[1]**2 + v[2]**2)**0.5

def ray(x, v):
    # Ray integration [S1]. Implementation details are not given in the sources.
    pass

def gradient_descent_bvp(ray_traj, y, n, grad_n, kappa):
    # BVP solver using gradient descent [S1]. Implementation details are not given in the sources.
    pass
```

**Parameters:** $\epsilon$ controls the neighborhood size for identifying distinct paths [S1]. Number of samples $N > 1$ is recommended to mitigate the impact of non-converging BVP solvers [S1].
**Edge Cases and Pitfalls:** Non-convergence of the BVP solver is treated as a virtual null path $\mathbf{p}_\emptyset$ with throughput $\tau(\mathbf{p}_\emptyset) \equiv 0$, maintaining unbiasedness [S1]. If $N=1$, non-convergence results in zero contribution and wastes computation; using $N > 1$ or Russian roulette avoids this [S1]. In experiments, fewer than 1.5% of BVP initializations failed to converge [S1]. In pathological cases with infinitely many stationary paths (e.g., rotationally-symmetric refractive fields like a Maxwell lens), the inverse probability estimation introduces a small bias controlled by $\epsilon$, effectively computing the integral of $p(\mathbf{p})$ in a neighborhood around $\mathbf{p}$ rather than the exact probability [S1]. If only one stationary path exists, the loop breaks immediately after the first iteration, resulting in $p(\mathbf{p})=1$ and making the unbiased estimator equivalent to the biased estimator but twice as slow [S1].

## Operating characteristics
**Time Complexity:** The cost is dominated by the BVP solver calls [S1]. In the single-path case, the loop breaks after one iteration, making the unbiased estimator twice as slow as the biased estimator which skips the inverse probability subroutine [S1]. The exact number of BVP solves depends on the convergence threshold $\epsilon$ and the random sampling process [S1].
**Memory Complexity:** Not given in the sources.
**Strengths:** Unbiased estimation of total throughput in heterogeneous media with multiple stationary paths, and graceful handling of non-convergence [S1].
**Limitations:** Slower than biased estimators when only one path exists, performance degradation if many distinct stationary paths exist, and small bias introduced in pathological symmetric media cases [S1].
**When to use:** When unbiasedness is critical and multiple stationary paths are expected or possible [S1].
**When not to use:** When performance is paramount and single-path dominance is guaranteed, or when pathological symmetric media are present and strict unbiasedness is required [S1].

## Background
The method is presented in the context of path tracing estimators for refractive radiative transfer, specifically extending the Type-1 Direct Connection Algorithm [S1]. It addresses the difficulty of computing all stationary paths between two points in a heterogeneous medium, which is effectively impossible due to the infinite space of initial velocities [S1]. The BVP solver uses gradient descent, while the required ray derivatives are computed via symplectic integration parallel to ray tracing [S1]. It references Zeltner et al. [2020] for further details on the underlying theory [S1]. The problem of infinitely many stationary paths is noted in the context of rotationally-symmetric fields, citing examples like the Maxwell lens [S1].

## Sources
[S1] Path tracing estimators for refractive radiative transfer, https://doi.org/10.1145/3414685.3417793, fetched 2026-10-29
