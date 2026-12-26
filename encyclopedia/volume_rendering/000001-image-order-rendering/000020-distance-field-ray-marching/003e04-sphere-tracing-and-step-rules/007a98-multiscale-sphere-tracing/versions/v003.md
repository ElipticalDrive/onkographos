# Multiscale Sphere Tracing
## Overview
Multiscale Sphere Tracing is an optimization for rendering neural Signed Distance Functions (SDFs) that minimizes iteration overhead by using coarse approximations to reach a neighborhood of the target surface, then continuing with finer SDFs [S1, unofficial]. It sets itself apart from classical sphere tracing by replacing a single SDF evaluation with a sequence of nested neural SDFs, allowing the algorithm to skip large empty spaces using low-capacity models before refining the intersection with high-capacity models [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input**: A nested sequence of $m$ neural SDFs $f_{\theta_1}, \dots, f_{\theta_m}$; a ray origin $p$; a unit direction vector $v$; a convergence threshold $\epsilon > 0$; and precomputed thresholds $\delta_1, \dots, \delta_m$ [S1, unofficial].
*   **Output**: The intersection point $p$ on the finest surface $S_m$ (the zero-level set of $f_{\theta_m}$) [S1, unofficial].

**Data Structures**
*   **Neural SDFs**: A sequence of Multi-Layer Perceptrons (MLPs) $f_{\theta_j}: \mathbb{R}^3 \rightarrow \mathbb{R}$, sorted by capacity such that $f_{\theta_1}$ is the coarsest and $f_{\theta_m}$ is the finest [S1, unofficial].
*   **Thresholds**: A sequence of positive values $\delta_j$ defining the neighborhood boundaries. These are derived from the approximation error bounds $\varepsilon_j$ of each MLP relative to the ground truth SDF $f$ [S1, unofficial].

**Formulas and Definitions**
1.  **Nesting Condition**: A sequence is nested if $f_{\theta_j} \triangleright f_{\theta_{j+1}}$ for all $j=1, \dots, m-1$ [S1, unofficial]. This requires that the $\delta_{j+1}$-neighborhood of the zero-level set of $f_{\theta_{j+1}}$ is contained within the $\delta_j$-neighborhood of $f_{\theta_j}$ [S1, unofficial]:
    $$ [|f_{\theta_{j+1}}| \leq \delta_{j+1}] \subset [|f_{\theta_j}| \leq \delta_j] $$
2.  **Threshold Calculation**: Given error bounds $\varepsilon_j$ such that $|f - f_{\theta_j}|_\infty < \varepsilon_j$, the thresholds are calculated as [S1, unofficial]:
    *   For the finest layer ($j=m$): $\delta_m = \varepsilon_m + \varepsilon_{m-1}$ (for a single surface) or $\delta_m = \epsilon$ (for multiple surfaces) [S1, unofficial].
    *   For intermediate layers ($i < m$): $\delta_{i-1} := \delta_i + \varepsilon_i + \varepsilon_{i-1}$ [S1, unofficial].
    *   Note: $\varepsilon_j$ is typically approximated by $\max \{|f_{\theta_j}(p_i)|\}$ over sampled points $p_i$ in the training domain [S1, unofficial].

**Algorithm Steps**
The algorithm iterates through the sequence of SDFs [S1, unofficial]. For each level $j$, it traces the boundary of the current neighborhood (defined by $\delta_j$) using the current SDF $f_{\theta_j}$, then passes the resulting point to the next finer level [S1, unofficial].
1.  Initialize the current position $p$ to the ray origin [S1, unofficial].
2.  Loop $j$ from $1$ to $m$:
    a.  Initialize step size $t = +\infty$ [S1, unofficial].
    b.  While $t > \epsilon$:
        i.  Compute the step size $t$. If $j=m$ (the final surface), $t = f_{\theta_j}(p)$ [S1, unofficial]. Otherwise, $t = f_{\theta_j}(p) - \delta_j$ [S1, unofficial].
        ii. Update position: $p \leftarrow p + t v$ [S1, unofficial].
    c.  The loop terminates when the ray enters the $\delta_j$-neighborhood of $S_j$ (or hits $S_m$ if $j=m$) [S1, unofficial].
3.  Return $p$ [S1, unofficial].

**Pseudocode**
```python
def multiscale_sphere_tracing(ray_origin, ray_direction, sdfs, deltas, epsilon):
    """
    Multiscale Sphere Tracing for nested neural SDFs.
    
    Args:
        ray_origin: Initial position p (vec3)
        ray_direction: Unit direction vector v (vec3)
        sdfs: List of neural SDF functions [f_theta_1, ..., f_theta_m]
        deltas: List of thresholds [delta_1, ..., delta_m]
        epsilon: Convergence threshold
        
    Returns:
        hit_point: Intersection point on the finest surface S_m (vec3)
    """
    p = ray_origin
    m = len(sdfs)
    
    for j in range(m):
        t = float('inf')
        
        while t > epsilon:
            dist = sdfs[j](p)
            
            # If j == m-1 (last layer), trace the surface directly
            # Otherwise, trace the delta_j-level set (boundary of neighborhood)
            if j == m - 1:
                t = dist
            else:
                t = dist - deltas[j]
            
            # Advance ray
            p = p + t * ray_direction
            
    return p
```

**Edge Cases and Pitfalls**
*   **Precision / Negative Steps**: The step size calculation $t = f_{\theta_j}(p) - \delta_j$ can result in negative values if the ray is already inside the neighborhood boundary [S1, unofficial]. The condition $t > \epsilon$ handles convergence, but if $t \le 0$, the ray has overshot or started inside the target region [G]. A guard should ensure $t$ is positive or handle negative steps by clamping or breaking [G].
*   **Nesting Violation**: If the nesting condition $[|f_{\theta_{j+1}}| \leq \delta_{j+1}] \subset [|f_{\theta_j}| \leq \delta_j]$ is not strictly satisfied, the algorithm may fail to find the intersection or return an incorrect point [S1, unofficial].
*   **Error Bounds**: The thresholds $\delta_j$ depend on accurate estimation of $\varepsilon_j$ [S1, unofficial]. Underestimating $\varepsilon_j$ leads to insufficient neighborhood sizes, breaking the nesting guarantee [S1, unofficial].

## Operating characteristics
*   **Time Complexity**: Reduces the number of expensive evaluations of the finest (largest) MLP [S1, unofficial]. The coarse MLPs are evaluated first to quickly traverse empty space [S1, unofficial]. The total number of iterations is bounded by the sum of iterations required for each level, but the coarse levels converge much faster due to larger step sizes [S1, unofficial].
*   **Memory Complexity**: Requires storing $m$ neural networks [S1, unofficial]. The memory footprint is the sum of the parameters of all MLPs in the sequence [S1, unofficial].
*   **Strengths**: Enables real-time rendering of high-resolution neural SDFs by avoiding the overhead of iterating with the finest network from the camera origin [S1, unofficial]. No spatial data structures are required [S1, unofficial].
*   **Limitations**: Requires training a sequence of nested SDFs with known error bounds [S1, unofficial]. The method is specific to neural SDFs [S1, unofficial].

## Background
Multiscale Sphere Tracing was proposed in the paper "Neural Implicit Mapping via Nested Neighborhoods" [S1, unofficial]. It addresses the computational bottleneck of rendering high-fidelity neural implicit surfaces, where the fine-grained SDF requires many iterations to converge from a distant ray origin [S1, unofficial]. By leveraging the hierarchical nature of neural network capacities, the method accelerates convergence [S1, unofficial]. The approach is distinct from traditional level-of-detail techniques that switch between different geometric representations, as it operates entirely within the implicit neural domain [S1, unofficial].

## Sources
[S1] Neural Implicit Mapping via Nested Neighborhoods, https://arxiv.org/abs/2201.09147v2, fetched 2026-10-26 (unofficial)
