# Primary Edge Sampling

Also called: Primary Boundary Integral Estimation

## Overview
Primary Edge Sampling generates sample points on the primary boundary curve $S$ of an implicit surface, which is defined as the intersection of the surface function $\phi$ and the orientation function $\psi$ [S1][S2, unofficial]. It solves the problem of sampling visibility discontinuities (silhouettes) for implicit surfaces, which lack a finite set of edges like polygonal meshes [S2, unofficial]. The method samples points from $S$ by marching rays over a proxy surface, specifically a face of the implicit surface's bounding box [S1].

## How it works
**Inputs:**
*   Implicit surface function $\phi(\mathbf{p})$, where $\phi(\mathbf{p}) = 0$ defines the surface [S1][S2, unofficial].
*   Camera position $\mathbf{c}$ [S1].
*   Axis-Aligned Bounding Box (AABB) of the implicit surface [S1][S2, unofficial].
*   A face $F$ of the bounding box and an edge $E$ of that face [S1].
*   Maximum number of marching steps $i_{max}$ [S1].
*   Step size $\epsilon$ for marching along the edge [S1].

**Outputs:**
*   A point $\mathbf{p} \in S$ on the primary boundary curve [S1].

**Data Structures:**
*   **AABB:** Defined by minimum and maximum coordinates, used for range analysis to bound the search space [S1].
*   **Orientation Function $\psi$:** Defined as $\psi_{\phi, \mathbf{c}}(\mathbf{p}) := \langle \nabla \phi(\mathbf{p}), \mathbf{v}_{\mathbf{c}}(\mathbf{p}) \rangle$, where $\mathbf{v}_{\mathbf{c}}(\mathbf{p}) = \mathbf{c} - \mathbf{p}$ is the view vector [S1]. The primary boundary $S$ is the set $\{ \mathbf{p} \mid \phi(\mathbf{p}) = 0, \psi_{\phi, \mathbf{c}}(\mathbf{p}) = 0 \}$ [S1].

**Parameters:**
*   **AABB Size:** In the source experiments, the AABB size is $6.1 \times 10^{-5}$, which corresponds to cutting a unit cube 42 times in half [S1]. This size is used in range analysis (affine arithmetic) to bound $S$ tighter [S1].
*   **Step Size $\epsilon$:** Not given in the sources.

**Algorithm Steps:**
1.  **Range Analysis (Preprocessing):** Cut the local space of the implicit surface into AABBs of size $6.1 \times 10^{-5}$ [S1]. Apply affine arithmetic to each AABB against $\phi$ and $\psi$ [S1]. Discard AABBs guaranteed not to intersect both surfaces; keep those that possibly intersect both [S1]. This bounds $S$ tighter and assumes only one intersection within the tighter bound [S1].
2.  **Proxy Selection:** Select a face $F$ of the bounding box and an edge $E$ of $F$ as a proxy surface [S1].
3.  **Initial Sample:** Sample a point $\mathbf{q}$ on edge $E$ [S1].
4.  **Initialize State:** Set $\psi_{prev} = 0$ [S1].
5.  **Marching Loop:** For $i$ from 1 to $i_{max}$:
    a. Intersect a ray starting from $\mathbf{q}$ along the face normal $\mathbf{n}_F$ with the implicit surface $\phi$ to get point $\mathbf{p}$ [S1].
    b. If no hit is found, reset $\psi_{prev} = 0$ [S1].
    c. Evaluate $\psi_i = \psi(\mathbf{p})$ [S1].
    d. If $\psi_{prev} \cdot \psi_i < 0$, return $\mathbf{p}$ as the sample point on $S$ [S1].
    e. Set $\psi_{prev} = \psi_i$ [S1].
    f. Advance $\mathbf{q}$ along the edge normal $\mathbf{n}_E$ by step size $\epsilon$ [S1].
6.  **Return:** If the loop completes without finding a sign change, return NULL [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sample_primary_edge(face_normal, edge_normal, max_steps, step_size,
                        implicit_surface_phi, orientation_function_psi,
                        edge_start, edge_end):
    """
    Samples a point on the primary edge S.
    
    Args:
        face_normal: Normal vector of the proxy face F.
        edge_normal: Normal vector of the edge E within the face F.
        max_steps: Maximum number of marching steps i_max.
        step_size: Step size epsilon for advancing along the edge.
        implicit_surface_phi: Function phi(p) returning the implicit surface value.
        orientation_function_psi: Function psi(p) returning the orientation function value.
        edge_start, edge_end: Endpoints of the edge segment E.
        
    Returns:
        A point p on the primary edge S, or None if not found.
    """
    # 1. Sample a point q on the edge E uniformly
    t = uniform_sampler()
    q = edge_start + (edge_end - edge_start) * t
    
    # 2. Initialize psi_prev
    psi_prev = 0.0
    
    # 3. March along the edge
    for i in range(1, max_steps + 1):
        # Intersect ray from q along face normal n_F with implicit surface phi
        p = intersect_ray_surface(q, face_normal, implicit_surface_phi)
        
        if p is None:
            # No hit, reset psi_prev
            psi_prev = 0.0
        else:
            # Evaluate psi at the current intersection point
            psi_i = orientation_function_psi(p)
            
            # Check for sign change
            if psi_prev * psi_i < 0:
                # Sign change indicates intersection with psi, 
                # and p is on phi, so p is on S
                return p
            
            # Update psi_prev
            psi_prev = psi_i
            
        # Advance q along the edge normal n_E
        q = q + step_size * edge_normal
        
    return None

def uniform_sampler():
    """Standard uniform random number generator in [0, 1) [G]."""
    import random
    return random.uniform(0.0, 1.0)

def intersect_ray_surface(origin, direction, phi_func, max_iter=50, tol=1e-6):
    """
    Standard Newton-Raphson root finding for implicit surface intersection.
    Solves phi(origin + t * direction) = 0 for t >= 0 [G].
    """
    t = 0.0
    for _ in range(max_iter):
        p = origin + t * direction
        val = phi_func(p)
        if abs(val) < tol:
            return p
        # Finite difference gradient along ray direction
        eps = 1e-5
        grad = (phi_func(p + eps * direction) - val) / eps
        if abs(grad) < 1e-12:
            return None
        t -= val / grad
    return None
```

**Edge Cases and Pitfalls:**
*   **Multiple Intersections:** Rays may intersect the surface multiple times [S1]. The method uses range analysis (affine arithmetic) to bound $S$ tighter and assumes only one intersection in this tighter bound [S1]. Without this, one would need to track all intersections and march to the other edge [S1].
*   **No Intersection:** If the ray from $\mathbf{q}$ does not hit the surface, $\psi_{prev}$ is reset to 0 [S1].
*   **End of Edge:** If the marching reaches the end of the edge without finding a sign change, the algorithm returns NULL [S1].

## Subtopics

### Secondary Edge Sampling via Proxy Surface
This method samples the secondary boundary integral by first sampling a surface point using a proxy surface (e.g., a bounding box face) and then a tangent direction [S1]. It sets itself apart from [Primary Edge Sampling](7168-primary-edge-sampling.md) by transforming the integral over the implicit surface $B$ to an integral over the proxy face $F$ using Jacobians $J_{T1}$ and $J_{T2}$ [S1]. It is chosen when secondary boundary integrals need to be evaluated for implicit surfaces [S1]. The procedure defines a proxy face $F$, casts a ray from $\mathbf{q} \in F$ along $\mathbf{n}_F$ toward $B$, and records intersections $T_1(\mathbf{q})$ and $T_2(\mathbf{q})$ [S1]. The integral transforms as $\int_B h(\mathbf{p}) d\mathbf{p} = \int_F \sum_{i=1}^2 h(T_i(\mathbf{q})) J_{T_i}(\mathbf{q}) d\mathbf{q}$ [S1]. In general, there may be more than two intersections, and the count may vary per point; the method sums over all intersections $i$, and points with fewer than $i$ intersections contribute zero via $g_i(\mathbf{q}) = h(T_i(\mathbf{q}))J_{T_i}(\mathbf{q})$ if defined, else $0$ [S1].

### Primary Edge Sampling for Implicit Surfaces
This variant handles implicit surfaces defined as zero-level sets $\phi(x, \pi) = 0$, which do not offer a finite set of edges to sample from, requiring additional steps to sample visibility boundaries [S2, unofficial]. It sets itself apart from [Primary Edge Sampling](7168-primary-edge-sampling.md) by explicitly detailing the use of AABBs and range analysis for implicit surfaces in the context of differentiable rendering surveys [S2, unofficial]. To sample the primary boundary curve $S$, it introduces an AABB of $\phi$, samples points on edge $E$, casts rays in the face normal direction to find intersections with $S$, and marches $\mathbf{q}$ perpendicular to the edge if no intersection is found [S2, unofficial]. Primary boundaries are viewed as the intersected curve $S$ of $\phi$ and $\psi(p) = \langle \nabla \phi(p), (p_N - p) \rangle = 0$, describing positions where the surface normal is perpendicular to the viewing direction [S2, unofficial]. The integral decomposes as $h(p)dA(p) = \sum_{i=1}^N \int_{B_i} h(p)dA(p)$, where $N$ is the maximum possible intersections and $B_i$ are domains divided by ray intersections [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** The AABB size of $6.1 \times 10^{-5}$ was used in experiments, cutting a unit cube 42 times in half [S1].
*   **Strengths:** The method handles implicit surfaces without a finite set of edges by using a proxy bounding box and range analysis to bound the search space [S1].
*   **Limitations:** Assumes only one intersection within the tighter bound provided by range analysis [S1]. May fail to find points if the step size is too large or the edge does not intersect the primary boundary [S1].
*   **When to Use:** When differentiable rendering of implicit surfaces is required, specifically for sampling primary boundary integrals [S1][S2, unofficial].
*   **When Not to Use:** Not given in the sources.

## Background
*   **Origin:** Introduced by Zhou et al. in "Path-Space Differentiable Rendering of Implicit Surfaces" (SIGGRAPH 2024) [S1].
*   **History:** The method extends Path-Space Differentiable Rendering (PSDR) to implicit surfaces, which do not offer a finite set of edges like meshes [S2, unofficial]. It relies on range analysis (affine arithmetic) as described by Stolfi and De Figueiredo (1997) [S1].
*   **Usage:** Used in differentiable rendering of implicit surfaces to sample primary and secondary boundary integrals [S1][S2, unofficial].

## Sources
[S1] Path-Space Differentiable Rendering of Implicit Surfaces, https://doi.org/10.1145/3641519.3657473, fetched 2026-10-30
[S2] A Survey on Physics-based Differentiable Rendering - arXiv.org, https://arxiv.org/pdf/2504.01402, fetched 2026-10-29 (unofficial)
