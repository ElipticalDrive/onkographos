# Neural Normal Mapping

Also called: Normal Mapping with Neural SDFs

## Overview
Neural normal mapping is a technique for computing smooth surface normals for a coarse surface $S$ by evaluating the gradient of a finer, nested neural Signed Distance Function (SDF) $f_\theta$ at points on $S$ [S1, unofficial]. It solves the problem of transferring high-frequency geometric detail from a continuous implicit representation to a discrete or coarse surface without relying on UV parametrization or texture interpolation [S1, unofficial]. Unlike classic normal mapping, which suffers from parametrization distortions and requires topological consistency between meshes, this method is volumetric, automatic, and continuous [S1, unofficial]. It builds on [Sphere Tracing and Step Rules](9643-sphere-tracing-and-step-rules.md).

## How it works
**Inputs and Outputs:**
*   **Input:** A coarse surface $S$ (e.g., a triangle mesh or a coarse neural SDF level set) and a fine neural SDF $f_\theta: \mathbb{R}^3 \rightarrow \mathbb{R}$ with parameters $\theta$ [S1, unofficial].
*   **Constraint:** The coarse surface $S$ must be nested within a tubular neighborhood of the zero-level set of $f_\theta$, specifically $S \subset \{ \mathbf{p} \mid |f_\theta(\mathbf{p})| \leq \delta \}$ [S1, unofficial].
*   **Output:** A normal vector field defined on $S$, where each point $\mathbf{p} \in S$ is assigned a normal $\mathbf{N}_\theta(\mathbf{p})$ [S1, unofficial].

**Data Structures:**
*   **Neural SDF $f_\theta$:** A smooth neural network with parameters $\theta$ that outputs a scalar distance value for any 3D point and supports analytic gradient computation via automatic differentiation [S1, unofficial].
*   **Coarse Surface $S$:** Represented as a set of queryable points (e.g., mesh vertices) or a queryable coarse SDF level set [S1, unofficial].

**Numbered Steps:**
1.  **Neighborhood Verification:** Verify that the query point $\mathbf{p}$ on the coarse surface $S$ lies within the $\delta$-neighborhood of the fine surface [S1, unofficial]. If $|f_\theta(\mathbf{p})| > \delta$, the gradient $\nabla f_\theta(\mathbf{p})$ may not correspond to the closest point on $S_\theta$, leading to incorrect normals [S1, unofficial].
2.  **Gradient Evaluation:** Compute the gradient of the fine neural SDF at $\mathbf{p}$ analytically using automatic differentiation or backpropagation through the network weights $\theta$: $\mathbf{N}_\theta(\mathbf{p}) = \nabla f_\theta(\mathbf{p})$ [S1, unofficial].
3.  **Normal Assignment:** Assign $\mathbf{N}_\theta(\mathbf{p})$ as the surface normal for shading at $\mathbf{p}$ [S1, unofficial].

**Formulas:**
*   **Normal Calculation:**
    $$ \mathbf{N}_\theta(\mathbf{p}) = \nabla f_\theta(\mathbf{p}) = \left[ \frac{\partial f_\theta}{\partial x}, \frac{\partial f_\theta}{\partial y}, \frac{\partial f_\theta}{\partial z} \right]_{\mathbf{p}} $$
    [S1, unofficial].
*   **Closest Point Mapping:** The normal $\mathbf{N}_\theta(\mathbf{p})$ evaluated at $\mathbf{p}$ is also the normal of the fine surface $S_\theta$ (the zero-level set of $f_\theta$) at its closest point $\mathbf{q}$ [S1, unofficial]. The closest point $\mathbf{q}$ is found by moving from $\mathbf{p}$ along the negative gradient direction by the distance $f_\theta(\mathbf{p})$:
    $$ \mathbf{q} = \mathbf{p} - f_\theta(\mathbf{p}) \mathbf{N}_\theta(\mathbf{p}) $$
    [S1, unofficial]. If $|\nabla f_\theta| = 1$, the path from $\mathbf{p}$ to $\mathbf{q}$ is a straight line, and the normal is constant along this path, implying $\nabla f_\theta(\mathbf{q}) = \nabla f_\theta(\mathbf{p})$ [S1, unofficial].

**Parameters:**
*   **$\delta$ (Neighborhood Radius):** The radius of the neighborhood $[|f_\theta| \leq \delta]$ in which the coarse surface $S$ is nested [S1, unofficial].
*   **Typical values:** Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Outside Neighborhood:** If $\mathbf{p}$ is outside the tubular neighborhood $[|f_\theta| \leq \delta]$, the gradient $\nabla f_\theta(\mathbf{p})$ may not correspond to the closest point on $S_\theta$, leading to incorrect normals [S1, unofficial].
*   **Critical Points:** If $\nabla f_\theta$ has critical points within the neighborhood, the mapping from $\mathbf{p}$ to the closest point on $S_\theta$ via integration of $-\nabla f_\theta$ may fail [S1, unofficial]. However, the set of critical points of SDFs has zero measure, so this is rarely a problem in practice [S1, unofficial].
*   **Lipschitz Constant:** The method assumes $|\nabla f_\theta| \approx 1$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def norm(v):
    """Euclidean norm of a vector."""
    return math.sqrt(sum(x * x for x in v))

def compute_autodiff_gradient(network, x):
    """Computes gradient via automatic differentiation/backpropagation [G]."""
    # Standard autodiff implementation (e.g., torch.autograd.grad or jax.grad)
    return network.gradient(x)

def neural_normal_mapping(p, sdf, delta):
    """
    Computes the normal for a coarse surface point using a fine neural SDF.
    
    Args:
        p: 3D point on the coarse surface S.
        sdf: A callable neural network f_theta returning distance.
        delta: The radius of the valid neighborhood.
        
    Returns:
        normal: The computed normal vector N_theta(p).
    """
    # 1. Evaluate SDF distance
    dist = sdf(p)
    
    # 2. Compute gradient analytically via automatic differentiation [G]
    grad = compute_autodiff_gradient(sdf, p)
    
    # 3. Neighborhood verification
    if abs(dist) > delta:
        # [G] Fallback: gradient may not correspond to closest point outside neighborhood
        return grad / norm(grad)
        
    # 4. Normal assignment
    return grad
```

## Subtopics

### Multiscale Sphere Tracing with Neural Normal Mapping
Uses a hierarchy of nested neural SDFs where coarse SDFs accelerate ray marching and finer SDFs provide normals via neural normal mapping, reducing the need for additional sphere tracing iterations [S1, unofficial]. Choose this when rendering complex implicit geometry at interactive frame rates. [Link](9643-sphere-tracing-and-step-rules.md).

### Neural SDF Animation
Applies neural normal mapping to time-varying neural SDFs $f_\theta(\cdot, t)$ by continuously mapping the normals of the animated fine surface to the coarse surface [S1, unofficial]. Choose this for dynamic scenes where topology changes or deformation is encoded implicitly. [Link](3850-deformation-and-transformation-handling.md).

## Operating characteristics
*   **Strengths:** Produces continuous and smooth normals; requires no UV parametrization; handles arbitrary topology; avoids discretization artifacts associated with finite differences or mesh interpolation [S1, unofficial].
*   **Limitations:** Requires the coarse surface to be strictly within a small tubular neighborhood of the fine SDF; relies on the neural network being trained to satisfy the Lipschitz condition $|\nabla f_\theta| \approx 1$ [S1, unofficial].
*   **When to use:** Real-time rendering of static and animated 3D scenes where high-frequency detail is encoded in a neural SDF and needs to be displayed on a coarser representation or mesh [S1, unofficial].
*   **When not to use:** When the coarse surface lies far from the fine implicit geometry, or when the neural network exhibits critical points or violates the unit gradient constraint within the sampling region [S1, unofficial].

## Background
Neural normal mapping was introduced in the paper "Neural Implicit Mapping via Nested Neighborhoods" (2022) [S1, unofficial]. It addresses limitations of classic normal mapping, such as parametrization distortions and the need for matching topology, by leveraging the continuous nature of neural SDFs [S1, unofficial]. The method is used in real-time rendering pipelines for static and animated 3D scenes, particularly where multiscale implicit representations are employed to optimize sphere tracing performance [S1, unofficial].

## Sources
[S1] Neural Implicit Mapping via Nested Neighborhoods, https://arxiv.org/abs/2201.09147v2, fetched 2026-10-26 (unofficial)
