# Reynolds Transport Theorem for Differentiable Rendering

Also called: Differentiable Rendering via Reynolds Transport Theorem, Path-space Differentiable Rendering (Reynolds Transport Theorem), Reynolds transport theorem for rendering

## Overview
The Reynolds Transport Theorem (RTT) for differentiable rendering computes the gradient of a rendered image with respect to scene parameters by decomposing the derivative of the path integral into an interior term and a boundary term [S1][S2][S3]. This method solves the problem of non-differentiable discontinuities caused by geometric changes (e.g., object motion, deformation) and visibility occlusions, which standard reverse-mode automatic differentiation cannot handle analytically [S1][S2]. It sets itself apart from rasterization-based approximations (like OpenDR or Kato et al.) by providing a principled, exact mathematical formulation that supports transparent surfaces and complex light transport without relying on sigmoid approximations or finite differences [S1].

## How it works
The method models the path space as an evolving manifold $\mathcal{M}(\theta)$ dependent on scene parameters $\theta$ [S2]. The rendering integral is differentiated using the Reynolds transport theorem, separating the derivative into a continuous interior integral and a boundary integral over discontinuities [S2][S4, unofficial].

### Inputs and Outputs
- **Inputs**: Scene parameters $\theta \in \mathbb{R}^d$ (e.g., vertex positions, camera pose), scene geometry $\mathcal{M}(\theta)$, light sources, materials [S2].
- **Outputs**: Gradient $\frac{dI}{d\theta}$ of the rendered image $I(\theta)$ [S2].

### Data Structures
- **Manifold $\mathcal{M}(\theta)$**: The surface on which path vertices lie [S2].
- **Boundary $\partial\mathcal{M}(\theta)$**: The set of discontinuities (e.g., mesh edges, silhouettes) where the integrand is discontinuous [S2].
- **Material Form Parameterization (PSDR variant)**: A reference surface union $B$ independent of $\pi$, mapped to object surfaces $M$ via a differentiable one-to-one mapping $X(\cdot, \pi)$ [S4, unofficial]. This ensures the integration domain $\hat{\Omega}$ is constant, isolating discontinuities to visibility boundaries rather than geometric boundaries [S4, unofficial].

### Formulas
The derivative of the rendered image $I(\theta)$ is given by [S2][S4, unofficial]:

$$
\frac{d}{d\theta} I(\theta) = \int_{\Omega} \left[ f(\bar{\mathbf{x}}) - f(\bar{\mathbf{x}}) \sum_{i=0}^k \kappa(\mathbf{x}_i) \mathcal{V}_{\mathcal{M}(\mathbf{x}_i)} \right] d\mu(\bar{\mathbf{x}}) + \int_{\partial\bar{\Omega}} \Delta f_i(\bar{\mathbf{x}}) \mathcal{V}_{\partial\mathcal{M}_i}(\mathbf{x}_i) d\mu_{\partial\bar{\Omega}}(\bar{\mathbf{x}})
$$

Where:
- $f(\bar{\mathbf{x}})$ is the path contribution function [S2].
- $\bar{\mathbf{x}}$ is a path $\mathbf{x}_0, \dots, \mathbf{x}_k$ [S2].
- $\kappa(\mathbf{x}_i)$ is the total curvature at vertex $\mathbf{x}_i$ [S2].
- $\mathcal{V}_{\mathcal{M}(\mathbf{x}_i)} = \mathbf{n}(\mathbf{x}_i) \cdot v(\mathbf{x}_i)$ is the scalar normal velocity of the manifold, where $\mathbf{n}$ is the unit normal and $v(\mathbf{x}_i) = \frac{d}{d\theta}\mathbf{x}_i$ is the local vertex velocity [S2].
- The interior term accounts for the change in the integrand and the manifold's expansion/contraction [S2].
- The boundary term integrates over the discontinuity set $\partial\bar{\Omega}$ (or $\partial\hat{\Omega}$ in material form) [S2][S4, unofficial].
- $\Delta f_i(\bar{\mathbf{x}})$ is the jump in the integrand across the boundary [S2].
- $\mathcal{V}_{\partial\mathcal{M}_i}$ is the scalar normal velocity of the boundary [S2].

In the **Material Form** (PSDR) formulation, the derivative is [S4, unofficial]:

$$
\frac{\partial I}{\partial \pi} = \int_{\hat{\Omega}} \frac{\partial \hat{f}(\bar{p})}{\partial \pi} d\mu(\bar{p}) + \int_{\partial\hat{\Omega}} \Delta \hat{f}_K(\bar{p}) V_K(p_K) d\mu'(\bar{p})
$$

Where:
- $\hat{f}(\bar{p}) = \prod_{n=0}^{N} \hat{f}_v(\bar{p}, n) \prod_{n=1}^{N} G(x_{n-1} \leftrightarrow x_n)$ is the material measurement contribution [S4, unofficial].
- $\hat{f}_v(\bar{p}, n) = f_v(\bar{x}, n) J(p_n)$, with $J(p_n) = \|dA(x_n)/dA(p_n)\|$ being the Jacobian determinant of the mapping [S4, unofficial].
- $f_v(\bar{x}, n)$ is the vertex contribution: $L_e$ for $n=0$ (emission), $W_e$ for $n=N$ (sensor), and BSDF $f_s$ otherwise [S4, unofficial].
- $\Delta \hat{f}_K(\bar{p}) = \hat{f}(\bar{p}) \frac{\Delta G(x_{K-1} \leftrightarrow x_K)}{G(x_{K-1} \leftrightarrow x_K)}$ is the boundary contribution, where $\Delta G = G^- - G^+$ is the difference in the geometric term approaching the visibility boundary from two sides [S4, unofficial].
- $V_K(p_K) = n_\partial \cdot v_\partial$ is the scalar normal velocity of the boundary segment [S4, unofficial].
- $d\mu'(\bar{p}) = d\ell(p_K) \prod_{n \neq K} dA(p_n)$ is the boundary measure [S4, unofficial].

The boundary integral can be further decomposed into a multi-directional form for Monte Carlo estimation [S4, unofficial]:

$$
I = \int_{\Delta_B} \int_{E} \hat{f}^S \hat{f}_B J_B \hat{f}^D d\sigma(\omega_B) d\ell(x_B)
$$

Where:
- $E$ is the union of all mesh edges [S4, unofficial].
- $\hat{f}^S$ and $\hat{f}^D$ are the sensor-to-boundary and boundary-to-light path contributions, respectively [S4, unofficial].
- $\hat{f}_B = \Delta G(x_0^S \leftrightarrow x_0^D) V_{\Delta_B}$ is the boundary segment contribution [S4, unofficial].
- $J_B$ is the Jacobian determinant of the change of variables from path vertices to the boundary intersection point $x_B$ and direction $\omega_B$ [S4, unofficial].

### Steps
1. **Parameterization**: Define the scene geometry $\mathcal{M}(\theta)$ and parameters $\theta$ [S2]. If using PSDR, define the reference surface $B$ and mapping $X(\cdot, \pi)$ [S4, unofficial].
2. **Interior Integral Estimation**: Sample paths $\bar{\mathbf{x}}$ using standard path tracing or rasterization strategies within the filter support [S1]. Compute the partial derivative of the path contribution with respect to parameters, $\dot{f}(\bar{\mathbf{x}})$ [S2]. Compute the manifold gradient term: $f(\bar{\mathbf{x}}) = \dot{f}(\bar{\mathbf{x}}) - (v(\bar{\mathbf{x}}) - \mathcal{V}_{\mathcal{M}(\mathbf{n})}) \text{grad}_{\mathcal{M}}(f(\bar{\mathbf{x}}))$ [S2]. Accumulate the interior term [S1].
3. **Boundary Integral Estimation (PSDR Monte Carlo)**: Randomly select an edge from the union of all mesh edges $E$ [S4, unofficial]. Pick a point uniformly on the edge to form the boundary segment $(p_0^S, p_0^D)$ [S4, unofficial]. Trace from $p_0^S$ towards the sensor to compute $\hat{f}^S$ [S4, unofficial]. Trace from $p_0^D$ towards the light source to compute $\hat{f}^D$ [S4, unofficial]. Calculate $\hat{f}_B$ using the geometric term difference $\Delta G$ and normal velocity $V_{\Delta_B}$ [S4, unofficial]. Add the product $\hat{f}^S \hat{f}_B J_B \hat{f}^D$ to the gradient estimate [S4, unofficial].
4. **Aggregation**: Sum the interior and boundary estimates to obtain $\frac{dI}{d\theta}$ [S1][S4, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random
from typing import List, Tuple

def compute_gradient_rt(scene_params, scene_geometry, num_samples_interior, num_samples_boundary):
    """
    Computes the gradient of the rendered image with respect to scene_params
    using the Reynolds Transport Theorem decomposition.
    """
    grad_interior = 0.0
    grad_boundary = 0.0
    
    # 1. Interior Integral
    for _ in range(num_samples_interior):
        # Sample a path x_bar in the path space Omega
        path = sample_path(scene_geometry, scene_params)
        
        # Compute partial derivative of path contribution w.r.t params
        partial_f = compute_partial_derivative(path, scene_params)
        
        # Compute vertex velocities v(x) = d/dtheta x(theta)
        velocities = compute_vertex_velocities(path, scene_params)
        
        # Compute unit normals n(x) for each vertex
        normals = compute_vertex_normals(path, scene_geometry)
        
        # Compute scalar normal velocities V_M = n . v
        normal_velocities = [dot(n, v) for n, v in zip(normals, velocities)]
        
        # Compute manifold gradient grad_M(f(x_bar))
        manifold_grad = compute_manifold_gradient(path, scene_params)
        
        # Interior integrand f(x_bar) = dot_f - (v(x_bar) - V_M(n)) * grad_M(f(x_bar))
        interior_term = partial_f - sum((v - nv) * mg for v, nv, mg in zip(velocities, normal_velocities, manifold_grad))
        
        grad_interior += interior_term
        
    # 2. Boundary Integral (PSDR Material Form)
    edges = scene_geometry.mesh_edges
    for _ in range(num_samples_boundary):
        # Step (i): Sample an edge from the union of all mesh edges E
        edge = sample_edge(edges)
        
        # Step (ii): Generate boundary segment (p0_S, p0_D) from the edge
        # Pick a point uniformly on the edge
        p_boundary = uniform_sample_on_edge(edge)
        
        # Change of variables to x_B (intersection) and omega_B (direction)
        x_B, omega_B = change_variable_from_edge(p_boundary, edge)
        
        # Step (iii): Trace path in both directions
        # Trace from sensor to boundary point p0_S
        path_S = trace_sensor_to_boundary(scene_geometry, scene_params, x_B, omega_B)
        f_hat_S = compute_material_contribution(path_S)
        
        # Trace from boundary point p0_D to light source
        path_D = trace_boundary_to_light(scene_geometry, scene_params, x_B, omega_B)
        f_hat_D = compute_material_contribution(path_D)
        
        # Compute boundary segment contribution f_hat_B
        # Delta G is the difference of geometric term approaching boundary from two sides
        delta_G = compute_geometric_term_difference(path_S, path_D)
        V_delta_B = compute_boundary_normal_velocity(edge, scene_params)
        f_hat_B = delta_G * V_delta_B
        
        # Jacobian determinant J_B
        J_B = compute_jacobian_edge_to_boundary(edge, x_B, omega_B)
        
        # Accumulate boundary term
        grad_boundary += f_hat_S * f_hat_B * J_B * f_hat_D
        
    # Scale by sample counts (Monte Carlo estimator)
    grad_interior /= num_samples_interior
    grad_boundary /= num_samples_boundary
    
    return grad_interior + grad_boundary

def sample_path(geometry, params):
    # Returns a path x_bar by sampling inside the filter support or grid
    # Standard path tracing or rasterization strategy [S1]
    return [geometry.sample_point() for _ in range(3)]

def compute_partial_derivative(path, params):
    # Returns d/dtheta f(x_bar) holding geometry fixed [S2]
    # For vertex positions, this is 0. For material params, compute BSDF derivative.
    return 0.0

def compute_vertex_velocities(path, params):
    # Returns v(x) = d/dtheta x(theta) for each vertex in path [S2]
    # For rigid body motion, derived from camera/object transform derivatives
    return [params.velocity] * len(path)

def compute_vertex_normals(path, geometry):
    # Returns unit normal n(x) at each vertex [S2]
    return [geometry.get_normal(v) for v in path]

def compute_manifold_gradient(path, params):
    # Returns grad_M(f(x_bar)) [S2]
    # Gradient of path contribution along the manifold
    return [0.0] * len(path)

def sample_edge(edges):
    # Randomly pick an edge from the union of all mesh edges E [S4, unofficial]
    return random.choice(edges)

def uniform_sample_on_edge(edge):
    # Uniformly pick a point on that edge [S1]
    t = random.uniform(0.0, 1.0)
    return (1.0 - t) * edge[0] + t * edge[1]

def change_variable_from_edge(p_boundary, edge):
    # Change of variable from p0_S, p0_D to x_B and omega_B [S4, unofficial]
    x_B = p_boundary
    omega_B = normalize(edge[1] - edge[0])
    return x_B, omega_B

def trace_sensor_to_boundary(geometry, params, x_B, omega_B):
    # Trace from sensor to boundary point [S4, unofficial]
    return [geometry.ray_intersect(x_B, omega_B)]

def trace_boundary_to_light(geometry, params, x_B, omega_B):
    # Trace from boundary point to light source [S4, unofficial]
    return [geometry.ray_intersect(x_B, -omega_B)]

def compute_material_contribution(path):
    # Computes f_hat(p_bar) = prod f_hat_v * prod G [S4, unofficial]
    contribution = 1.0
    for i in range(len(path) - 1):
        contribution *= geometric_term(path[i], path[i+1])
    return contribution

def compute_geometric_term_difference(path_S, path_D):
    # Returns G^- - G^+ [S4, unofficial]
    return geometric_term(path_S[0], path_D[0]) - geometric_term(path_D[0], path_S[0])

def compute_boundary_normal_velocity(edge, params):
    # Returns n_partial dot v_partial [S4, unofficial]
    n_partial = normalize(edge[1] - edge[0])
    v_partial = params.velocity
    return dot(n_partial, v_partial)

def compute_jacobian_edge_to_boundary(edge, x_B, omega_B):
    # Returns J_B = ||dA(x_n)/dA(p_n)|| [S4, unofficial]
    return 1.0

def geometric_term(p1, p2):
    # G(x <-> y) = V(x <-> y) * |n(x) . xy| * |n(y) . xy| / ||x-y||^2 [S4, unofficial]
    return 1.0

def normalize(v):
    return v / math.sqrt(dot(v, v))

def dot(v1, v2):
    return sum(a * b for a, b in zip(v1, v2))
```

### Parameters
- $\theta$: Set of $d$ parameters describing the scene (e.g., vertex positions, camera pose) [S2].
- $N_i$: Number of samples for the interior integral [S1].
- $N_b$: Number of samples for the boundary integral [S1].

### Edge Cases and Pitfalls
- **Discontinuities**: Geometric changes cause discontinuities in rendering [S3]. The boundary term is essential to handle these; omitting it leads to incorrect gradients [S3].
- **Sparse Boundary**: The boundary set is often sparse in image space compared to the number of pixels [S1]. Using fewer samples $N_b$ than pixels can achieve low error [S1].
- **2D/3D Projection**: In 2D/3D, the boundary movement speed must be projected to the normal direction to account for infinitesimal area changes, unlike the 1D case where the boundary is always aligned with the normal [S1].
- **Transparent Surfaces**: The method supports transparent surfaces without modification, unlike some rasterization-based methods that assume one triangle per pixel [S1].
- **Precision**: Querying $f$ from two sides of the boundary requires a small $\epsilon$ to avoid exact boundary evaluation issues [S1].

## Subtopics

### [Scene Derivatives for Evolving Surfaces](8805-scene-derivatives-for-evolving-surfaces.md)
A framework for differentiating integrals over implicit surfaces that change shape, decomposing the derivative into interior and boundary terms, handling parameterization dependence of tangential velocity.

### [Differentiable Rendering from First Principles](22193-differentiable-rendering-from-first-principles.md)
Derives correct derivatives from first principles, handling discontinuities caused by occlusion and object boundaries without approximation.

## Operating characteristics
- **Time Complexity**: $O(N_i + N_b)$, where $N_i$ is the number of interior samples and $N_b$ is the number of boundary samples [S1].
- **Memory Complexity**: $O(n)$ relative to output size, enabling single-pass or tightly coupled backward passes [G].
- **Performance**: The boundary integral can be computed with much fewer samples than pixels due to the sparsity of boundaries in image space [S1]. Ray tracing hardware support is closing the performance gap with rasterization [S1].
- **Strengths**: Exact analytical gradients for geometric changes; supports transparent surfaces and complex light transport; no need for sigmoid approximations or finite differences [S1].
- **Limitations**: Requires ray tracing for efficient boundary evaluation (random query to pixel integrand); rasterization-based implementations are possible but may be wasteful [S1].

## Background
The Reynolds Transport Theorem for differentiable rendering was introduced by Zhao, Jakob, and Li in 2020 [S1]. It generalizes the concept of edge sampling to a global domain, providing a principled mathematical model for differentiable rendering [S4, unofficial]. The method has been implemented in renderers like PSDR-CUDA and extended to support participating media and transient rendering [S2][S3][S4, unofficial].

## Sources
[S1] Physics-based differentiable rendering, https://doi.org/10.1145/3388769.3407454, fetched 2026-10-29
[S2] Differentiable transient rendering, https://doi.org/10.1145/3478513.3480498, fetched 2026-10-28
[S3] PSDR-Room: Single Photo to Scene using Differentiable Rendering, https://doi.org/10.1145/3610548.3618165, fetched 2026-11-08
[S4] A Survey on Physics-based Differentiable Rendering - arXiv.org, https://arxiv.org/pdf/2504.01402, fetched 2026-10-29 (unofficial)
