# Forward Vertex PDFs

Also called: Forward PDF, Unidirectional Path Segment PDF

## Overview
Forward Vertex PDFs define the probability density function (PDF) for a unidirectional path segment sampled in the same direction as the random walk, used to assign weights when combining multiple sampling strategies in volumetric path tracing [S1]. They decompose the joint probability of a path into conditional vertex PDFs, distinguishing between the initial vertex, directional scattering, and distance sampling [S1]. This method is essential for Weighted Importance Sampling, allowing unbiased estimation when samples are drawn from a source distribution $q$ but weighted as if drawn from a target distribution $p$ [S1].

## How it works
The forward vertex PDF describes the likelihood of generating a specific path $\bar{\mathbf{y}} = (\mathbf{y}_0, \dots, \mathbf{y}_{s-1})$ of $s$ vertices by sampling sequentially from the light source or camera into the medium [S1]. The total PDF for the subpath is the product of the individual vertex PDFs [S1].

### Inputs and Outputs
*   **Input**: A path $\bar{\mathbf{y}}$ consisting of vertices $\mathbf{y}_i \in \mathbb{R}^3$ [S1].
*   **Output**: The forward vertex PDF $p_i^{\rightarrow}(\bar{\mathbf{y}})$ for each vertex $i$, and the total subpath PDF $p_s(\bar{\mathbf{y}})$ [S1].

### Data Structures
The method operates on geometric primitives:
*   $\mathbf{y}_i$: Position of vertex $i$ in 3D Euclidean space [S1].
*   $\omega_{i-1 \to i}$: Direction vector from $\mathbf{y}_{i-1}$ to $\mathbf{y}_i$ [S1].
*   $l_i$: Euclidean distance between $\mathbf{y}_{i-1}$ and $\mathbf{y}_i$ [S1].

### Definitions
*   $p(\cdot)$: Unconditional PDF with respect to the Euclidean volume measure on $\mathbb{R}^3$ [S1].
*   $p_{\omega}(\cdot)$: Directional PDF with respect to the solid angle measure [S1].
*   $p_{\tau}(\cdot)$: Distance PDF with respect to the Euclidean length measure on $\mathbb{R}^1$ [S1].
*   $G(\mathbf{a}, \mathbf{b})$: Geometry factor converting the solid angle $\times$ length product measure to a volume measure [S1].

### Formulas
The forward vertex PDF $p_i^{\rightarrow}(\bar{\mathbf{y}})$ is defined recursively [S1]:

$$
p_i^{\rightarrow}(\bar{\mathbf{y}}) = \begin{cases} 
p(\mathbf{y}_0) & \text{if } i = 0, \\
p_{\omega,i}^{\rightarrow}(\bar{\mathbf{y}}) G(\mathbf{y}_{i-1}, \mathbf{y}_i) p_{\tau,i}^{\rightarrow}(\bar{\mathbf{y}}) & \text{otherwise.}
\end{cases}
$$

The directional component $p_{\omega,i}^{\rightarrow}(\bar{\mathbf{y}})$ depends on the vertex index [S1]:

$$
p_{\omega,i}^{\rightarrow}(\bar{\mathbf{y}}) = \begin{cases} 
p_{\omega}(\mathbf{y}_0 \rightarrow \mathbf{y}_1) & \text{if } i = 1, \\
p_{\omega}(\mathbf{y}_{i-2} \rightarrow \mathbf{y}_{i-1} \rightarrow \mathbf{y}_i) & \text{if } i > 1.
\end{cases}
$$

The distance component is simply the PDF of the sampled distance [S1]:

$$
p_{\tau,i}^{\rightarrow}(\bar{\mathbf{y}}) = p_{\tau}(\mathbf{y}_{i-1} \rightarrow \mathbf{y}_i).
$$

The total PDF for a subpath $\bar{\mathbf{y}}$ with $s$ vertices is the product of all forward vertex PDFs [S1]:

$$
p_s(\bar{\mathbf{y}}) = \prod_{i=0}^{s-1} p_i^{\rightarrow}(\bar{\mathbf{y}}).
$$

### Pseudocode
The following Python-like pseudocode computes the forward vertex PDFs for a given path [S1]. It implements standard vector operations inline to remain self-contained [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_forward_vertex_pdfs(path_vertices):
    """
    Computes forward vertex PDFs for a unidirectional path.
    
    Args:
        path_vertices: List of 3D points [y_0, y_1, ..., y_{s-1}]
        
    Returns:
        vertex_pdfs: List of PDF values [p_0, p_1, ..., p_{s-1}]
        total_pdf: The product of all vertex PDFs
    """
    s = len(path_vertices)
    vertex_pdfs = [0.0] * s
    
    # Vertex 0: Initial position PDF p(y_0) w.r.t Euclidean volume [S1]
    vertex_pdfs[0] = p_unconditional_position(path_vertices[0])
    
    for i in range(1, s):
        y_prev = path_vertices[i-1]
        y_curr = path_vertices[i]
        
        # 1. Directional PDF p_omega [S1]
        if i == 1:
            # p_omega(y_0 -> y_1)
            omega = normalize(y_curr, y_prev)
            p_omega_val = p_directional(y_prev, omega)
        else:
            # p_omega(y_{i-2} -> y_{i-1} -> y_i)
            y_prev_prev = path_vertices[i-2]
            omega_prev = normalize(y_prev, y_prev_prev)
            omega_curr = normalize(y_curr, y_prev)
            p_omega_val = p_directional_conditional(y_prev_prev, y_prev, omega_prev, omega_curr)
            
        # 2. Geometry Factor G(y_{i-1}, y_i) [S1]
        # Converts solid angle * length measure to volume measure [S1]
        dx, dy, dz = y_curr[0]-y_prev[0], y_curr[1]-y_prev[1], y_curr[2]-y_prev[2]
        dist_sq = dx*dx + dy*dy + dz*dz
        if dist_sq < 1e-12:
            g_val = 0.0
        else:
            # Standard measure conversion factor for volume [G]
            g_val = 1.0 / dist_sq 
            
        # 3. Distance PDF p_tau [S1]
        dist = math.sqrt(dist_sq)
        p_tau_val = p_distance(y_prev, y_curr, dist)
        
        # Combine components [S1]
        vertex_pdfs[i] = p_omega_val * g_val * p_tau_val
        
    # Total PDF [S1]
    total_pdf = 1.0
    for pdf in vertex_pdfs:
        total_pdf *= pdf
        
    return vertex_pdfs, total_pdf

def normalize(p, origin):
    """Returns unit vector from origin to p [G]."""
    dx, dy, dz = p[0]-origin[0], p[1]-origin[1], p[2]-origin[2]
    length = math.sqrt(dx*dx + dy*dy + dz*dz)
    return (dx/length, dy/length, dz/length)

def p_unconditional_position(y):
    """Unconditional PDF w.r.t Euclidean volume on R^3 [S1]."""
    # [G] Typically the emission PDF from a light source or camera position PDF.
    return 1.0

def p_directional(y, omega):
    """Directional PDF w.r.t solid angle measure [S1]."""
    # [G] Often the phase function p(omega_in -> omega_out) or emission direction PDF.
    return 1.0

def p_directional_conditional(y_prev_prev, y_prev, omega_prev, omega_curr):
    """Conditional directional PDF given previous direction [S1]."""
    # [G] Usually the phase function p(omega_prev -> omega_curr).
    return 1.0

def p_distance(y_prev, y_curr, dist):
    """Distance PDF w.r.t Euclidean length on R^1 [S1]."""
    # [G] Typically the transmittance-based PDF: beta(x) * T(x, x+dist).
    return 1.0
```

### Edge Cases and Pitfalls
*   **Zero Distance**: If $\mathbf{y}_{i-1} = \mathbf{y}_i$, the distance is zero, leading to division by zero in the geometry factor $G$ [G]. A guard clause is required [G].
*   **Measure Consistency**: The PDFs must be consistent with the measures used during sampling: $p_{\omega}$ w.r.t solid angle, $p_{\tau}$ w.r.t Euclidean length, and $p$ w.r.t volume [S1]. Mixing measures (e.g., using solid angle PDF but forgetting the $1/r^2$ factor in $G$) results in biased weights [G].
*   **Visibility**: The geometry factor $G$ is zero if the path segment is occluded [G]. If the path is sampled through an occluder, the PDF should ideally be zero, or the weight will be zero [G].

## Subtopics

### Reverse Vertex PDFs
The reverse PDF $p_i^{\leftarrow}(\bar{\mathbf{y}})$ is used for paths sampled in the opposite direction of the random walk (e.g., from camera to light) [S1]. It is defined similarly to the forward PDF but traverses the path backwards [S1].
*   **Formula**:
    $$
    p_i^{\leftarrow}(\bar{\mathbf{y}}) = \begin{cases} 
    p(\mathbf{y}_k) & \text{if } i = k, \\
    p_{\omega,i}^{\leftarrow}(\bar{\mathbf{y}}) G(\mathbf{y}_i, \mathbf{y}_{i+1}) p_{\tau,i}^{\leftarrow}(\bar{\mathbf{y}}) & \text{otherwise.}
    \end{cases}
    $$
*   **Directional Component**:
    $$
    p_{\omega,i}^{\leftarrow}(\bar{\mathbf{y}}) = \begin{cases} 
    p_{\omega}(\mathbf{y}_{k-1} \leftarrow \mathbf{y}_k) & \text{if } i = k-1, \\
    p_{\omega}(\mathbf{y}_i \leftarrow \mathbf{y}_{i+1} \leftarrow \mathbf{y}_{i+2}) & \text{if } i < k-1.
    \end{cases}
    $$
*   **Usage**: Required for Multiple Importance Sampling (MIS) when combining forward (light) and backward (camera) path segments to balance sampling strategies [S1].

### Path Tracing PDF Derivation
This variant provides the explicit derivation of the ray PDFs for distance and direction sampling in standard path tracing, often used as the basis for the $p_{\tau}$ and $p_{\omega}$ terms in the general forward vertex PDF [S2, S2, unofficial].
*   **Distance PDF**: $\mu_d(l_b|\mathbf{x}_{b-1}, \omega_{b-1}) = \beta(\mathbf{x}_{b-1} + l_b \omega_{b-1}) T(\mathbf{x}_{b-1}, \mathbf{x}_{b-1} + l_b \omega_{b-1})$, where $\beta$ is the extinction coefficient and $T$ is transmittance [S2, S2, unofficial].
*   **Direction PDF**: $\mu_\omega(\omega_b|\omega_{b-1}, \mathbf{x}_b) = f_p(\mathbf{x}_b, \cos \theta_{b-1,b})$, where $f_p$ is the phase function [S2, S2, unofficial].
*   **Ray PDF**: $\mu_{\text{ray}}(\mathcal{R}_b|\mathcal{R}_{b-1}) = \beta(\mathbf{x}_b) f_p(\mathbf{x}_b, \cos \theta_{b-1,b}) T(\mathbf{x}_{b-1}, \mathbf{x}_b) G(\mathbf{x}_{b-1}, \mathbf{x}_b)$ [S2, S2, unofficial].
*   **Total Path PDF**: For a path with $B$ segments, $\mu_d(\bar{\mathbf{x}}) = \frac{1}{4\pi} \prod_{b=1}^B \beta(\mathbf{x}_b) f_p(\mathbf{x}_b, \theta_{b-1,b}) T(\mathbf{x}_{b-1}, \mathbf{x}_b) G(\mathbf{x}_{b-1}, \mathbf{x}_b)$ [S2, S2, unofficial].

## Operating characteristics
*   **Complexity**: Computing the forward vertex PDFs is $O(s)$ where $s$ is the number of vertices in the path, as each vertex PDF depends only on local geometric quantities and previous vertices [G].
*   **Memory**: Requires storing the path vertices and intermediate PDF values, resulting in linear memory usage in the path length [G].
*   **Strengths**: Provides a rigorous, unbiased way to weight samples from arbitrary sampling strategies [S1]. Essential for MIS in complex volumetric scenes where different strategies (e.g., light sampling vs. camera sampling) have different efficiencies [S1].
*   **Limitations**: Requires accurate computation of geometry factors and visibility, which can be expensive in dense participating media [G]. Incorrect measure definitions lead to bias [S1].

## Background
Forward Vertex PDFs were formalized in the context of unidirectional path tracing and Multiple Importance Sampling for volumetric light transport [S1]. The notation and derivation are presented in [S1], which discusses efficient hardware acceleration of robust volumetric light transport. The underlying principles of importance sampling and PDF derivation for path tracing are detailed in [S2, S2, unofficial].

## Sources
[S1] Efficient Hardware Acceleration of Robust Volumetric Light Transport Simulation, https://doi.org/10.1111/cgf.14802, fetched 2026-10-27
[S2] Accelerating Inverse Rendering By Using a GPU and Reuse of Light Paths, https://doi.org/10.48550/arxiv.2110.00085, fetched 2026-10-26 (unofficial)
