# Vector Topology Analysis

Also called: Topology skeleton tracing, Vector Field Topology Analysis, Critical point classification, 临界点分类

## Overview
Vector Topology Analysis is a technique for analyzing vector field topology based on critical point classification to capture global features of a flow field [S1, unofficial]. It identifies critical points (where the vector magnitude is zero) and classifies them using the eigenvalues of the Jacobian matrix, then constructs a topology skeleton by tracing streamlines along eigenvectors [S1, unofficial]. It differs from advection techniques like [Stream Lines](4796-stream-lines.md) by focusing on the structural skeleton and singularities rather than continuous trajectories [G], and from [Scalarization of Vector Fields](15218-scalarization-of-vector-fields.md) by preserving directional information through eigenvector-based tracing [G].

## How it works
**Inputs:** A discrete vector field $\mathbf{v}(\mathbf{x})$ defined on a domain $\Omega \subset \mathbb{R}^n$ (typically 2D or 3D) [S1, unofficial][S2, unofficial].
**Outputs:** A set of classified critical points and a topology skeleton (separatrices) connecting them [S1, unofficial].

**Data Structures:**
1.  **Vector Field Grid:** A structured or unstructured grid storing vector components $(v_x, v_y, v_z)$ at nodes or cell centers [G].
2.  **Critical Point List:** A list of points $\mathbf{p}_i$ with attributes: position $\mathbf{p}_i$, classification type, Jacobian matrix $J(\mathbf{p}_i)$, and eigenvalues/eigenvectors [G].
3.  **Topology Skeleton:** A set of curves (separatrices) created by tracing streamlines starting from the neighborhood of critical points, and following the direction of eigenvectors [S1, unofficial].

**Steps:**

1.  **Locate Critical Points:**
    Find points $\mathbf{x}$ where $\mathbf{v}(\mathbf{x}) = \mathbf{0}$ [S1, unofficial][S2, unofficial].
    *   **In 2D:** Solve the simultaneous bilinear equations derived from the vector components analytically [S1, unofficial].
    *   **In 3D:** Use numerical methods such as Newton-Raphson to locate critical points [S1, unofficial].

2.  **Compute Jacobian and Eigenvalues:**
    For each critical point $\mathbf{p}$, compute the Jacobian matrix $J$ of partial derivatives:
    $$
    J(\mathbf{p}) = \begin{bmatrix}
    \frac{\partial v_x}{\partial x} & \frac{\partial v_x}{\partial y} & \frac{\partial v_x}{\partial z} \\
    \frac{\partial v_y}{\partial x} & \frac{\partial v_y}{\partial y} & \frac{\partial v_y}{\partial z} \\
    \frac{\partial v_z}{\partial x} & \frac{\partial v_z}{\partial y} & \frac{\partial v_z}{\partial z}
    \end{bmatrix}_{\mathbf{x}=\mathbf{p}}
    $$
    Compute the eigenvalues $\lambda_i$ and eigenvectors $\mathbf{e}_i$ of $J(\mathbf{p})$ [S1, unofficial][S2, unofficial].

3.  **Classify Critical Points:**
    Classify the point based on the signs and types (real/complex) of the eigenvalues [S1, unofficial][S3, unofficial]:
    *   **Source (Repelling Node):** All eigenvalues have positive real parts (flow outgoing) [G].
    *   **Sink (Attracting Node):** All eigenvalues have negative real parts (flow incoming) [G].
    *   **Saddle:** Mixed signs of real parts (flow incoming along some directions, outgoing along others) [S2, unofficial].
    *   **Center:** Purely imaginary eigenvalues (vortex center) [S3, unofficial].
    *   **Focus:** Complex conjugate eigenvalues (Repelling or Attracting depending on the sign of the real part) [S1, unofficial].
    *   **Node:** Real eigenvalues with same sign (Repelling or Attracting) [S1, unofficial].
    *   *Note:* Standard convention defines sources as outgoing and sinks as incoming [G], though S2 describes them with reversed velocity directions [S2, unofficial]. Sources and sinks are impossible for incompressible flow [S2, unofficial].

4.  **Trace Topology Skeleton (Separatrices):**
    Create the skeleton by tracing streamlines starting from the neighborhood of critical points, following the direction of eigenvectors [S1, unofficial].
    *   For a saddle point, separatrices are traced along the eigenvectors corresponding to the negative eigenvalues (stable manifold, incoming) and positive eigenvalues (unstable manifold, outgoing) [G].
    *   Integration follows the vector field direction $\frac{d\mathbf{x}}{dt} = \mathbf{v}(\mathbf{x})$ [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def vector_topology_analysis(vector_field_func, domain_bounds, grid_spacing):
    """
    Analyzes vector field topology by finding critical points and tracing separatrices.
    
    Args:
        vector_field_func: Callable returning (vx, vy, vz) for any (x, y, z).
        domain_bounds: Tuple of (min_x, max_x, min_y, max_y, min_z, max_z).
        grid_spacing: Step size for initial grid search.
        
    Returns:
        critical_points: List of classified critical point dictionaries.
        skeleton: List of streamline segment lists forming the topology skeleton.
    """
    critical_points = []
    skeleton = []
    
    # Step 1: Locate Critical Points via grid search and refinement
    zero_points = find_critical_points(vector_field_func, domain_bounds, grid_spacing)
    
    for p in zero_points:
        # Step 2: Compute Jacobian and Eigenvalues
        J = compute_jacobian(vector_field_func, p)
        eigenvalues, eigenvectors = compute_eigen_decomposition(J)
        
        # Step 3: Classify Critical Point
        classification = classify_critical_point(eigenvalues)
        
        cp = {
            'position': p,
            'classification': classification,
            'jacobian': J,
            'eigenvalues': eigenvalues,
            'eigenvectors': eigenvectors
        }
        critical_points.append(cp)
        
        # Step 4: Trace Separatrices (Skeleton)
        separatrices = trace_separatrices(cp, vector_field_func, domain_bounds)
        skeleton.extend(separatrices)
        
    return critical_points, skeleton

def find_critical_points(v_func, bounds, spacing):
    """Finds points where vector magnitude is near zero using grid search and Newton-Raphson refinement."""
    candidates = []
    min_x, max_x, min_y, max_y, min_z, max_z = bounds
    x = min_x
    while x <= max_x:
        y = min_y
        while y <= max_y:
            z = min_z
            while z <= max_z:
                vx, vy, vz = v_func(x, y, z)
                if math.sqrt(vx**2 + vy**2 + vz**2) < 1e-4:
                    candidates.append((x, y, z))
                z += spacing
            y += spacing
        x += spacing
    # Refine candidates using Newton-Raphson (standard implementation omitted for brevity)
    return candidates

def compute_jacobian(v_func, p, h=1e-5):
    """Computes the 3x3 Jacobian matrix using central finite differences."""
    x, y, z = p
    J = [[0.0]*3 for _ in range(3)]
    # Partial derivatives for vx
    vx_p, _, _ = v_func(x+h, y, z)
    vx_m, _, _ = v_func(x-h, y, z)
    _, vy_p, _ = v_func(x, y+h, z)
    _, vy_m, _ = v_func(x, y-h, z)
    _, _, vz_p = v_func(x, y, z+h)
    _, _, vz_m = v_func(x, y, z-h)
    J[0][0] = (vx_p - vx_m) / (2*h)
    J[0][1] = (vy_p - vy_m) / (2*h)
    J[0][2] = (vz_p - vz_m) / (2*h)
    # Partial derivatives for vy
    vx_p, _, _ = v_func(x+h, y, z)
    vx_m, _, _ = v_func(x-h, y, z)
    _, vy_p, _ = v_func(x, y+h, z)
    _, vy_m, _ = v_func(x, y-h, z)
    _, _, vz_p = v_func(x, y, z+h)
    _, _, vz_m = v_func(x, y, z-h)
    J[1][0] = (vx_p - vx_m) / (2*h)
    J[1][1] = (vy_p - vy_m) / (2*h)
    J[1][2] = (vz_p - vz_m) / (2*h)
    # Partial derivatives for vz
    vx_p, _, _ = v_func(x+h, y, z)
    vx_m, _, _ = v_func(x-h, y, z)
    _, vy_p, _ = v_func(x, y+h, z)
    _, vy_m, _ = v_func(x, y-h, z)
    _, _, vz_p = v_func(x, y, z+h)
    _, _, vz_m = v_func(x, y, z-h)
    J[2][0] = (vx_p - vx_m) / (2*h)
    J[2][1] = (vy_p - vy_m) / (2*h)
    J[2][2] = (vz_p - vz_m) / (2*h)
    return J

def compute_eigen_decomposition(J):
    """Computes eigenvalues and eigenvectors for a 3x3 matrix using standard linear algebra routines [G]."""
    import numpy.linalg as la
    eigenvalues, eigenvectors = la.eig(J)
    return eigenvalues, eigenvectors

def classify_critical_point(eigenvalues):
    """Classifies a critical point based on eigenvalues of the Jacobian."""
    real_parts = [e.real for e in eigenvalues]
    is_real = all(abs(e.imag) < 1e-6 for e in eigenvalues)
    
    if is_real:
        signs = [1 if s > 0 else (-1 if s < 0 else 0) for s in real_parts]
        if all(s > 0 for s in signs):
            return "Repelling Node"
        elif all(s < 0 for s in signs):
            return "Attracting Node"
        elif any(s > 0 for s in signs) and any(s < 0 for s in signs):
            return "Saddle Point"
        else:
            return "Degenerate"
    else:
        if all(rp > 0 for rp in real_parts):
            return "Repelling Focus"
        elif all(rp < 0 for rp in real_parts):
            return "Attracting Focus"
        elif all(abs(rp) < 1e-6 for rp in real_parts):
            return "Center"
        else:
            return "Saddle Focus"

def trace_separatrices(cp, v_func, bounds, step_size=0.01, max_steps=1000):
    """Traces streamlines from a critical point along eigenvector directions."""
    separatrices = []
    p = cp['position']
    eigenvalues = cp['eigenvalues']
    eigenvectors = cp['eigenvectors']
    
    for i, eigvec in enumerate(eigenvectors):
        eigenvalue = eigenvalues[i]
        # Trace along stable (negative real part) and unstable (positive real part) manifolds
        directions = [1, -1] if abs(eigenvalue.real) > 1e-6 else [1]
        
        for direction in directions:
            path = [p]
            # Step initially along eigenvector to enter the neighborhood
            current_pos = list(p) + [direction * step_size * v for v in eigvec]
            
            for _ in range(max_steps):
                if not (bounds[0] <= current_pos[0] <= bounds[1] and
                        bounds[2] <= current_pos[1] <= bounds[3] and
                        bounds[4] <= current_pos[2] <= bounds[5]):
                    break
                
                vx, vy, vz = v_func(current_pos[0], current_pos[1], current_pos[2])
                v_norm = math.sqrt(vx**2 + vy**2 + vz**2)
                
                if v_norm < 1e-6:
                    break
                
                # Euler integration along vector field
                current_pos[0] += step_size * vx / v_norm
                current_pos[1] += step_size * vy / v_norm
                current_pos[2] += step_size * vz / v_norm
                path.append(tuple(current_pos))
            
            separatrices.append(path)
            
    return separatrices
```

**Parameters:**
*   **Integration Step Size:** Adaptive step sizes are recommended due to high gradients and discontinuities near critical points [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Numerical Integration Accuracy:** Precise streamlines connecting critical points are difficult to compute because critical points usually exist in regions with high gradients and discontinuity, where most numerical methods fail to produce accurate results [S1, unofficial]. High-order adaptive numerical integration schemes are required for accurate trajectory detection [S4, unofficial].
*   **Incompressible Flow:** Sources and sinks are impossible in incompressible flow; only saddles and centers/foci are expected [S2, unofficial].
*   **Incomplete Topology:** Flow topology based on critical point theory does not necessarily exhaust interesting flow phenomena; scientists may want to know flow directions in regions surrounding objects where no critical points exist [S1, unofficial].

## Subtopics

### [Tensor Field Topological Segmentation](22300-tensor-field-topological-segmentation.md)
Tensor Field Topological Segmentation decomposes a 2D symmetric second-order tensor field domain into cells based on its topological skeleton, formed by separatrices and degenerate points, followed by adaptive refinement based on eigenvalue similarity. It differs from standard vector field topology by handling the ambiguity of eigenvector directions at degenerate points, where every vector is an eigenvector, allowing trajectories to cross, and builds on [Vector Topology Analysis](7694-vector-topology-analysis.md) to handle orthogonal eigenvector fields inherent in symmetric tensors.

### Separation and attachment line extraction
Separation and attachment line extraction identifies locations on field boundaries where flow separates from or attaches to the boundary, serving as starting points for separatrix integration [S4, unofficial]. It projects the flow field onto the tessellated boundary mesh of the data set, computes the Jacobian $J$ of the projected flow field $v$ on the boundary $\partial \Omega$, and approximates the lines by segments created from intersections of these lines with edges of boundary mesh elements [S4, unofficial]. The positions $p$ are defined where the projected flow direction $v(p)|_{\partial \Omega}$ is orthogonal to the major or minor eigenvector $e_{\max,\min}(J(p)|_{\partial \Omega})$:
$$
v(p)|_{\partial \Omega} \cdot e_{\max,\min} ( J(p)|_{\partial \Omega} ) = 0
$$
Lines are only approximated by segments; accuracy depends on boundary mesh tessellation density and projection fidelity [S4, unofficial].

### Vortex Detection
Vortex Detection methods identify and extract vortex structures (rotational structures of fluid) from complex flow fields [S3, unofficial]. Common criteria include the Q-criterion and Lambda2 criterion [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. Tracing separatrices is $O(L)$ where $L$ is the streamline length [G].
*   **Memory Complexity:** $O(N)$ to store the vector field and $O(C)$ for critical points, where $C$ is the number of critical points [G]. Skeleton storage is proportional to the number of separatrices [G].
*   **Strengths:** Effective in capturing global features of a flow field [S1, unofficial]. Provides a compact representation of the flow structure [G].
*   **Limitations:** Precise streamlines are difficult to compute due to high gradients near critical points [S1, unofficial]. Does not capture flow features in regions without critical points [S1, unofficial].
*   **When to use:** When the goal is to understand the global structure and singularities of a flow field [G].
*   **When not to use:** When detailed flow paths in regions without critical points are needed, or when high-precision trajectory integration is required without adaptive methods [S1, unofficial][G].

## Background
The technique was proposed by Helman and Hesselink [29] to analyze vector field topology based on critical point classification, widely used to analyze solution trajectories of ordinary differential equations [S1, unofficial]. It has been extended to curved surfaces and implemented on GPUs [S2, unofficial]. The method is part of the broader category of topological techniques for flow visualization [S1, unofficial].

## Sources
[S1] Flow Visualization Techniques for CDF using Volume Rendering, https://www.osti.gov/servlets/purl/790542, fetched 2026-10-26 (unofficial)
[S2] Progress in Scientific Visualization, https://digital.library.unt.edu/ark:/67531/metadc874140/?q=vector field volume rendering, fetched 2026-10-28 (unofficial)
[S3] 第9 章：科学可视化, http://simingchen.me/smart-textbook/ch9/index.html, fetched 2026-10-30 (unofficial)
[S4] Multi-Field Visualization, https://kluedo.ub.rptu.de/files/2291/_diss.pdf, fetched 2026-10-27 (unofficial)
