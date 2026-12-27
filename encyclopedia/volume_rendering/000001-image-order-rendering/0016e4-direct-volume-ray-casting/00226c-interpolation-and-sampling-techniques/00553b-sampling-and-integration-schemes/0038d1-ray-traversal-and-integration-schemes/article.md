# Ray Traversal and Integration Schemes

Also called: Volume Integration with Barycentric Interpolation

## Overview
This method solves the volume rendering integral for unstructured volumetric primitives by traversing a visibility buffer (VSBUFFER) to determine ray-primitive intersections and integrating emission and absorption using barycentric interpolation [S1]. It sets itself apart from grid-based ray marching by operating directly on geometric primitives (polyhedra) and from Monte Carlo methods by using deterministic quadrature (trapezoidal rule) with explicit geometric intersection handling [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A VSBUFFER containing primitive IDs for each pixel/scanline, ray origin $\vec{S}$ and direction $\vec{D}$, a set of volumetric primitives (e.g., tetrahedra or triangles) defined by vertices with associated material properties (source $q$, absorption $\alpha$), and a step size $h$ [S1].
*   **Output:** Pixel color $C$ and final transmittance $T$ computed via the volume rendering integral.

**Data Structures:**
*   **VSBUFFER:** A 1D or 2D array mapping pixel coordinates to primitive IDs [S1].
*   **Primitive:** Defined by vertices $\vec{U}, \vec{V}, \vec{W}$ (triangles) or $\vec{U}, \vec{V}, \vec{W}, \vec{Q}$ (tetrahedra), each storing scalar material values [S1].
*   **Barycentric Coordinates:** $(u, v, w)$ for triangles, $(u, v, w, q)$ for tetrahedra, satisfying $\sum c_i = 1$ [S1].

**Steps:**

1.  **VSBUFFER Traversal:**
    Traverse the VSBUFFER along the pixel column corresponding to the ray [S1]. Identify the sequence of primitive IDs hit by the ray [S1]. If a different ID is identified, the current primitive traversal ends [S1].

2.  **Face Classification & Entry/Exit Calculation:**
    For the identified primitive, determine its front and back faces relative to the viewing direction by testing the scalar product $\vec{N} \cdot \vec{D}$ between the face normal $\vec{N}$ and the viewing direction $\vec{D}$ [S1].
    *   **Entry Point:** The furthermost intersection point to the viewpoint among all front faces [S1].
    *   **Exit Point:** The closest intersection point among all back faces [S1].
    *   Compute intersections by clipping the ray against each face [S1]. The intersection point $\vec{P}$ satisfies $\vec{N} \cdot (\vec{S} + t\vec{D} - \vec{T}) = 0$, where $\vec{T}$ is an arbitrary vertex of the triangle [S1].

3.  **Barycentric Coordinate Solving:**
    Express the intersection point $\vec{P}$ in barycentric coordinates relative to the triangle vertices $\vec{U}, \vec{V}, \vec{W}$:
    $$ P(u, v, w) = u\vec{U} + v\vec{V} + w\vec{W} $$
    subject to $u + v + w = 1$ and $0 \leq u, v, w \leq 1$ [S1].
    
    Solve the linear system:
    $$ \begin{bmatrix} U_x & V_x & W_x \\ U_y & V_y & W_y \\ U_z & V_z & W_z \\ 1 & 1 & 1 \end{bmatrix} \cdot \begin{bmatrix} u \\ v \\ w \end{bmatrix} = \begin{bmatrix} P_x \\ P_y \\ P_z \\ 1 \end{bmatrix} $$
    
    To ensure $\det(\vec{U}\vec{V}\vec{W}) \neq 0$, translate $\vec{P}$ and the triangle vertices along a fourth vertex $\vec{Q}$ not in the triangle plane (e.g., the unused vertex for tetrahedra) [S1]. Since the system is over-determined, replace the last row of the matrix with the row contributing the least information (determined by the maximum component of the face normal) and solve the resulting $3 \times 3$ system [S1].

4.  **Rounding Error Handling:**
    Check if $0 \leq u, v, w \leq 1$. If coordinates are outside this range, shift the point inside the triangle by adjusting the out-of-bounds coordinate [S1].

5.  **Integration (Tetrahedra Example):**
    For tetrahedra, use barycentric coordinates of four vertices ($u+v+w+q=1$) where $f = u\vec{U} + v\vec{V} + w\vec{W} + q\vec{Q}$ [S1].
    *   Assume linear range of material values within each cell [S1].
    *   Interpolate between entry and exit points with arbitrary step size [S1].
    *   Integrate using a trapezoidal rule accounting for attenuation effects [S1].
    
    The volume rendering integral is:
    $$ I = \int_{t_0}^{t_1} q(t) e^{-\int_{t_0}^t \alpha(s) ds} dt $$
    where $q(t)$ is the volume source term and $\alpha(s)$ is the absorption [S1].

**Parameters:**
*   **Step Size:** Arbitrary, but smaller steps improve accuracy for non-linear material variations [S1].
*   **Integration Rule:** Trapezoidal rule is standard; higher-order methods can be applied [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** Rounding errors in barycentric coordinates are handled by clamping/adjusting coordinates [S1].
*   **Degenerate Input:** If the determinant is near zero, the translation step ensures numerical stability by guaranteeing a non-singular system [S1].
*   **Boundary:** The method assumes the ray actually intersects the primitive (verified by VSBUFFER ID) [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def solve_3x3(A, b):
    """Solves A * x = b for a 3x3 matrix A and vector b using Cramer's rule."""
    det = (A[0][0] * (A[1][1]*A[2][2] - A[1][2]*A[2][1]) -
           A[0][1] * (A[1][0]*A[2][2] - A[1][2]*A[2][0]) +
           A[0][2] * (A[1][0]*A[2][1] - A[1][1]*A[2][0]))
    if abs(det) < 1e-9: return None
    inv_det = 1.0 / det
    x = [0.0, 0.0, 0.0]
    for i in range(3):
        # Replace column i with b to compute det_i
        A_col = [A[r][i] for r in range(3)]
        for r in range(3): A[r][i] = b[r]
        det_i = (A[0][0] * (A[1][1]*A[2][2] - A[1][2]*A[2][1]) -
                 A[0][1] * (A[1][0]*A[2][2] - A[1][2]*A[2][0]) +
                 A[0][2] * (A[1][0]*A[2][1] - A[1][1]*A[2][0]))
        x[i] = det_i * inv_det
        # Restore column
        for r in range(3): A[r][i] = A_col[r]
    return x

def compute_barycentric(P, U, V, W, Q=None):
    """Computes barycentric coordinates (u, v, w) for point P relative to triangle U, V, W."""
    # Translate to avoid singular determinant if Q is provided
    if Q is not None:
        P_t = [P[i] - Q[i] for i in range(3)]
        U_t = [U[i] - Q[i] for i in range(3)]
        V_t = [V[i] - Q[i] for i in range(3)]
        W_t = [W[i] - Q[i] for i in range(3)]
    else:
        P_t, U_t, V_t, W_t = P, U, V, W
        
    # Form 4x3 matrix rows
    rows = [
        [U_t[0], V_t[0], W_t[0]],
        [U_t[1], V_t[1], W_t[1]],
        [U_t[2], V_t[2], W_t[2]],
        [1.0, 1.0, 1.0]
    ]
    # Determine normal to find row with least info
    N = [
        (V[1]-U[1])*(W[2]-U[2]) - (V[2]-U[2])*(W[1]-U[1]),
        (V[2]-U[2])*(W[0]-U[0]) - (V[0]-U[0])*(W[2]-U[2]),
        (V[0]-U[0])*(W[1]-U[1]) - (V[1]-U[1])*(W[0]-U[0])
    ]
    max_comp_idx = 0 if abs(N[0]) >= abs(N[1]) and abs(N[0]) >= abs(N[2]) else (1 if abs(N[1]) >= abs(N[2]) else 2)
    # Replace last row with the row contributing the least information
    rows[3] = rows[max_comp_idx]
    
    # Solve 3x3 system using first 3 rows
    A = [rows[0], rows[1], rows[2]]
    b = P_t
    return solve_3x3(A, b)

def clip_ray_to_faces(S, D, faces):
    """Clips ray S+tD against a list of face planes (normal, point). Returns (t_entry, t_exit)."""
    t_min, t_max = -math.inf, math.inf
    for N, T in faces:
        denom = sum(N[i]*D[i] for i in range(3))
        if abs(denom) > 1e-9:
            t = sum(N[i]*(T[i]-S[i]) for i in range(3)) / denom
            if denom > 0: t_max = min(t_max, t)
            else: t_min = max(t_min, t)
        else:
            # Ray parallel to face
            if sum(N[i]*(T[i]-S[i]) for i in range(3)) > 0: return None, None
    if t_min > t_max: return None, None
    return t_min, t_max

def integrate_ray(S, D, vertices, step_size):
    """Integrates volume rendering integral for a ray through a primitive."""
    # 1. Find entry and exit points by clipping against faces
    # faces: list of (normal_vector, vertex_on_face)
    faces = get_primitive_faces(vertices) 
    entry_t, exit_t = clip_ray_to_faces(S, D, faces)
    
    if entry_t is None or exit_t is None or entry_t >= exit_t:
        return [0.0, 0.0, 0.0], 1.0
        
    color = [0.0, 0.0, 0.0]
    transmittance = 1.0
    t = entry_t
    
    while t < exit_t:
        t_next = min(t + step_size, exit_t)
        t_mid = (t + t_next) / 2.0
        P = [S[i] + D[i] * t_mid for i in range(3)]
        
        # 2. Compute barycentric coords
        if len(vertices) == 4:
            # Tetrahedron case: solve for u,v,w,q
            # P = uU + vV + wW + qQ, u+v+w+q=1 => P-Q = u(U-Q) + v(V-Q) + w(W-Q)
            Q = vertices[3]
            coords = compute_barycentric(P, vertices[0], vertices[1], vertices[2], Q)
            if coords is None: break
            u, v, w = coords
            q = 1.0 - u - v - w
            q_val = u*vertices[0].source + v*vertices[1].source + w*vertices[2].source + q*vertices[3].source
            alpha_val = u*vertices[0].abs + v*vertices[1].abs + w*vertices[2].abs + q*vertices[3].abs
        else:
            # Triangle case
            coords = compute_barycentric(P, vertices[0], vertices[1], vertices[2])
            if coords is None: break
            u, v, w = coords
            q_val = u*vertices[0].source + v*vertices[1].source + w*vertices[2].source
            alpha_val = u*vertices[0].abs + v*vertices[1].abs + w*vertices[2].abs
            
        # 3. Trapezoidal integration with attenuation
        dt = t_next - t
        transmittance *= math.exp(-alpha_val * dt)
        color = [color[i] + q_val * transmittance * dt for i in range(3)]
        
        t = t_next
    return color, transmittance
```

## Subtopics

### [Ray Marching and Discretization](2788-ray-marching-and-discretization.md)
Ray marching and discretization is the fundamental iterative algorithm for solving the volume rendering equation in image-order rendering. It approximates the continuous integral of light emission and attenuation along a ray by sampling the volume at discrete intervals and compositing the results using front-to-back alpha blending. Unlike methods that rely on explicit geometric primitives or acceleration structures for sparse data, this approach uniformly or adaptively steps through the volume domain, making it the core engine for direct volume ray casting, Neural Radiance Fields (NeRF), and Signed Distance Function (SDF) rendering. It sets itself apart from [Discrete Ray Tracing](3020-discrete-ray-tracing.md) by not requiring voxel connectivity traversal and from [Monte Carlo Path Tracing](4980-monte-carlo-path-tracing-for-volume-rendering.md) by using deterministic quadrature rather than stochastic sampling.

### [Image-order Rendering Loop](2938-image-order-rendering-loop.md)
The image-order rendering loop generates an image by iterating over each pixel on the viewing screen, casting a ray from the viewer's perspective through that pixel into the volume dataset, and accumulating the optical properties of the data along the ray's path. Unlike object-order methods (such as rasterization) which process geometry primitives first, this approach is described as more "CPU-like" but offers correct perspective projection, single-pass ray casting, and full 32-bit compositing precision. It serves as the foundational control structure for direct volume ray casting, distinguishing itself from sibling methods like [Ray Marching and Discretization](2788-ray-marching-and-discretization.md) by explicitly managing the pixel-centric iteration and ray generation logic, and from [Monte Carlo Path Tracing for Volume Rendering](4980-monte-carlo-path-tracing-for-volume-rendering.md) by typically using deterministic integration along lines of sight rather than stochastic sampling.

### [Front-to-Back Volume Ray Casting with HSV Shading and SOS/Attenuation/Reflection Filtering](4324-front-to-back-volume-ray-casting-with-hsv-shading-and-sos-at.md)
This method is a direct volume rendering technique that casts rays from the camera through each pixel into a 3D volume, samples voxel values along the ray, and composites the result using front-to-back alpha blending. It distinguishes itself from standard ray casting by applying filtering based on Scalar Output Scalar (SOS), Attenuation, and Reflection values, converting volume data to RGB using HSV color space, and using a fixed-step traversal with early termination.

### [LOS-integration for visualization](4807-los-integration-for-visualization.md)
Line-of-Sight (LOS) integration for visualization computes scalar physical quantities (electron column density, integrated emissivity, or emission-weighted temperature) by integrating sampled fields along camera rays. It differs from standard volume ray casting by decoupling the integration of specific scalar artifacts from the final color compositing, often reusing the sampling path and lookup tables (LUT) of a primary neural rendering pass. It is specifically designed to handle the physical unit conversions and radial masking required for solar corona visualization, avoiding artifacts from chromospheric base padding.

### [Monte Carlo Path Tracing for Volume Rendering](4980-monte-carlo-path-tracing-for-volume-rendering.md)
Monte Carlo Path Tracing (MC VPT) is a physically based rendering method that solves the Radiative Transfer Equation (RTE) for volume rendering by simulating light transport, including absorption, scattering, and emission. It provides a unified Direct Volume Rendering (DVR) framework that renders volumetric data using progressive stochastic estimation, achieving photo-realism without relying on pre-computed quantities or additional volumes. Unlike traditional ray marching which becomes prohibitively slow for shadow calculations, MC VPT uses unbiased techniques like Woodcock tracking to handle multiple scattering and complex lighting efficiently.

### [Ray Traversal Schemes](6890-ray-traversal-schemes.md)
Ray Traversal Schemes define how sample values (color and opacity) collected along a viewing ray are aggregated to produce a single pixel value. They solve the problem of mapping 3D volumetric data to a 2D image by determining the final pixel color and properties through accumulation, maximization, averaging, or selection. Unlike [Ray Marching and Discretization](2788-ray-marching-and-discretization.md), which focuses on the spatial step size and interpolation, or [Monte Carlo Path Tracing for Volume Rendering](4980-monte-carlo-path-tracing-for-volume-rendering.md), which stochastically samples light transport, Ray Traversal Schemes provide deterministic aggregation strategies for the compositing phase. They are distinct from [Pixel Intensity Evaluation with Scene Aggregates](10890-pixel-intensity-evaluation-with-scene-aggregates.md) by explicitly traversing the voxel grid along viewing rays rather than using precomputed visibility functions.

### [Ray Casting and Compositing Loop](9826-ray-casting-and-compositing-loop.md)
Ray casting and compositing is a core direct volume rendering technique where parallel or perspective rays traverse a volume, sampling scalar values at intervals and accumulating color and opacity via front-to-back or back-to-front integration to mimic light attenuation. Unlike [IsoSurface Ray Marching](2788-ray-marching-and-discretization.md) which detects zero crossings and computes normals, this method uses direct scalar-to-color mapping without explicit surface extraction.

### [Ray Casting with Ray Subdividing](11392-ray-casting-with-ray-subdividing.md)
Ray Casting with Ray Subdividing is a direct volume rendering technique for perspective projection that addresses the nonuniform sampling rate and undersampling inherent in ray divergence. As perspective rays diverge from the eye, sampling density decreases with distance, causing severe aliasing and the erroneous omission of small objects. The method splits rays in more distant volume slices to maintain a proper sampling rate, serving as the raycasting equivalent to Elliptical Weighted Average (EWA) splatting or kernel stretching. It avoids the computational waste and near-field blurring of naive uniform oversampling by ensuring the entire volume is sampled within user-specified limits.

### [Cone Casting with Inscribed Sphere Sampling](11501-cone-casting-with-inscribed-sphere-sampling.md)
Cone Casting with Inscribed Sphere Sampling is a volume rendering technique that formulates a pixel as a disc on the image plane and emits a cone from the camera's projection center to sample 3D features, thereby avoiding the aliasing artifacts inherent in distance-agnostic ray casting. Unlike standard ray casting which treats a pixel as an infinitesimal line, this method samples the cone using a set of spheres inscribed within it, allowing for adaptive, area-aware sampling that handles thin structures and multi-scale synthesis more effectively than point-based or Gaussian-based cone sampling. It sets itself apart from its sibling [Cone Discrete Sampling](23305-cone-discrete-sampling.md) by relying on geometric inscribed spheres rather than explicit frustum discretization, and from [Local Implicit Ray Function (LIRF) Rendering](19676-local-implicit-ray-function-lirf-rendering.md) by using discrete sphere sampling rather than a continuous implicit function over the frustum volume.

### [Raycasting Phase](16581-raycasting-phase.md)
The Raycasting Phase integrates optical properties along rays to produce pixel colors in image-order volume rendering. It is distinguished from sibling methods by its specific implementation as a two-pass OpenGL-based technique that uses back-face depth buffering to determine ray entry points and step vectors, avoiding explicit ray-triangle intersection tests for the volume bounds.

#### Adaptive Segment Length
A strategy to optimize speed while reducing artifacts by varying segment length based on contribution to ray color [S2, unofficial]. Smaller segments are used when the contribution to the ray color is large, and longer segments when the contribution is low [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Depends on the number of primitives intersected by the ray and the number of integration steps per primitive [G].
*   For unstructured grids, this can be higher than grid-based methods due to the cost of barycentric coordinate solving and face classification [G].
*   **Memory Complexity:** Requires storage for the VSBUFFER and primitive geometry [S1].
*   **Strengths:** Handles unstructured meshes naturally; high accuracy with barycentric interpolation; explicit handling of geometric boundaries [G].
*   **Limitations:** Computationally expensive for complex primitives; requires efficient spatial acceleration structures (like the tree mentioned in [S1]) to find intersected primitives; sensitive to numerical precision in barycentric coordinate calculation [S1].
*   **When to use:** When rendering unstructured volumetric data (e.g., finite element meshes) where grid-based methods are not applicable [G].
*   **When not to use:** For large, regular grid data where simpler ray marching is more efficient [G].

## Background
Originating from the work on the VSBUFFER (Visibility Buffer) for unstructured volume rendering, this method was developed to efficiently integrate volume effects like emission and absorption within voluminous primitives [S1]. It addresses the problem of determining ray-primitive intersections and integrating material properties defined at vertices using barycentric coordinates [S1]. The approach was implemented using OpenGL and relies on a tree structure over primitives to efficiently determine cells intersecting a scanline [S1].

## Sources
[S1] The VSBUFFER: Visibility Ordering of Unstructured Volume ..., https://www.cs.cit.tum.de/fileadmin/w00cfj/cg/Research/Publications/1997/vis97.pdf, fetched 2026-10-29
[S2] Common Artifacts in Volume Rendering, https://doi.org/10.48550/arxiv.2109.13704, fetched 2026-10-26 (unofficial)
