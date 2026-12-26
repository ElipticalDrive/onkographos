# Barycentric Interpolation on Tetrahedra

Also called: 3D Barycentric Coordinates Interpolation, Barycentric Feature Interpolation, Barycentric Interpolation in Tetrahedra, Linear Feature Interpolation, Piecewise Linear Interpolation (Tetrahedral)

## Overview
Barycentric interpolation on tetrahedra reconstructs a scalar or vector value at an arbitrary point $p$ inside a tetrahedron by computing a weighted sum of the values at the tetrahedron's four vertices, where the weights are the point's 3D barycentric coordinates [S1, unofficial][S2, S3]. It extends 2D barycentric interpolation (used in triangles) to 3D by relating four tetrahedral subvolumes to the total volume [S1, unofficial]. Unlike [Barycentric Interpolation on Triangles](5671-barycentric-interpolation-on-triangles.md), which operates on 2D surfaces, this method provides $C^0$ continuous linear interpolation within a 3D volumetric element, distinguishing it from higher-order methods like [Clough–Tocher Bézier Patch Interpolation](9134-clough-tocher-b-zier-patch-interpolation.md) which guarantee $C^1$ continuity [G]. It serves as the fundamental sampling primitive for [Vertex-centered Data Sampling](1037-vertex-centered-data-sampling.md) on unstructured tetrahedral meshes [S2].

## How it works
**Inputs:**
- Point $p \in \mathbb{R}^3$ (Cartesian coordinates) [S3].
- Tetrahedron defined by four vertices $v_0, v_1, v_2, v_3 \in \mathbb{R}^3$ [S3].
- Feature vectors (scalar or vector) at vertices: $f(v_0), f(v_1), f(v_2), f(v_3) \in \mathbb{R}^d$ (where $d=1$ for scalars, $d>1$ for vectors/tensors) [S3].

**Outputs:**
- Interpolated feature vector $f(p) \in \mathbb{R}^d$ [S3].
- Boolean indicating if $p$ is inside the tetrahedron [S1, unofficial].

**Data Structures:**
- Vertices: Array of 4 vectors, each size 3.
- Features: Array of 4 vectors, each size $d$.
- Matrix $C \in \mathbb{R}^{3 \times 3}$: Edge vectors from $v_0$ [S3].
- Matrix $G \in \mathbb{R}^{d \times 3}$: Feature differences from $v_0$ [S3].

**Steps:**

1. **Compute barycentric coordinates:**
   Define the matrix $C$ using edge vectors from vertex $v_0$:
   $$ C = \begin{bmatrix} | & | & | \\ v_1 - v_0 & v_2 - v_0 & v_3 - v_0 \\ | & | & | \end{bmatrix} \in \mathbb{R}^{3 \times 3} $$
   [S3]. Solve for $w = [w_1, w_2, w_3]^T$:
   $$ w = C^{-1} (p - v_0) $$
   [S3]. This requires $C$ to be invertible, which holds if the four vertices are not coplanar and no three are collinear [S3].

2. **Check containment:**
   The point $p$ is inside the tetrahedron if and only if:
   $$ w_1 > 0, \quad w_2 > 0, \quad w_3 > 0, \quad \text{and} \quad w_1 + w_2 + w_3 < 1 $$
   [S1, unofficial][S3]. The fourth coordinate is $w_0 = 1 - (w_1 + w_2 + w_3)$ [S3].

3. **Interpolate features:**
   Compute the interpolated feature $f(p)$ using the weights [S3]. Two equivalent formulations exist:
   
   *Formulation A (Weighted Sum):*
   $$ f(p) = w_0 f(v_0) + w_1 f(v_1) + w_2 f(v_2) + w_3 f(v_3) $$
   where $w_0 = 1 - w_1 - w_2 - w_3$ [S3].
   
   *Formulation B (Affine Transformation):*
   Define $G \in \mathbb{R}^{d \times 3}$ as:
   $$ G = \begin{bmatrix} | & | & | \\ f(v_1) - f(v_0) & f(v_2) - f(v_0) & f(v_3) - f(v_0) \\ | & | & | \end{bmatrix} $$
   [S3]. Then:
   $$ f(p) = f(v_0) + G w $$
   [S3]. This shows that barycentric interpolation is an affine transformation of the input $p$ within the tetrahedron [S3].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def barycentric_interpolation_tetrahedron(p, vertices, features):
    """
    Interpolate features at point p inside a tetrahedron.
    
    Args:
        p: numpy array, shape (3,), Cartesian coordinate of the query point.
        vertices: numpy array, shape (4, 3), vertices [v0, v1, v2, v3].
        features: numpy array, shape (4, d), feature vectors at vertices.
        
    Returns:
        f_p: numpy array, shape (d,), interpolated feature vector.
        inside: bool, True if p is strictly inside the tetrahedron.
    """
    v0 = vertices[0]
    v1 = vertices[1]
    v2 = vertices[2]
    v3 = vertices[3]
    
    # Step 1: Compute edge vectors matrix C
    # C = [v1-v0, v2-v0, v3-v0]
    C = np.column_stack((v1 - v0, v2 - v0, v3 - v0))
    
    # Step 2: Solve for barycentric coordinates w1, w2, w3
    # w = C^{-1} * (p - v0)
    diff = p - v0
    try:
        w = np.linalg.solve(C, diff)
    except np.linalg.LinAlgError:
        # Degenerate tetrahedron (coplanar vertices)
        return None, False
        
    w1, w2, w3 = w
    
    # Step 3: Check containment
    # Inside if w1 > 0, w2 > 0, w3 > 0, and w1 + w2 + w3 < 1
    # Note: w0 = 1 - (w1 + w2 + w3). Condition w0 > 0 is equivalent to sum < 1.
    inside = (w1 > 0) and (w2 > 0) and (w3 > 0) and (w1 + w2 + w3 < 1)
    
    if not inside:
        return None, False
        
    w0 = 1.0 - (w1 + w2 + w3)
    
    # Step 4: Interpolate features
    # f(p) = w0*f(v0) + w1*f(v1) + w2*f(v2) + w3*f(v3)
    f_p = (w0 * features[0] + 
           w1 * features[1] + 
           w2 * features[2] + 
           w3 * features[3])
           
    return f_p, inside
```

**Parameters:**
- No tunable parameters. The method is deterministic based on geometry and vertex data [G].

**Edge Cases and Pitfalls:**
- **Degenerate Tetrahedra:** If the four vertices are coplanar or three are collinear, matrix $C$ is singular and cannot be inverted [S3]. Barycentric coordinate computation fails [S3]. Implementers should check the determinant of $C$ or handle the `LinAlgError` [S3].
- **Boundary Conditions:** The condition for being "inside" is strict ($>0$ and $<1$) [S1, unofficial]. Points on the boundary or outside yield invalid coordinates for interpolation within that specific tetrahedron [G]. In volume rendering, this typically means the ray has exited the element or the sample is in an adjacent element [G].
- **Precision:** For very small or large tetrahedra, floating-point precision errors in $C^{-1}$ can lead to slight violations of the barycentric constraints (e.g., $w_0 + w_1 + w_2 + w_3 \neq 1$) [G]. Renormalization is sometimes applied, but standard implementations rely on the linear algebra solution [G].

## Subtopics

### [SDF Aggregation via Barycentric Interpolation](2673-sdf-aggregation-via-barycentric-interpolation.md)
This method aggregates signed distance field (SDF) values and optional feature data from a set of new point positions into an existing SDF field by interpolating within tetrahedra defined by the field's vertices. It solves the problem of mapping scattered or updated point cloud data onto a structured tetrahedral volume representation, ensuring smooth transitions and consistent gradients. It is distinguished from sibling methods by its explicit use of 3D barycentric coordinates to handle volumetric interpolation within tetrahedral cells, rather than projecting onto 2D triangles or using simple nearest-neighbor assignment. Choose this when merging dynamic point cloud data into a static tetrahedral SDF representation [G]. [SDF Aggregation via Barycentric Interpolation](2673-sdf-aggregation-via-barycentric-interpolation.md) [G].

### [Barycentric Interpolation on Triangles](5671-barycentric-interpolation-on-triangles.md)
Barycentric interpolation on triangles computes vertex attributes (normals, colors, UVs) at a ray-mesh intersection point using barycentric coordinates derived from the hit. It provides $C^0$ continuous linear interpolation across the triangle surface, distinguishing it from higher-order methods like [Clough–Tocher Bézier Patch Interpolation](9134-clough-tocher-b-zier-patch-interpolation.md) which guarantee $C^1$ continuity [G]. Choose this for surface rendering of triangle meshes rather than volumetric data [G]. [Barycentric Interpolation on Triangles](5671-barycentric-interpolation-on-triangles.md) [G].

### Input Preconditioning for Tetrahedral Encoder
A global affine transformation $y = A^* x + t$ applied to input coordinates before encoding, designed to mitigate geometric anisotropy introduced by tetrahedral barycentric interpolation [S3]. The encoder-induced local metric $M_T = C_T^{-1} C_T^{-1}$ measures sensitivity of barycentric coordinates to input displacement [S3]. Without preconditioning, the encoder attenuates motion along the body diagonal $[1,1,1]$ and amplifies transverse directions by $\sqrt{7}$ on average, causing directional bias [S3]. The cube-averaged metric $M = \frac{1}{3} \begin{bmatrix} 5 & -2 & -2 \\ -2 & 5 & -2 \\ -2 & -2 & 5 \end{bmatrix}$ is invariant under coordinate axis permutations [S3]. Choose this when using neural networks with tetrahedral encoders to ensure isotropic feature learning [G]. [Input Preconditioning for Tetrahedral Encoder](2673-sdf-aggregation-via-barycentric-interpolation.md#input-preconditioning-for-tetrahedral-encoder) [G].

### Levelwise Feature Concatenation
Concatenates barycentrically interpolated feature vectors from multiple resolution levels $\ell = 0$ to $L-1$ into a single feature vector $z(x)$ [S3]. In a region where feature selection is fixed, $z(x) = \bigoplus_{\ell=0}^{L-1} g^{(\ell)}(x) = [g^{(0)}(x)^T, \dots, g^{(L-1)}(x)^T]^T \in \mathbb{R}^{dL}$ [S3]. This concatenated vector remains an affine transformation of the input $x$ [S3]. Choose this for multi-resolution neural representations where features from different scales are combined [G]. [Levelwise Feature Concatenation](2673-sdf-aggregation-via-barycentric-interpolation.md#levelwise-feature-concatenation) [G].

### Barycentric Feature Interpolation for Neural Textures
A sampling technique for neural proxy volume rendering that maps Cartesian coordinates to Barycentric coordinates to sample features from a neural texture, using local information instead of global scene coordinates [S5, unofficial]. It decomposes proxy prisms into three tetrahedra [S5, unofficial]. For a Cartesian point $x$ and tetrahedron $\tau$ with vertices $ABCD$, volumes $V_A, V_B, V_C, V_D$ are computed to derive barycentric weights $\phi_A, \phi_B, \phi_C, \phi_D$ [S5, unofficial]. The UV coordinate is then interpolated: $u = \phi_A u_A + \phi_B u_B + \phi_C u_C + \phi_D u_D$ [S5, unofficial]. Choose this for rendering neural proxy volumes with texture-mapped appearance [G]. [Barycentric Feature Interpolation for Neural Textures](2673-sdf-aggregation-via-barycentric-interpolation.md#barycentric-feature-interpolation-for-neural-textures) [G].

## Operating characteristics
- **Time Complexity:** $O(1)$ per tetrahedron [G]. The dominant cost is solving a $3 \times 3$ linear system (matrix inversion or solve), which is constant time [G]. Feature interpolation is $O(d)$ where $d$ is the feature dimension [G].
- **Memory Complexity:** $O(1)$ auxiliary memory per tetrahedron [G]. Requires storing the $3 \times 3$ matrix $C$ and $d \times 3$ matrix $G$ if precomputed, or computing them on the fly [G].
- **Measured Performance:** Not given in the sources [G].
- **Scaling:** Linear with the number of tetrahedra traversed by a ray or the number of samples. Efficient for sparse tetrahedral meshes [G].
- **Strengths:** Exact linear interpolation within the element; $C^0$ continuity; simple implementation; affine property allows for analytical derivatives and efficient neural network integration [S3].
- **Limitations:** Only $C^0$ continuous; discontinuities at tetrahedron boundaries; sensitive to tetrahedron quality (degenerate elements fail); anisotropic sensitivity in unpreconditioned neural encoders [S3].
- **When to use:** Unstructured volumetric data rendering, SDF field reconstruction, neural texture sampling on proxy volumes [G].
- **When not to use:** When $C^1$ continuity is required (use [Clough–Tocher Bézier Patch Interpolation](9134-clough-tocher-b-zier-patch-interpolation.md)); when data is structured and trilinear interpolation is sufficient (use [Trilinear Interpolation](1036-trilinear-interpolation.md)) [G].

## Background
Barycentric interpolation on tetrahedra extends the well-known 2D barycentric coordinates to 3D by relating four tetrahedral subvolumes [S1, unofficial]. It is a standard technique for piecewise linear interpolation on unstructured tetrahedral meshes [S2]. The method is foundational for volume rendering on unstructured grids, where it serves as the core sampling primitive for [Vertex-centered Data Sampling](1037-vertex-centered-data-sampling.md) [S2]. Recent applications include neural representations like TetraSDF, which exploit the affine property of barycentric interpolation for multi-resolution grid representations [S3], and neural proxy volume rendering, which uses it to map Cartesian coordinates to texture spaces [S5, unofficial].

## Sources
[S1] Interactive volume ray tracing, https://doi.org/10.22028/d291-25931, fetched 2026-10-26 (unofficial)
[S2] Interactive Volume Rendering with Ray Tracing, https://doi.org/10.2312/egst.20061055, fetched 2026-10-24
[S3] TetraSDF: Analytic Isosurface Extraction with Multi-resolution Tetrahedral Grid, https://arxiv.org/abs/2511.16273v4, fetched 2026-10-26
[S4] Neural Harmonic Textures for High-Quality Primitive Based Neural Reconstruction, https://doi.org/10.1007/978-3-032-37032-7_18, fetched 2026-10-26
[S5] Neural Proxy: Empowering Neural Volume Rendering for Animation, https://doi.org/10.2312/pg.20211384, fetched 2026-10-26 (unofficial)
