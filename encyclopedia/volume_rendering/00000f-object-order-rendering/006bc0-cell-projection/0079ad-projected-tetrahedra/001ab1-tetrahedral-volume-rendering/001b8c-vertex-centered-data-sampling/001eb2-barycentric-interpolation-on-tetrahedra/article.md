# Barycentric Interpolation on Tetrahedra

Also called: 3D Barycentric Coordinates Interpolation, Barycentric Feature Interpolation, Barycentric Interpolation in Tetrahedra, Linear Feature Interpolation, Piecewise Linear Interpolation (Tetrahedral)

## Overview
Barycentric interpolation on tetrahedra reconstructs a scalar or feature value at an arbitrary point $p$ inside a tetrahedron by computing a weighted sum of the values at the tetrahedron's four vertices, where the weights are the barycentric coordinates of $p$ [S1, unofficial][S2, S3]. It extends 2D barycentric interpolation to 3D by relating four tetrahedral subvolumes to the total volume [S1, unofficial]. Unlike [Barycentric Interpolation on Triangles](5671-barycentric-interpolation-on-triangles.md) which operates on surfaces, this method provides $C^0$ continuous linear interpolation within a volumetric element, distinguishing it from higher-order methods like [Clough–Tocher Bézier Patch Interpolation](9134-clough-tocher-b-zier-patch-interpolation.md) which guarantee $C^1$ continuity [G]. It serves as the fundamental sampling primitive for [Vertex-centered Data Sampling](1037-vertex-centered-data-sampling.md) in unstructured tetrahedral meshes [S2].

## How it works
**Inputs:**
- Point $p \in \mathbb{R}^3$ (Cartesian coordinates) [S3].
- Tetrahedron defined by four vertices $v_0, v_1, v_2, v_3 \in \mathbb{R}^3$ [S3].
- Feature values $g(v_i) \in \mathbb{R}^d$ (or scalar $f(v_i)$) at each vertex [S3].

**Outputs:**
- Interpolated feature $g(p) \in \mathbb{R}^d$ (or scalar $f(p)$) [S3].
- Boolean indicating if $p$ is inside the tetrahedron [S1, unofficial].

**Data Structures:**
- Vertices: Array of 4 vectors, each 3 floats.
- Features: Array of 4 vectors, each $d$ floats.
- Matrix $C$: $3 \times 3$ matrix where column $j$ is $v_{j+1} - v_0$ for $j=0,1,2$ [S3].
- Matrix $G$: $d \times 3$ matrix where column $j$ is $g(v_{j+1}) - g(v_0)$ for $j=0,1,2$ [S3].

**Steps:**

1. **Check containment:** Compute barycentric coordinates. If any coordinate is negative or the sum of the last three exceeds 1, the point is outside [S1, unofficial].
2. **Compute Barycentric Coordinates:**
   There are two equivalent methods to compute the coordinates $w_0, w_1, w_2, w_3$ (where $\sum w_i = 1$) [S1, unofficial][S3].

   *Method A: Volume Ratios (Geometric)*
   Compute the signed volume of the tetrahedron $V$ and the sub-volumes $V_i$ formed by $p$ and the face opposite to vertex $v_i$ [S4].
   $$ V = \frac{1}{6} |(v_1 - v_0) \times (v_2 - v_0) \cdot (v_3 - v_0)| $$
   $$ V_0 = \frac{1}{6} |(v_1 - p) \times (v_2 - p) \cdot (v_3 - p)| $$
   $$ V_1 = \frac{1}{6} |(v_2 - p) \times (v_3 - p) \cdot (v_0 - p)| $$
   $$ V_2 = \frac{1}{6} |(v_3 - p) \times (v_0 - p) \cdot (v_1 - p)| $$
   $$ V_3 = \frac{1}{6} |(v_0 - p) \times (v_1 - p) \cdot (v_2 - p)| $$
   The weights are $\alpha_i = V_i / V$ [S4]. Alternatively, using the notation from [S1, unofficial] with vertices $a,b,c,d$ and point $q$:
   $$ \beta = \frac{V_{qacd}}{V}, \quad \gamma = \frac{V_{qabd}}{V}, \quad \delta = \frac{V_{qabc}}{V} $$
   The weight for $V_{qbcd}$ (vertex $a$) is $1 - \beta - \gamma - \delta$ [S1, unofficial].

   *Method B: Linear Algebra (Algebraic)*
   Solve for $w_1, w_2, w_3$ using the inverse of the edge matrix $C$:
   $$ \begin{bmatrix} w_1 \\ w_2 \\ w_3 \end{bmatrix} = C^{-1} (p - v_0) $$
   where $C = [v_1 - v_0, v_2 - v_0, v_3 - v_0]$ [S3].
   Then $w_0 = 1 - (w_1 + w_2 + w_3)$ [S3].

3. **Interpolate:**
   Compute the weighted sum:
   $$ g(p) = w_0 g(v_0) + w_1 g(v_1) + w_2 g(v_2) + w_3 g(v_3) $$
   Substituting $w_0$:
   $$ g(p) = g(v_0) + (g(v_1) - g(v_0))w_1 + (g(v_2) - g(v_0))w_2 + (g(v_3) - g(v_0))w_3 $$
   This can be expressed as an affine transformation $g(p) = A p + b$ where $A = G C^{-1}$ and $b = g(v_0) - G C^{-1} v_0$ [S3].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def barycentric_interpolation_tet(p, vertices, features):
    """
    Interpolate features at point p inside a tetrahedron.
    
    Args:
        p: np.array, shape (3,), Cartesian coordinates of the query point.
        vertices: np.array, shape (4, 3), vertices [v0, v1, v2, v3].
        features: np.array, shape (4, d), feature vectors at vertices.
        
    Returns:
        interpolated_feature: np.array, shape (d,)
        is_inside: bool
    """
    v0, v1, v2, v3 = vertices
    
    # Compute edge vectors for matrix C
    # C = [v1-v0, v2-v0, v3-v0]
    C = np.column_stack((v1 - v0, v2 - v0, v3 - v0))
    
    # Check for degenerate tetrahedron (singular C)
    if np.abs(np.linalg.det(C)) < 1e-10:
        raise ValueError("Tetrahedron is degenerate (coplanar vertices).")
        
    # Compute inverse of C
    C_inv = np.linalg.inv(C)
    
    # Compute barycentric coordinates w1, w2, w3
    # [w1, w2, w3]^T = C^-1 * (p - v0)
    diff = p - v0
    w123 = C_inv @ diff
    w1, w2, w3 = w123
    
    # Compute w0
    w0 = 1.0 - (w1 + w2 + w3)
    
    # Check if point is inside
    # Inside if w0 > 0, w1 > 0, w2 > 0, w3 > 0
    # Equivalently: w1>0, w2>0, w3>0, and w1+w2+w3 < 1
    is_inside = (w1 > 0) and (w2 > 0) and (w3 > 0) and (w1 + w2 + w3 < 1)
    
    if not is_inside:
        # Return None or handle outside case as per application requirements
        return None, False

    # Interpolate features
    # g(p) = w0*g(v0) + w1*g(v1) + w2*g(v2) + w3*g(v3)
    interpolated_feature = (w0 * features[0] + 
                            w1 * features[1] + 
                            w2 * features[2] + 
                            w3 * features[3])
                            
    return interpolated_feature, True

def barycentric_interpolation_tet_affine(p, vertices, features):
    """
    Optimized interpolation using precomputed affine matrix A and bias b.
    Assumes C_inv and features are preprocessed into A and b.
    """
    # This function assumes A and b are passed or computed externally
    # A = G @ C_inv
    # b = features[0] - A @ v0
    # g(p) = A @ p + b
    pass
```

**Parameters:**
- Tolerance for singularity check: Not given in the sources. [G] A value of $10^{-10}$ is typical for double precision.
- Precision: Standard floating point (float32/float64). [G] Float32 may suffer from precision issues near tetrahedron boundaries.

**Edge Cases and Pitfalls:**
- **Degeneracy:** Matrix $C$ is only invertible if the four vertices are not coplanar and no three vertices are collinear. If degenerate, barycentric coordinate computation fails [S3].
- **Boundary Conditions:** The method provides $C^0$ continuity [G]. Discontinuities occur at tetrahedron boundaries if adjacent tetrahedra do not share identical vertex values [G].
- **Orientation:** The sign of the volume depends on the winding order of vertices. Consistent winding is required for correct signed volumes in Method A [S4].

## Subtopics

### [Barycentric Interpolation on Triangles](5671-barycentric-interpolation-on-triangles.md)
Barycentric interpolation on triangles computes vertex attributes (normals, colors, UVs) at a ray-mesh intersection point using barycentric coordinates derived from the hit. It provides $C^0$ continuous linear interpolation across the triangle surface, distinguishing it from higher-order methods like [Clough–Tocher Bézier Patch Interpolation](9134-clough-tocher-b-zier-patch-interpolation.md) which guarantee $C^1$ continuity [G].

### SDF Aggregation via Barycentric Interpolation
Aggregates new point positions and their SDF values into the existing SDF field using barycentric interpolation within tetrahedra [S5, unofficial]. It clones SDF values for non-neighbor points, computes barycentric coordinates for updated points inside tetrahedra, and updates SDF at mask positions using `barycentric_coords[mask] dot sdf[tets[inside_tets[mask]]]` [S5, unofficial]. Optional feature interpolation follows the same pattern [S5, unofficial]. Non-neighbor points are zeroed out [S5, unofficial].

### Input Preconditioning for Tetrahedral Encoder
A global affine transformation $y = A^* x + t$ applied to input coordinates before encoding, designed to mitigate geometric anisotropy introduced by tetrahedral barycentric interpolation [S3]. The encoder-induced local metric $M_T = C_T^{-1} C_T^{-1}$ measures sensitivity of barycentric coordinates to input displacement [S3]. Without preconditioning, the encoder attenuates motion along the body diagonal $[1,1,1]$ and amplifies transverse directions by $\sqrt{7}$ on average, causing directional bias [S3]. The cube-averaged metric is $M = \frac{1}{3} \begin{bmatrix} 5 & -2 & -2 \\ -2 & 5 & -2 \\ -2 & -2 & 5 \end{bmatrix}$ [S3].

### Levelwise Feature Concatenation
Concatenates barycentrically interpolated feature vectors from multiple resolution levels $\ell = 0$ to $L-1$ into a single feature vector $z(x) = \bigoplus_{\ell=0}^{L-1} g^{(\ell)}(x)$ [S3]. In a region where feature selection is fixed, $z(x)$ remains an affine transformation of the input $x$ [S3].

### Barycentric Feature Interpolation for Neural Textures
A sampling technique for neural proxy volume rendering that maps Cartesian coordinates to Barycentric coordinates to sample features from a neural texture, using local information instead of global scene coordinates [S6, unofficial]. It decomposes proxy prisms into three tetrahedra [S6, unofficial]. For a Cartesian point $x$ and tetrahedron $\tau$ with vertices $ABCD$, volumes $V_A, V_B, V_C, V_D$ and total volume $V_{ABCD}$ are computed to derive barycentric weights $\phi_A, \phi_B, \phi_C, \phi_D$ [S6, unofficial]. The UV coordinate is interpolated as $u = \phi_A u_A + \phi_B u_B + \phi_C u_C + \phi_D u_D$ [S6, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ per tetrahedron [G]. Requires matrix inversion (or solving a linear system) for $C$, which is constant size ($3 \times 3$).
- **Memory Complexity:** $O(1)$ auxiliary memory per tetrahedron [G].
- **Performance:** Efficient for unstructured grids where regular trilinear interpolation is not applicable [S2].
- **Strengths:** Exact linear interpolation within arbitrary tetrahedra; supports feature vectors of any dimension $d$ [S3].
- **Limitations:** $C^0$ continuity only; sensitive to tetrahedron quality (degenerate elements cause numerical instability) [S3].
- **When to use:** Unstructured tetrahedral meshes, neural implicit representations using tetrahedral grids (e.g., TetraSDF) [S3], neural proxy rendering [S6, unofficial].
- **When not to use:** Structured grids (use trilinear), requirements for $C^1$ continuity (use higher-order patches) [G].

## Background
Barycentric interpolation on tetrahedra extends the well-known 2D barycentric coordinates to 3D by relating four tetrahedral subvolumes [S1, unofficial]. It is a standard technique for piecewise linear interpolation on unstructured data sets partitioned into tetrahedral meshes [S2]. The affine property of this interpolation (that $g(x)$ is an affine transformation of $x$ within a tetrahedron) is utilized in multi-resolution tetrahedral networks like TetraSDF to enable analytic isosurface extraction and mitigate geometric anisotropy [S3]. It is also used in neural proxy volume rendering to map Cartesian coordinates to texture spaces [S6, unofficial].

## Sources
[S1] Interactive volume ray tracing, https://doi.org/10.22028/d291-25931, fetched 2026-10-26 (unofficial)
[S2] Interactive Volume Rendering with Ray Tracing, https://doi.org/10.2312/egst.20061055, fetched 2026-10-24
[S3] TetraSDF: Analytic Isosurface Extraction with Multi-resolution Tetrahedral Grid, https://arxiv.org/abs/2511.16273v4, fetched 2026-10-26
[S4] Neural Harmonic Textures for High-Quality Primitive Based Neural Reconstruction, https://doi.org/10.1007/978-3-032-37032-7_18, fetched 2026-10-26
[S5] AlexandreBinninger/TetWeave, https://github.com/AlexandreBinninger/TetWeave, fetched 2026-10-27 (unofficial)
[S6] Neural Proxy: Empowering Neural Volume Rendering for Animation, https://doi.org/10.2312/pg.20211384, fetched 2026-10-26 (unofficial)
