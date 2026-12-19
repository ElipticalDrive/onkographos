# Tensor Glyphs

Also called: Ellipsoid Glyphs, Tensor Ellipsoids, Tensor Axes Glyphs, Eigenvalue-based Glyphs

## Overview
Tensor glyphs are point-icon visualization techniques that represent symmetric second-order tensors at specific spatial locations by mapping their eigenvalues and eigenvectors to the geometry and orientation of a base primitive [S2, S3, unofficial]. They solve the limitation of colormaps, which can display at most three distinct metrics or one direction per point, by providing a direct geometric encoding of scalar, vectorial, and tensorial information (eigenvalues/eigenvectors) simultaneously [S1, unofficial]. Builds on [Multi-field, vector and tensor volume visualization](39-multi-field-vector-and-tensor-volume-visualization.md) shared principles [G]. Unlike standard ellipsoids, which suffer from visual ambiguity where different tensor shapes appear similar from certain viewpoints, or cuboids, which fail to convey rotational symmetry, advanced tensor glyphs (such as superquadrics) provide a continuous shape space that satisfies continuity, uniqueness, and unambiguity requirements [S1, S4, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A symmetric second-order tensor $\mathbf{T}$ at a location $\mathbf{x}$; a base glyph geometry $G_0$ (e.g., unit sphere, cube); optional anisotropy metrics ($c_l, c_p$) and user parameters (edge sharpness $\gamma$) [S4, unofficial].
*   **Output:** A transformed glyph geometry $G_T$ positioned at $\mathbf{x}$, representing the tensor's shape and orientation [S4, unofficial].

**Data Structures:**
*   **Tensor $\mathbf{T}$:** $3 \times 3$ symmetric matrix [G].
*   **Eigen-decomposition:** Three eigenvalues $\lambda_1, \lambda_2, \lambda_3$ and corresponding orthogonal eigenvectors $\mathbf{v}_1, \mathbf{v}_2, \mathbf{v}_3$ [S3, unofficial].
*   **Rotation Matrix $R$:** $3 \times 3$ matrix where columns are $\mathbf{v}_1, \mathbf{v}_2, \mathbf{v}_3$ [S4, unofficial].
*   **Scaling Matrix $\Lambda$:** $3 \times 3$ diagonal matrix with entries $\lambda_1, \lambda_2, \lambda_3$ [S4, unofficial].

**Steps:**

1.  **Eigen-decomposition:** Compute the eigenvalues $\lambda_i$ and eigenvectors $\mathbf{v}_i$ of $\mathbf{T}$ such that $\mathbf{T}\mathbf{v}_i = \lambda_i \mathbf{v}_i$ [S3, unofficial]. Sort eigenvalues such that $\lambda_1 \geq \lambda_2 \geq \lambda_3$ to define major, medium, and minor axes [S2, unofficial].
2.  **Construct Transformation Matrices:** Form the rotation matrix $R = [\mathbf{v}_1 \ \mathbf{v}_2 \ \mathbf{v}_3]$. Form the scaling matrix $\Lambda = \text{diag}(\lambda_1, \lambda_2, \lambda_3)$ [S4, unofficial].
3.  **Transform Glyph Geometry:** Apply the transformation to the base geometry $G_0$. The glyph geometry $G(\mathbf{x})$ at location $\mathbf{x}$ is defined as:
    $$G(\mathbf{x}) = \{ R\Lambda\mathbf{p} + \mathbf{x} \mid \mathbf{p} \in G_0 \}$$
    This maps the axes of $G_0$ to the eigenvectors of $\mathbf{T}$ and scales them by the eigenvalues [S4, unofficial]. (Note: [S1, unofficial] defines the transformation as $G_T = R^{-1} \Lambda R G$, while [S4, unofficial] defines point-wise transformation as $G(\mathbf{x}) = \{R\Lambda\mathbf{p} + \mathbf{x} \mid \mathbf{p} \in G_0\}$; both yield equivalent geometric results [S1, S4, unofficial].)
4.  **Coloring (Optional):** Map the principal eigenvector $\mathbf{e}_1$ (corresponding to $\lambda_1$) to RGB color using linear anisotropy $c_l$ to desaturate the color [S4, unofficial]:
    $$\begin{bmatrix} R \\ G \\ B \end{bmatrix} = c_l \begin{bmatrix} |\mathbf{e}_1 \cdot \mathbf{x}| \\ |\mathbf{e}_1 \cdot \mathbf{y}| \\ |\mathbf{e}_1 \cdot \mathbf{z}| \end{bmatrix} + (1 - c_l) \begin{bmatrix} 1 \\ 1 \\ 1 \end{bmatrix}$$
    where $\mathbf{x}, \mathbf{y}, \mathbf{z}$ are unit basis vectors [S4, unofficial].

**Superquadric Variant (Advanced Glyphs):**
To address the ambiguity of ellipsoids and discontinuity of cylinders, superquadric glyphs use shape parameters $\alpha, \beta$ derived from anisotropy metrics $c_l$ (linear) and $c_p$ (planar) and edge sharpness $\gamma$ [S4, unofficial].

1.  **Calculate Shape Parameters:**
    *   If $c_l \geq c_p$:
        $$\alpha = (1 - c_p)^\gamma, \quad \beta = (1 - c_l)^\gamma$$
        Use x-axis superquadric definition.
    *   If $c_l < c_p$:
        $$\alpha = (1 - c_l)^\gamma, \quad \beta = (1 - c_p)^\gamma$$
        Use z-axis superquadric definition.
    *   Constraints: $\beta \leq \alpha \leq 1$ [S4, unofficial].
    *   Parameter $\gamma$: Controls edge sharpness. $\gamma=0$ recovers pure ellipsoids. A value of $\gamma=3$ is used in examples [S4, unofficial].

2.  **Define Base Geometry $G_0$:**
    *   **Z-axis symmetry (Planar/Spherical):**
        Explicit: $\mathbf{q}_z(\theta, \phi) = \begin{pmatrix} \cos^\alpha \theta \sin^\beta \phi \\ \sin^\alpha \theta \sin^\beta \phi \\ \cos^\beta \phi \end{pmatrix}$ [S4, unofficial].
        Implicit: $q_z(x, y, z) = \left( x^{2/\alpha} + y^{2/\alpha} \right)^{\alpha/\beta} + z^{2/\beta} - 1 = 0$ [S4, unofficial].
    *   **X-axis symmetry (Linear):**
        Explicit: $\mathbf{q}_x(\theta, \phi) = \begin{pmatrix} \cos^\beta \phi \\ -\sin^\alpha \theta \sin^\beta \phi \\ \cos^\alpha \theta \sin^\beta \phi \end{pmatrix}$ [S4, unofficial].
        Implicit: $q_x(x, y, z) = \left( y^{2/\alpha} + z^{2/\alpha} \right)^{\alpha/\beta} + x^{2/\beta} - 1 = 0$ [S4, unofficial].
    *   Note: $x^\alpha = \text{sgn}(x)|x|^\alpha$ [S4, unofficial].

3.  **Render:** Transform the defined superquadric surface using $R\Lambda$ as in Step 3 above [S4, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def abs_pow(x, p):
    return math.copysign(1, x) * (abs(x) ** p)

def linspace(start, stop, num):
    step = (stop - start) / (num - 1)
    return [start + i * step for i in range(num)]

def matrix_columns(*cols):
    return [[cols[j][i] for j in range(len(cols))] for i in range(len(cols[0]))]

def diagonal_matrix(*diags):
    n = len(diags)
    M = [[0]*n for _ in range(n)]
    for i in range(n): M[i][i] = diags[i]
    return M

def compute_eigen_decomposition(T):
    # [G] Standard routine for 3x3 symmetric matrix eigen-decomposition.
    # Returns eigenvalues (list of 3) and eigenvectors (3x3 matrix, columns are eigenvectors).
    pass

def argsort_descending(values):
    return sorted(range(len(values)), key=lambda i: values[i], reverse=True)

def compute_tensor_glyph(tensor_T, base_geometry_points, location_x):
    eigenvalues, eigenvectors = compute_eigen_decomposition(tensor_T)
    sorted_indices = argsort_descending(eigenvalues)
    lambda_1, lambda_2, lambda_3 = [eigenvalues[i] for i in sorted_indices]
    v_1, v_2, v_3 = [[eigenvectors[i][j] for j in range(3)] for i in sorted_indices]
    
    R = matrix_columns(v_1, v_2, v_3)
    Lambda = diagonal_matrix(lambda_1, lambda_2, lambda_3)
    
    transformed_points = []
    for p in base_geometry_points:
        p_scaled = [sum(Lambda[i][j] * p[j] for j in range(3)) for i in range(3)]
        p_rotated = [sum(R[i][j] * p_scaled[j] for j in range(3)) for i in range(3)]
        p_final = [p_rotated[i] + location_x[i] for i in range(3)]
        transformed_points.append(p_final)
    return transformed_points

def compute_superquadric_shape_params(c_l, c_p, gamma):
    if c_l >= c_p:
        alpha = (1 - c_p) ** gamma
        beta = (1 - c_l) ** gamma
        axis_type = 'x'
    else:
        alpha = (1 - c_l) ** gamma
        beta = (1 - c_p) ** gamma
        axis_type = 'z'
    return alpha, beta, axis_type

def generate_superquadric_points(alpha, beta, axis_type, resolution=32):
    points = []
    for theta in linspace(0, 2 * math.pi, resolution):
        for phi in linspace(0, math.pi, resolution):
            cos_theta = math.cos(theta)
            sin_theta = math.sin(theta)
            cos_phi = math.cos(phi)
            sin_phi = math.sin(phi)
            
            if axis_type == 'z':
                x = abs_pow(cos_theta, alpha) * abs_pow(sin_phi, beta)
                y = abs_pow(sin_theta, alpha) * abs_pow(sin_phi, beta)
                z = abs_pow(cos_phi, beta)
            else: # axis_type == 'x'
                x = abs_pow(cos_phi, beta)
                y = -abs_pow(sin_theta, alpha) * abs_pow(sin_phi, beta)
                z = abs_pow(cos_theta, alpha) * abs_pow(sin_phi, beta)
            points.append([x, y, z])
    return points
```

**Edge Cases and Pitfalls:**
*   **Visual Ambiguity:** Ellipsoids can appear similar from different viewpoints, failing to convey distinct tensor shapes [S4, unofficial].
*   **Discontinuity:** Cylindrical glyphs suffer from discontinuities in direction when tensor shape changes slightly near the seam between linear and planar shape spaces [S4, unofficial].
*   **Occlusion:** Solid glyphs can occlude large areas. "See-through" ellipsoids (bands along equators) can be used to reduce occlusion [S3, unofficial].
*   **Display Density:** High density of glyphs leads to visual clutter. Density must be kept low [S2, unofficial].
*   **Sign of Eigenvalues:** If eigenvalues are negative, the ellipsoid geometry may invert or require specific coloring (e.g., 6 segments with different colors for positive/negative values) to visualize sign [S3, unofficial].
*   **Planar Anisotropy Ambiguity:** For planarly anisotropic tensors, the principal eigenvector $\mathbf{e}_1$ is not uniquely defined. Using $c_l$ (which is zero for planar tensors) for color desaturation is preferred over Fractional Anisotropy (FA) [S4, unofficial].
*   **Hedgehog Limitations:** 3D perception of line-based glyphs (hedgehogs) is poor, and they become ineffective for realistic objects or coarse meshes with deficient stress fields [S5].

## Subtopics

### [Analytical Tensor Glyph for Rank Two Tensors in a Plane](12535-analytical-tensor-glyph-for-rank-two-tensors-in-a-plane.md)
This method provides a direct analytical expression for visualizing rank-two tensors in a 2D plane, generating omnidirectional graphical representations that are accurate and unambiguous. Unlike numerical interpolation methods, it satisfies strict requirements: invariance under isometric domain transformation, scaling invariance, direct encoding of real eigenvalues/eigenvectors, glyph uniqueness, and continual glyph changes. It overcomes numerical constraints by analytically solving for tensor components at arbitrary rotation angles using eigenvalues and invariants.

### Hedgehogs
Hedgehogs are a visualization technique for tensors in 3D space, using three lines to present the three eigenvalues along their corresponding eigenvectors [S5]. Line length represents the magnitude of the principal stress eigenvalues, and color encodes sign (red for tension/positive, green for compression/negative) [S5]. Relative size of lines is not clear by merely looking at a single projection, as orientation plays a major role in perceiving magnitudes [S5]. Hedgehogs are no longer effective for realistic objects or coarse meshes with deficient stress fields, and even with multiple projections, the stress field may be too complicated to understand [S5]. They are used for visualizing stress tensors resulting from 3D numerical simulations in computational geomechanics [S5].

## Operating characteristics
*   **Time Complexity:** Eigen-decomposition of a $3 \times 3$ symmetric tensor is $O(1)$ (constant time, typically using Jacobi or analytical methods) [G]. Rendering complexity depends on the geometric primitive; ray-tracing superquadrics is computationally challenging but allows real-time rendering with GPU acceleration [S1, unofficial].
*   **Memory Complexity:** $O(1)$ per glyph for storing eigenvalues/eigenvectors. Total memory scales linearly with the number of glyphs [G].
*   **Performance:** Superquadric glyphs require more computational resources than simple ellipsoids due to complex surface definitions. However, GPU-based raytracing methods allow real-time rendering of thousands of superquadric glyphs [S1, unofficial].
*   **Strengths:** Direct visual encoding of all tensor properties (shape, orientation, anisotropy). Superquadrics resolve ambiguity and discontinuity issues of simpler primitives [S4, unofficial].
*   **Limitations:** Visual clutter if density is too high. 3D perception of line-based glyphs (hedgehogs) is poor [S5]. Ellipsoids suffer from viewpoint-dependent ambiguity [S4, unofficial].
*   **When to use:** When detailed tensor shape and orientation information is critical, and interactive exploration of large datasets is required (with GPU acceleration) [S1, unofficial].
*   **When not to use:** When visual clutter is a major concern and a lower-density representation (like streamlines) is preferred, or when computational resources are extremely limited and simple ellipsoids suffice [S3, unofficial].

## Background
Tensor glyphs were introduced as a solution to the limitations of colormaps in visualizing tensor fields [S1, unofficial]. Superquadrics were originally introduced by A. H. Barr in 1981 [S1, unofficial] and suggested for Diffusion Tensor Imaging (DTI) by Kindlmann in 2004 [S1, S4, unofficial]. The method has been widely used in DT-MRI literature and computational geomechanics for visualizing stress tensors [S4, unofficial][S5].

## Sources
[S1] Image-Space Tensor Field Visualization Using a LIC-like Method, https://doi.org/10.1007/978-3-642-21608-4_11, fetched 2026-10-27 (unofficial)
[S2] PDF Tensor Visualization, http://www.csc.lsu.edu/~karki/courses/SV/19-TensorVis.pdf, fetched 2026-10-28 (unofficial)
[S3] PDF 716Handout7_TensorIcons - Auckland, https://www.cs.auckland.ac.nz/courses/compsci716s2t/lectures/716Handout7_TensorIcons_1up.pdf, fetched 2026-10-28 (unofficial)
[S4] Visualization and Analysis of Diffusion Tensor Fields Abstract, http://people.cs.uchicago.edu/~glk/pubs/pdf/Kindlmann-VisualizationAndAnalysisOfDiffusionTensorFields-PhD-2004.pdf, fetched 2026-10-30 (unofficial)
[S5] Tensor visualizations in computational geomechanics, https://doi.org/10.1002/nag.223, fetched 2026-10-27
