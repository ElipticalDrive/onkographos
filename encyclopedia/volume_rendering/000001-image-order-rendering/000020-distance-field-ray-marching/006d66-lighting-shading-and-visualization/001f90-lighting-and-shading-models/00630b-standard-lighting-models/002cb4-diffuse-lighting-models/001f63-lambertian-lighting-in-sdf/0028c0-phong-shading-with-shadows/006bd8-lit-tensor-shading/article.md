# Lit-Tensor Shading
Also called: Lit-Tensor
## Overview
Lit-Tensor Shading is a volume rendering technique that illuminates tensor splats to visualize direction and curvature in tensor fields [S1][S2, unofficial]. It adapts the Blinn-Phong lighting model by deriving surface normals from the tensor's principal axes, allowing the shading to reflect the local anisotropy of the data [S1][S2, unofficial]. Unlike Hue-balls which use color coding for deflection, Lit-Tensors use illumination to convey geometric structure [S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A tensor field $\mathbf{T}$ (symmetric positive-definite $3 \times 3$ matrix) at each sample point, light direction $l$, camera direction $e$, object color $\lambda$, and lighting coefficients $k_d, k_s, N$ [S1].
- Output: The final intensity $I$ for each rendered voxel [S1].

**Data Structures:**
- Tensor $\mathbf{T}$: $3 \times 3$ symmetric matrix [S1].
- Eigen-decomposition: $\mathbf{T} = \mathbf{E} \mathbf{\Lambda} \mathbf{E}^T$, where $\mathbf{E} = [e_1, e_2, e_3]$ contains orthonormal eigenvectors and $\mathbf{\Lambda} = \text{diag}(\lambda_1, \lambda_2, \lambda_3)$ contains eigenvalues sorted such that $\lambda_1 \ge \lambda_2 \ge \lambda_3 \ge 0$ [S1].

**Steps:**
1. **Eigen-decomposition:** Compute the eigenvalues $\lambda_1, \lambda_2, \lambda_3$ and corresponding eigenvectors $e_1, e_2, e_3$ of the tensor $\mathbf{T}$ at the current sample point [S1].
2. **Determine Normal $n$:** The normal vector $n$ depends on the shape of the tensor, determined by the relative magnitudes of the eigenvalues [S1]:
   - **Planar Anisotropy:** If the tensor is approximately planar, the normal is the smallest principal axis: $n = e_3$ [S1].
   - **Linear Anisotropy:** If the tensor is approximately linear, the largest principal axis $e_1$ is tangential to the desired normal $n$ [S1]. The dot product $l \cdot n$ is rewritten using Pythagoras's theorem as $\sqrt{1 - (l \cdot e_1)^2}$ [S1].
   - **Intermediate Cases:** For other cases, smoothly interpolate between the planar and linear shading models [S2, unofficial].
3. **Compute Lighting Vectors:**
   - Light direction $l$ (normalized) [S1].
   - Camera direction $e$ (normalized, from surface to eye) [S1].
   - Half-way vector $h = \frac{l + e}{\|l + e\|}$ [S1].
4. **Calculate Intensities:** Apply the Blinn-Phong model using the derived normal $n$ [S1]:
   - Diffuse intensity: $I_{diffuse} = k_d \lambda (l \cdot n)$ [S1].
   - Specular intensity: $I_{specular} = k_s \lambda (h \cdot n)^N$ [S1].
   - Total intensity: $I = I_{diffuse} + I_{specular}$ [S1].

**Parameters:**
- $k_d, k_s$: Diffuse and specular reflection coefficients [S1].
- $N$: Shininess exponent [S1].
- $\lambda$: Base object color [S1].
- Typical values and exact thresholding for anisotropy classification are not given in the sources [G].

**Edge Cases and Pitfalls:**
- **Degenerate Tensors:** If eigenvalues are equal (isotropic), the normal is undefined [G]. Implementation must guard against division by zero or fallback to a default orientation [G].
- **Linear Case Ambiguity:** The normal $n$ for linear tensors is not a single vector but a plane perpendicular to $e_1$ [G]. The formula $l \cdot n = \sqrt{1 - (l \cdot e_1)^2}$ assumes $n$ is chosen to maximize the dot product with $l$ within that plane [G]. Implementation must construct $n$ consistently for the specular term $(h \cdot n)^N$ [G].
- **Precision:** Eigen-decomposition can be numerically unstable for nearly degenerate tensors [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def lit_tensor_shading(tensor_T, light_dir_l, camera_dir_e, lambda_color, k_d, k_s, N):
    # Standard vector operations
    def dot(a, b): return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
    def norm(a): return (a[0]**2 + a[1]**2 + a[2]**2)**0.5
    def normalize(a): n = norm(a); return [x/n for x in a] if n > 1e-8 else [1,0,0]

    # 1. Eigen-decomposition (standard symmetric 3x3 solver) [G]
    eigenvalues = [0.0, 0.0, 0.0]
    eigenvectors = [[0,0,0], [0,0,0], [0,0,0]]
    # Jacobi iteration for symmetric 3x3
    T = [row[:] for row in tensor_T]
    E = [[1,0,0], [0,1,0], [0,0,1]]
    for _ in range(20):
        max_val, p, q = 0, 0, 1
        for i in range(3):
            for j in range(i+1, 3):
                if abs(T[i][j]) > max_val:
                    max_val, p, q = abs(T[i][j]), i, j
        if max_val < 1e-10: break
        theta = 0.5 * (eigenvalues[p] - eigenvalues[q])
        t = 0.5 * (T[p][q] / theta) if abs(theta) > 1e-10 else 0.5
        c = 1.0 / (1.0 + (t**2)**0.5)
        s = t * c
        T[p][p] -= t * T[p][q]
        T[q][q] += t * T[p][q]
        T[p][q] = T[q][p] = 0.0
        for i in range(3):
            if i != p and i != q:
                T[i][p] -= s * (T[i][q] + T[i][p])
                T[p][i] = T[i][p]
                T[i][q] += s * (T[i][p] - T[i][q])
                T[q][i] = T[i][q]
        for i in range(3):
            T[p][i] -= s * (T[q][i] + T[p][i])
            T[i][p] = T[p][i]
            T[q][i] += s * (T[p][i] - T[q][i])
            T[i][q] = T[q][i]
        for i in range(3):
            T[p][p] = T[i][i] if i == p else T[p][p]
        eigenvalues = [T[i][i] for i in range(3)]
        for i in range(3):
            for j in range(3):
                E[i][j] = c * E[i][j] - s * E[i][(j+1)%3] if j == p else (s * E[i][j] + c * E[i][(j+1)%3] if j == q else E[i][j])
    # Sort descending
    indices = sorted(range(3), key=lambda i: eigenvalues[i], reverse=True)
    lambda1, lambda2, lambda3 = eigenvalues[indices[0]], eigenvalues[indices[1]], eigenvalues[indices[2]]
    e1, e2, e3 = [E[i][indices[0]] for i in range(3)], [E[i][indices[1]] for i in range(3)], [E[i][indices[2]] for i in range(3)]

    # 2. Determine Normal n
    # Smooth interpolation factor based on eigenvalue ratios [G]
    t = (lambda1 - lambda2) / (lambda1 - lambda3 + 1e-8)
    t = max(0.0, min(1.0, t))
    if t < 0.1:
        n = e3
    elif t > 0.9:
        l_proj = [light_dir_l[i] - dot(light_dir_l, e1) * e1[i] for i in range(3)]
        n = normalize(l_proj) if norm(l_proj) > 1e-8 else e2
    else:
        n = [e3[i] * (1 - t) + e1[i] * t for i in range(3)]
        n = normalize(n)

    # 3. Compute Lighting Vectors
    l = normalize(light_dir_l)
    e = normalize(camera_dir_e)
    h = normalize([l[i] + e[i] for i in range(3)])

    # 4. Calculate Intensities
    l_dot_n = dot(l, n)
    I_diffuse = k_d * lambda_color * max(0.0, l_dot_n)

    h_dot_n = dot(h, n)
    I_specular = k_s * lambda_color * (max(0.0, h_dot_n) ** N)

    return I_diffuse + I_specular
```

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Strengths:** Not given in the sources. [G]
- **Limitations:** Not given in the sources. [G]
- **When to use:** Not given in the sources. [G]
- **When not to use:** Not given in the sources. [G]

## Background
Lit-Tensor Shading was introduced by Kindlmann and Weinstein in 1999 [S2, unofficial]. It is based on the concept of illuminating tensor representations to provide information on direction and curvature, similar to illuminated streamlines [S2, unofficial]. The method is a variation of the Blinn-Phong lighting model adapted for tensor splats [S1]. It is often compared with Hue-balls, which use color coding to show anisotropy [S2, unofficial].

## Sources
[S1] Tensor Splats: Visualising Tensor Fields by Texture Mapped Volume Rendering, https://doi.org/10.1007/978-3-540-39903-2_37, fetched 2026-10-26
[S2] PDF Tensor Field Visualization - ETH Z, https://cgl.ethz.ch/teaching/scivis_common/stuff/StuttgartCourse/VIS-Modules-08-Tensor_Field_Visualization.pdf, fetched 2026-10-28 (unofficial)
