# Anisotropic Ambient Volume Shading

Also called: Anisotropic Volume Shading, Scale-aware Anisotropic Shading

## Overview
Anisotropic Ambient Volume Shading is a method for direct volume rendering that improves the perception of the orientation and shape of surface-like structures by computing anisotropic specular highlights [S1]. It solves the problem where isotropic models (e.g., Blinn-Phong) fail to convey the elliptic or linear nature of volumetric features [S2, unofficial]. Unlike isotropic shading or standard ambient occlusion, this method derives local tangent frames from the scalar field's ambient region to drive anisotropic BRDFs (Ward, Lafortune), aligning highlights with principal anisotropy directions [S1].

## How it works
**Inputs:** Scalar volume data $s(\mathbf{x})$, transfer function parameters (extinction coefficient $\sigma_t$), light direction $\mathbf{l}$, view direction $\mathbf{v}$, and user-defined parameters: ambient radius $r$, sample count $n$, interval size $\varepsilon$, global anisotropy scaling $\gamma$, and glossiness $\kappa$ [S1].
**Outputs:** Shaded radiance image.
**Data Structures:**
*   **Normals:** $\mathbf{N}(\mathbf{x})$ stored per voxel, same resolution as data [S1].
*   **Covariance Matrices:** Symmetric $2 \times 2$ matrix $\mathbf{C}(\mathbf{x})$ stored per voxel [S1].
*   **Tangent Vectors:** $\mathbf{U}(\mathbf{x}), \mathbf{V}(\mathbf{x})$ computed per voxel during rendering or precomputed [S1].

**Algorithm Steps:**

1.  **Normal Estimation:** Compute the normal $\mathbf{N}(\mathbf{x})$ from the gradient of the unclassified scalar field $s$ using the Sobel operator [S1]:
    $$ \mathbf{N}(\mathbf{x}) = -\frac{\nabla s(\mathbf{x})}{\|\nabla s(\mathbf{x})\|} $$
    If $\|\nabla s(\mathbf{x})\| = 0$, skip shading (specular coefficient becomes 0) [S1].

2.  **Explorative Sampling:** Define a sphere of radius $r$ centered at shading point $\mathbf{x}$ [S1]. Draw $n$ samples $\mathbf{x}_i$ uniformly inside the sphere using random numbers $\xi_0, \xi_1, \xi_2 \in [0,1]$ [S1]:
    $$ d = r \sqrt[3]{\xi_0} $$
    $$ \mathbf{x}_i = \mathbf{x} + \begin{pmatrix} 2d \cos(2\pi\xi_1)\sqrt{\xi_2(1-\xi_2)} \\ 2d \sin(2\pi\xi_1)\sqrt{\xi_2(1-\xi_2)} \\ d(1-2\xi_2) \end{pmatrix} $$
    Filter samples to keep only those where $s(\mathbf{x}_i) \in [s(\mathbf{x}) - \varepsilon, s(\mathbf{x}) + \varepsilon]$ [S1]. Let the accepted set be $X_a(\mathbf{x})$ with size $m$ [S1].

3.  **Projection:** Project samples $X_a(\mathbf{x})$ onto the tangent plane defined by $\mathbf{N}(\mathbf{x})$:
    $$ \mathbf{x}_i^p = \mathbf{x}_i - (\mathbf{N}(\mathbf{x}) \cdot (\mathbf{x}_i - \mathbf{x}))\mathbf{N}(\mathbf{x}) $$
    Compute orthonormal basis vectors $\boldsymbol{\eta}_1, \boldsymbol{\eta}_2$ in the tangent plane to avoid discontinuities [S1]:
    $$ \phi = \text{atan2}(N_y, N_x) $$
    $$ \boldsymbol{\eta}_1 = (-\sin\phi, \cos\phi, 0)^T $$
    $$ \boldsymbol{\eta}_2 = \boldsymbol{\eta}_1 \times \mathbf{N} $$
    Transform projected samples to 2D coordinates $X_2(\mathbf{x})$:
    $$ \mathbf{x}_i^2 = (\mathbf{x}_i^p \cdot \boldsymbol{\eta}_1, \mathbf{x}_i^p \cdot \boldsymbol{\eta}_2)^T $$

4.  **Covariance Matrix Construction:** Compute the centroid $\bar{\mathbf{x}}$ of $X_2(\mathbf{x})$ and the weighted covariance matrix $\mathbf{C}$ [S1]:
    $$ \bar{\mathbf{x}} = \frac{1}{m} \sum_{i=1}^m \mathbf{x}_i^2 $$
    $$ \mathbf{C} = \sum_{i=1}^m (\mathbf{x}_i^2 - \bar{\mathbf{x}})(\mathbf{x}_i^2 - \bar{\mathbf{x}})^T w(d_i) $$
    where $w(d) = 1-d^2$ if $d \le 1$, else $0$, and $d_i = \|\mathbf{x}_i^2 - \bar{\mathbf{x}}\|/r$ [S1].
    *Pitfall:* For small $r$ or noisy data, apply a discrete Gaussian filter to elements $C_{11}, C_{12}, C_{22}$ before eigenanalysis [S1].

5.  **Eigenanalysis:** Compute eigenvalues $\lambda_1, \lambda_2$ and eigenvectors $\boldsymbol{\Lambda}_1, \boldsymbol{\Lambda}_2$ of $\mathbf{C}$ [S1]:
    $$ \lambda_{1,2} = \frac{\text{tr}(\mathbf{C})}{2} \pm \sqrt{\left(\frac{\text{tr}(\mathbf{C})}{2}\right)^2 - \det(\mathbf{C})} $$
    Sort such that $\lambda_1 \le \lambda_2$ [S1]. Compute eigenvectors in 2D:
    If $C_{12} \neq 0$:
    $$ \boldsymbol{\Lambda}_1 = (C_{12}, \lambda_1 - C_{11})^T, \quad \boldsymbol{\Lambda}_2 = (C_{12}, \lambda_2 - C_{11})^T $$
    Else:
    $$ \boldsymbol{\Lambda}_1 = (1, 0)^T, \quad \boldsymbol{\Lambda}_2 = (0, 1)^T $$
    Transform back to 3D:
    $$ \bar{\mathbf{U}} = \Lambda_{1,x}\boldsymbol{\eta}_1 + \Lambda_{1,y}\boldsymbol{\eta}_2, \quad \bar{\mathbf{V}} = \Lambda_{2,x}\boldsymbol{\eta}_1 + \Lambda_{2,y}\boldsymbol{\eta}_2 $$
    Normalize: $\mathbf{U} = \bar{\mathbf{U}}/\|\bar{\mathbf{U}}\|$, $\mathbf{V} = \bar{\mathbf{V}}/\|\bar{\mathbf{V}}\|$. $\mathbf{V}$ is the major anisotropy direction [S1].

6.  **BRDF Parameter Mapping:** Map eigenvalue ratio to BRDF parameters using global scaling $\gamma$ [S1].
    *   **Ward:** Parameters $u_w, v_w$ control anisotropy magnitude.
    *   **Lafortune:** Parameters $u_l, v_l$ control anisotropy. Set $n_l = 1$.
    *   **Glossiness:** $\kappa$ controls specular lobe width.

7.  **Rendering:** Compute radiance using the scattering function [S1]:
    $$ L(\mathbf{x}, \mathbf{v}) = T(\mathbf{x}_b, \mathbf{x})L_b + \int T(\mathbf{x}_0, \mathbf{x})\sigma_s(\mathbf{x}_0)L_i(\mathbf{x}_0, \mathbf{v}) d\mathbf{x}_0 $$
    Scattering function:
    $$ f(\mathbf{x}, \mathbf{v}', \mathbf{v}) = k_d f_d + k_s f_s(\mathbf{x}, \mathbf{v}', \mathbf{v}) (\mathbf{v}' \cdot \mathbf{N}_{\sigma_t})_+ $$
    where $\mathbf{N}_{\sigma_t} = -\nabla \sigma_t / \|\nabla \sigma_t\|$, $k_s = \|\nabla \sigma_t\|$, $k_d = 1$. $f_s$ is the chosen anisotropic BRDF (Ward/Lafortune) using $\mathbf{U}, \mathbf{V}$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_anisotropic_shading(x, s, sigma_t, l, v, r, n, eps, gamma, kappa):
    # Standard math helpers
    def dot(a, b): return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
    def cross(a, b): return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
    def length(v): return (v[0]**2 + v[1]**2 + v[2]**2)**0.5
    def normalize(v):
        l = length(v)
        return (v[0]/l, v[1]/l, v[2]/l) if l > 1e-8 else (0,0,0)
    def sample_scalar(s, p): return s[p] # Assume s is accessible
    def sobel_gradient(s, p): return (0,0,0) # Assume computed via 3x3x3 kernel
    
    # 1. Normal Estimation
    grad_s = sobel_gradient(s, x)
    norm_s = length(grad_s)
    if norm_s == 0:
        return 0.0 # Specular coefficient ks=0, only diffuse remains
    
    N = normalize(grad_s)
    N = (-N[0], -N[1], -N[2]) # N(x) = -grad_s / ||grad_s||
    
    # 2. Explorative Sampling
    samples_2d = []
    for _ in range(n):
        xi0, xi1, xi2 = 0.5, 0.5, 0.5 # Placeholder for RNG
        d = r * (xi0 ** (1/3))
        px = x[0] + 2*d*cos(2*pi*xi1)*sqrt(xi2*(1-xi2))
        py = x[1] + 2*d*sin(2*pi*xi1)*sqrt(xi2*(1-xi2))
        pz = x[2] + d*(1-2*xi2)
        xi = (px, py, pz)
        
        si = sample_scalar(s, xi)
        if abs(si - s[x]) <= eps:
            # 3. Projection
            diff = (xi[0]-x[0], xi[1]-x[1], xi[2]-x[2])
            proj = (xi[0]-dot(N, diff)*N[0], xi[1]-dot(N, diff)*N[1], xi[2]-dot(N, diff)*N[2])
            phi = atan2(N[1], N[0])
            eta1 = (-sin(phi), cos(phi), 0)
            eta2 = cross(eta1, N)
            
            x2 = (dot(proj, eta1), dot(proj, eta2))
            samples_2d.append((x2, xi))
            
    m = len(samples_2d)
    if m == 0:
        return 0.0
        
    # 4. Covariance Matrix
    centroid = (0.0, 0.0)
    for x2, _ in samples_2d:
        centroid = (centroid[0] + x2[0], centroid[1] + x2[1])
    centroid = (centroid[0]/m, centroid[1]/m)
    
    C = [[0.0, 0.0], [0.0, 0.0]]
    for x2, xi in samples_2d:
        diff2 = (x2[0]-centroid[0], x2[1]-centroid[1])
        dist = length(diff2) / r
        w = max(0.0, 1.0 - dist*dist)
        C[0][0] += diff2[0]*diff2[0] * w
        C[0][1] += diff2[0]*diff2[1] * w
        C[1][0] += diff2[1]*diff2[0] * w
        C[1][1] += diff2[1]*diff2[1] * w
        
    # 5. Eigenanalysis
    tr = C[0][0] + C[1][1]
    det = C[0][0]*C[1][1] - C[0][1]*C[1][0]
    
    lambda1 = tr/2 - sqrt(tr*tr/4 - det)
    lambda2 = tr/2 + sqrt(tr*tr/4 - det)
    
    if abs(C[0][1]) > 1e-6:
        lam1_vec = (C[0][1], lambda1 - C[0][0])
        lam2_vec = (C[0][1], lambda2 - C[0][0])
    else:
        lam1_vec = (1.0, 0.0)
        lam2_vec = (0.0, 1.0)
        
    U_bar = (lam1_vec[0]*eta1[0] + lam1_vec[1]*eta2[0],
             lam1_vec[0]*eta1[1] + lam1_vec[1]*eta2[1],
             lam1_vec[0]*eta1[2] + lam1_vec[1]*eta2[2])
    V_bar = (lam2_vec[0]*eta1[0] + lam2_vec[1]*eta2[0],
             lam2_vec[0]*eta1[1] + lam2_vec[1]*eta2[1],
             lam2_vec[0]*eta1[2] + lam2_vec[1]*eta2[2])
             
    U = normalize(U_bar)
    V = normalize(V_bar)
    
    # 6. BRDF Parameter Mapping
    # Map eigenvalue ratio to anisotropy parameters using gamma
    # Example for Ward: u_w, v_w derived from lambda1, lambda2, gamma
    # Example for Lafortune: u_l, v_l derived similarly
    
    # 7. Rendering
    grad_st = sobel_gradient(sigma_t, x)
    norm_st = length(grad_st)
    if norm_st == 0:
        return 0.0
    N_sigma_t = normalize((-grad_st[0], -grad_st[1], -grad_st[2]))
    ks = norm_st
    
    H = normalize((l[0]+v[0], l[1]+v[1], l[2]+v[2]))
    # Compute specular term using anisotropic BRDF (e.g., Lafortune)
    # fs = f_anisotropic(N_sigma_t, H, U, V, u_l, v_l, kappa)
    # L = ks * fs * max(0, dot(l, N_sigma_t)) + diffuse_term
    return 0.0 # Placeholder for radiance computation
```

## Operating characteristics
*   **Complexity:** Precomputation of normals is $O(N)$. Data structures are stored at 0.5–1.0× the resolution of the data set [S1].
*   **Performance:** Precomputation takes ~985 ms (vs 465 ms for curvature-based) [S1]. Memory usage is ~44.9 MB (vs 67.4 MB for curvature-based) due to storing $2 \times 2$ vs $3 \times 3$ matrices [S1]. Rendering speed is ~81 fps (vs 69 fps) [S1].
*   **Strengths:** Data-driven, independent of transfer function (can be precomputed) [S1]. Enhances perception of tubular/linear structures [S1]. Reduces aliasing with large radius [S1].
*   **Limitations:** Sensitive to parameter choice ($r, \varepsilon, n$) [S1]. Small $r$ or low $n$ causes noise/artifacts [S1]. Large $\varepsilon$ includes features outside the target surface, leading to inconsistent anisotropy estimation [S1].
*   **When to use:** When visualizing anisotropic structures (vortices, fibers, edges) in scalar volumes [S1].
*   **When not to use:** For isotropic features or when performance is critical and precomputation is not feasible [S1].

## Background
*   **Origin:** Proposed by Marco Ament and Carsten Dachsbacher [S1].
*   **Publication:** IEEE Transactions on Visualization and Computer Graphics, 2015 [S1]. Also presented in IEEE SciVis 2015 [S2, unofficial].
*   **Context:** Extends local illumination models for volume rendering by incorporating anisotropic BRDFs derived from scalar field geometry, addressing limitations of isotropic Blinn-Phong shading [S1].

## Sources
[S1] Anisotropic Ambient Volume Shading, https://doi.org/10.1109/tvcg.2015.2467963, fetched 2026-10-28
[S2] Volume Rendering, https://cg.ivd.kit.edu/publications/2015/marco/VolumeRendering.pdf, fetched 2026-10-28 (unofficial)
