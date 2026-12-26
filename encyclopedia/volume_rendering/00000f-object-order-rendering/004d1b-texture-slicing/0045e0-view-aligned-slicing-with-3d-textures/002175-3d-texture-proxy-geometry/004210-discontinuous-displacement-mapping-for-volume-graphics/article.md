# Discontinuous Displacement Mapping for Volume Graphics

Also called: Displaced Proxy Volume Rendering, Displacement Texture Volume Rendering, Inverse Displacement, Inverse Displacement Mapping with Cuts

## Overview
Discontinuous Displacement Mapping is a volume rendering technique that deforms a proxy scene geometry (typically a bounding box) using a 3D displacement texture to sample an original object texture, handling discontinuities such as cuts and fractures via an alpha mask to prevent interpolation artifacts [S1, unofficial]. It differs from standard displacement mapping by explicitly modeling discontinuities through a separate alpha channel and transforming normals at cut boundaries to maintain correct lighting, enabling real-time effects like fracturing, slicing, and deforming [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Original object data $O$ (stored as a 3D texture $O_j$), a displacement function $D$ (stored as a 3D texture $D_k$), and an alpha mask $\alpha_{D_k}$ [S1, unofficial].
*   **Output:** Rendered image with displaced geometry, correct shading, and discontinuities [S1, unofficial].

**Data Structures:**
The method requires at least two 3D textures to store the displacement data due to hardware limitations on component storage [S1, unofficial]:
1.  `DISPXY`: Stores the $x$ and $y$ components of the displacement vector in the luminance and alpha channels, respectively [S1, unofficial].
2.  `DISPZA`: Stores the $z$ component and the $\alpha$ value (for discontinuities) [S1, unofficial].
*   **Precision:** Displacement values are normalized to $[-1, 1]$ and scaled/biased to fit valid GPU texture ranges [S1, unofficial]. 8-bit precision is often insufficient for smooth deformation, causing visible jagged lines; 16-bit precision is recommended for smoother results [S1, unofficial].
*   **Size:** Typical displacement textures are small relative to the object, e.g., $64 \times 64 \times 64$ [S1, unofficial].

**Pre-computation:**
1.  **Displacement Texture ($D_k$):** Sample the inverse transformation $D$ at discrete positions $\{x, y, z | x=0..w, y=0..h, z=0..d\}$ [S1, unofficial].
2.  **Alpha Mask ($\alpha_{D_k}$):** Define $\alpha_{D_k}(p_0) = 1$ if $p_0$ has a pre-image in the co-domain of the displacement, and $0$ otherwise [S1, unofficial]. Apply a smoothing operator over the mask to create a smooth transition region around boundaries for normal blending [S1, unofficial].
3.  **Normals ($\nabla O_j$):** Pre-compute the gradient of the object texture $O_j$ and store it in a 3D texture [S1, unofficial].
4.  **Jacobian Matrix ($B$):** Approximate the Jacobian $J_D$ of the displacement map using finite differencing:
    $$ J_D \approx [\nabla D_x, \nabla D_y, \nabla D_z]^T $$
    Pre-compute the matrix $B = (I + J_D)^T$ for each voxel and store it in a 3D texture for rendering speedup [S1, unofficial].

**Rendering Steps:**
1.  Define a proxy scene geometry (bounding box) that bounds the displaced object space $O'$ [S1, unofficial].
2.  Slice the proxy scene geometry into view-oriented slices and render them in back-to-front order [S1, unofficial].
3.  For each point $p_0$ on a slice:
    a.  Compute the displaced position $p$ in the original object space:
        $$ p = p_0 + D_k(p_0) $$
    b.  Sample the object texture $O_j$ at position $p$ to retrieve color components [S1, unofficial].
    c.  Sample the alpha mask $\alpha_{D_k}$ at position $p_0$ [S1, unofficial].
    d.  Modulate the pixel's color components with the mask [S1, unofficial]. If $\alpha_{D_k}(p_0) < 0.5$, treat the point as transparent so it does not contribute to compositing [S1, unofficial].
    e.  Compute the normal $n'(p')$ at the displaced point:
        i.  If the point is not displaced, use the pre-computed normal from $\nabla O_j$ [S1, unofficial].
        ii. If displaced, transform the original normal $n(p)$ using the pre-computed matrix $B$:
            $$ n'(p') = (I + J_D)^T n(p) / \det(I + J_D) $$
            The determinant factor is omitted for normalization [S1, unofficial].
        iii. If the point is at a discontinuity boundary, blend the transformed normal with the gradient of the alpha mask to correct lighting artifacts:
            $$ n'(p') = \omega (I + J_D)^T n(p) + (1 - \omega) \nabla(\alpha_{D_k})(p') $$
            where $\omega \in [0, 1]$ is a blending factor [S1, unofficial].
    f.  The transformed normal is used for shading the sampled color [S1, unofficial].

**Composite Displacement Maps:**
For multiple displacements $D_1$ and $D_2$, the composition is non-commutative:
$$ p = G_1(G_2(p_0)) \quad \text{where} \quad G_1(u) = u + D_1(u), \quad G_2(v) = v + D_2(v) $$
The normal transformation matrices $B_1$ and $B_2$ are concatenated:
$$ n'(p') = (B_1 \times B_2)^{-1} n(p) $$
where $B_1 = (I + J_{D_1})^T$ and $B_2 = (I + J_{D_2})^T$ [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Interpolation Artifacts:** Using arbitrary displacement values (e.g., 1 or -1) for empty voxels at cuts causes visual artifacts because trilinear interpolation blends boundary voxel displacements with the arbitrary value [S1, unofficial].
*   **Incorrect Shading:** Using pre-computed normals on displaced points results in incorrect shading (e.g., dark surfaces that should be lit) because the normal orientation does not match the displaced surface [S1, unofficial].
*   **Cut Boundaries:** Normals at discontinuity boundaries may point away from light sources if not transformed or blended, causing dark rims [S1, unofficial]. Accurate lighting of the interior is required to avoid artifacts due to back-facing normals when opening seams [S1, unofficial].
*   **Jacobian Singularity:** The Jacobian transformation avoids division by zero that might occur when the Jacobian is singular, though in practice the displacement map is continuous and breaks are handled by the alpha mask [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sample_3d(texture, coord):
    # Standard trilinear interpolation of a 3D texture at normalized coord [0,1]^3
    # Returns vector or scalar [G]
    pass

def mat_vec_mul(M, v):
    # M is 3x3 matrix, v is 3D vector
    return (M[0][0]*v[0] + M[0][1]*v[1] + M[0][2]*v[2],
            M[1][0]*v[0] + M[1][1]*v[1] + M[1][2]*v[2],
            M[2][0]*v[0] + M[2][1]*v[1] + M[2][2]*v[2])

def render_fragment(p0, D_k, O_j, alpha_D_k, B, grad_O_j, grad_alpha_D_k, omega):
    # 1. Compute displaced position in original object space
    p = (p0[0] + sample_3d(D_k, p0)[0],
         p0[1] + sample_3d(D_k, p0)[1],
         p0[2] + sample_3d(D_k, p0)[2])
    # 2. Sample object texture for color
    color = sample_3d(O_j, p)
    # 3. Sample alpha mask at proxy position
    alpha = sample_3d(alpha_D_k, p0)
    # 4. Handle discontinuity threshold
    if alpha < 0.5:
        return (0.0, 0.0, 0.0, 0.0)
    # 5. Modulate color with alpha mask
    color = (color[0]*alpha, color[1]*alpha, color[2]*alpha)
    # 6. Retrieve original normal from pre-computed gradient texture
    n = sample_3d(grad_O_j, p)
    # 7. Transform normal using pre-computed Jacobian matrix
    B_val = sample_3d(B, p0)
    n_prime = mat_vec_mul(B_val, n)
    # 8. Blend with alpha gradient at discontinuity boundaries
    alpha_grad = sample_3d(grad_alpha_D_k, p0)
    n_prime = (omega*n_prime[0] + (1.0-omega)*alpha_grad[0],
               omega*n_prime[1] + (1.0-omega)*alpha_grad[1],
               omega*n_prime[2] + (1.0-omega)*alpha_grad[2])
    # 9. Apply simple diffuse lighting using transformed normal [G]
    light_dir = (0.0, 1.0, 0.5)
    dot_prod = n_prime[0]*light_dir[0] + n_prime[1]*light_dir[1] + n_prime[2]*light_dir[2]
    diffuse = max(dot_prod, 0.0)
    return (color[0]*diffuse, color[1]*diffuse, color[2]*diffuse, alpha)
```

## Operating characteristics
*   **Time Complexity:** Rendering performance is primarily influenced by fragment shader capabilities, sampling distance, resolution of the object, relative size of the displacement map, and viewport size [S1, unofficial].
*   **Memory Complexity:** Requires storage for the object texture, displacement textures (two 3D textures for components), alpha mask, pre-computed gradients, and pre-computed Jacobian matrices [S1, unofficial]. The displacement textures are typically small (e.g., $64^3$) relative to the object, minimizing memory overhead [S1, unofficial].
*   **Measured Performance:** On a Pentium XEON 2.8 GHz PC with Quadro FX 4400 (512MB VRAM), viewport 512x512, sampling distance 1.0:
    *   Teddy Bear (256x256x224): 18.81 fps
    *   Bunny (256x256x256): 11.51 fps
    *   Piggy Bank (190x190x134): 7.52 fps
    *   Tomato (256x256x162): 6.24 fps
    [S1, unofficial]
*   **Strengths:** Interactive rendering of complex deformations and discontinuities; avoids expensive on-the-fly normal computation via finite differences by using pre-computed Jacobians; handles large displacements [S1, unofficial].
*   **Limitations:** Requires pre-computation of displacement and Jacobian textures; 8-bit displacement precision may cause visible jagged lines; performance degrades with large displacement map sizes or high viewport resolutions [S1, unofficial].

## Background
Discontinuous Displacement Mapping was introduced by C. D. Correa, D. Silver, and M. Chen in 2006 [S1, unofficial]. It extends previous work on displacement mapping and volume rendering by addressing the challenge of rendering discontinuous transformations (cuts, fractures) in volume graphics [S1, unofficial]. The method leverages hardware-accelerated texture sampling and fragment programs to achieve interactive frame rates [S1, unofficial]. It builds on the concept of proxy geometry and inverse displacement mapping [S1, unofficial].

## Sources
[S1] Discontinuous Displacement Mapping for Volume Graphics, https://doi.org/10.2312/vg/vg06/009-016, fetched 2026-10-29 (unofficial)
