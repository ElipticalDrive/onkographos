# Pre-computed Color/Opacity Volume Rendering

Also called: Levoy's method, Pre-computed Classification and Shading, Pre-computed Volume Rendering, Voxel space volume rendering

## Overview
Pre-computed Color/Opacity Volume Rendering is a voxel-space technique that precomputes discrete opacity and color fields from the scalar data field, then uses standard front-to-back ray casting to render pixels [S2, unofficial]. It differs from image-space methods by moving classification and shading calculations into a preprocessing step, enabling fast per-pixel compositing [S2, unofficial]. Unlike the variant described by [S1] where brightness is computed during rendering for smoother results, this method fixes the lighting model during precomputation [S1][S2, unofficial].

## How it works
**Inputs:**
*   Scalar data field $D$ of dimensions $N_x \times N_y \times N_z$ [S2, unofficial].
*   Opacity transfer function $T_o(v)$, mapping data value $v$ to opacity $\alpha \in [0, 1]$ [S3].
*   Color transfer function $T_c(v)$, mapping data value $v$ to base object color $\mathbf{C}_{obj}$ [S2, unofficial].
*   Fixed light direction vector $\mathbf{l}$ [S2, unofficial].
*   Diffuse coefficient $k_d$ and ambient color $\mathbf{C}_{amb}$ [S2, unofficial].

**Outputs:**
*   Precomputed Opacity Volume $O$ of dimensions $N_x \times N_y \times N_z$ [S2, unofficial].
*   Precomputed Color Volume $C$ of dimensions $N_x \times N_y \times N_z$ [S2, unofficial].
*   Rendered image pixels [S2, unofficial].

**Data Structures:**
*   $D[i,j,k]$: Input scalar value at voxel $(i,j,k)$ [S2, unofficial].
*   $O[i,j,k]$: Precomputed opacity at voxel $(i,j,k)$ [S2, unofficial].
*   $C[i,j,k]$: Precomputed RGB color at voxel $(i,j,k)$ [S2, unofficial].
*   $\nabla D[i,j,k]$: Gradient vector at voxel $(i,j,k)$, computed via central differences [S2, unofficial].

**Steps:**

1.  **Compute Gradients:** Calculate the gradient $\nabla D[i,j,k]$ for every voxel in the dataset using central differences [S2, unofficial]. For interior voxels:
    $$ \nabla D[i,j,k] = \left( \frac{D[i+1,j,k] - D[i-1,j,k]}{2}, \frac{D[i,j+1,k] - D[i,j-1,k]}{2}, \frac{D[i,j,k+1] - D[i,j,k-1]}{2} \right) $$
    Boundary conditions must be handled appropriately (e.g., one-sided differences or zero padding) [G].

2.  **Compute Opacity Field:** Apply a non-linear opacity function to the data value at each voxel to generate $O[i,j,k]$ [S2, unofficial]. This step is performed once, or whenever the opacity function or sampling distance changes [S2, unofficial].

3.  **Compute Object Color:** Apply a non-linear color function to the data value at each voxel to generate $\mathbf{C}_{obj}[i,j,k]$ [S2, unofficial].

4.  **Compute Shading and Final Color Field:** Approximate the surface normal $\mathbf{n}$ using the normalized gradient $\mathbf{n}[i,j,k] = \frac{\nabla D[i,j,k]}{\|\nabla D[i,j,k]\|}$ [S2, unofficial]. Calculate the shaded color $\mathbf{C}[i,j,k]$ using a local diffuse shading model for a fixed light direction $\mathbf{l}$ and ambient color $\mathbf{C}_{amb}$:
    $$ \mathbf{C}[i,j,k] = \mathbf{C}_{amb} + k_d (\mathbf{n}[i,j,k] \cdot \mathbf{l}) \mathbf{C}_{obj}[i,j,k] $$
    This results in the precomputed color volume $C$ [S2, unofficial]. Full Phong specular shading is impossible without recomputing for every view because it requires the view vector [S2, unofficial].

5.  **Ray Casting:** For each pixel, cast a ray through the volume [S2, unofficial]. Sample the precomputed volumes $O$ and $C$ at the ray's intersection points using tri-linear interpolation [S2, unofficial].

6.  **Front-to-Back Composition:** Accumulate the color and opacity along the ray using front-to-back compositing [S2, unofficial]:
    $$ C_{out} = \alpha_i \mathbf{C}_i + (1 - \alpha_i) C_{in} $$
    where $\mathbf{C}_i$ and $\alpha_i$ are the interpolated color and opacity from volumes $C$ and $O$ at the $i$-th sample, and $C_{in}$ is the accumulated color from previous samples [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def precompute(D, T_o, T_c, l, k_d, C_amb):
    Nx, Ny, Nz = len(D), len(D[0]), len(D[0][0])
    O = [[[0.0] * Nz for _ in range(Ny)] for _ in range(Nx)]
    C = [[[0.0, 0.0, 0.0] * Nz for _ in range(Ny)] for _ in range(Nx)]
    for i in range(Nx):
        for j in range(Ny):
            for k in range(Nz):
                dx = (D[i+1][j][k] - D[i-1][j][k]) / 2.0 if 0 < i < Nx - 1 else 0.0
                dy = (D[i][j+1][k] - D[i][j-1][k]) / 2.0 if 0 < j < Ny - 1 else 0.0
                dz = (D[i][j][k+1] - D[i][j][k-1]) / 2.0 if 0 < k < Nz - 1 else 0.0
                grad = (dx, dy, dz)
                norm = (grad[0]**2 + grad[1]**2 + grad[2]**2)**0.5
                n = (grad[0]/norm, grad[1]/norm, grad[2]/norm) if norm > 1e-8 else (0.0, 0.0, 0.0)
                O[i][j][k] = T_o(D[i][j][k])
                C_obj = T_c(D[i][j][k])
                dot_nl = n[0]*l[0] + n[1]*l[1] + n[2]*l[2]
                C[i][j][k] = [C_amb[0] + k_d*dot_nl*C_obj[0],
                              C_amb[1] + k_d*dot_nl*C_obj[1],
                              C_amb[2] + k_d*dot_nl*C_obj[2]]
    return O, C

def render(O, C, ray_o, ray_d, step_size):
    Nx, Ny, Nz = len(O), len(O[0]), len(O[0][0])
    t_min = 0.0
    t_max = float('inf')
    for axis in range(3):
        if ray_d[axis] == 0.0:
            if ray_o[axis] < 0.0 or ray_o[axis] >= [Nx, Ny, Nz][axis]:
                return [0.0, 0.0, 0.0]
        else:
            t1 = (0.0 - ray_o[axis]) / ray_d[axis]
            t2 = ([Nx, Ny, Nz][axis] - ray_o[axis]) / ray_d[axis]
            t_enter = min(t1, t2)
            t_exit = max(t1, t2)
            t_min = max(t_min, t_enter)
            t_max = min(t_max, t_exit)
    if t_min >= t_max:
        return [0.0, 0.0, 0.0]

    C_out = [0.0, 0.0, 0.0]
    alpha_out = 0.0
    t = t_min
    while t < t_max:
        pos = (ray_o[0] + t*ray_d[0], ray_o[1] + t*ray_d[1], ray_o[2] + t*ray_d[2])
        alpha, color = sample_voxel(O, C, pos)
        if alpha > 0.0:
            C_out = [C_out[i] + (1.0 - alpha_out) * alpha * color[i] for i in range(3)]
            alpha_out += (1.0 - alpha_out) * alpha
            if alpha_out >= 1.0:
                break
        t += step_size
    return C_out

def sample_voxel(O, C, pos):
    x, y, z = pos
    x0 = max(0, min(int(x), len(O)-2))
    y0 = max(0, min(int(y), len(O[0])-2))
    z0 = max(0, min(int(z), len(O[0][0])-2))
    x1, y1, z1 = x0 + 1, y0 + 1, z0 + 1
    fx, fy, fz = x - x0, y - y0, z - z0

    def lerp(a, b, t): return a * (1 - t) + b * t

    v000 = O[x0][y0][z0]; c000 = C[x0][y0][z0]
    v100 = O[x1][y0][z0]; c100 = C[x1][y0][z0]
    v010 = O[x0][y1][z0]; c010 = C[x0][y1][z0]
    v110 = O[x1][y1][z0]; c110 = C[x1][y1][z0]
    v001 = O[x0][y0][z1]; c001 = C[x0][y0][z1]
    v101 = O[x1][y0][z1]; c101 = C[x1][y0][z1]
    v011 = O[x0][y1][z1]; c011 = C[x0][y1][z1]
    v111 = O[x1][y1][z1]; c111 = C[x1][y1][z1]

    alpha = lerp(lerp(lerp(v000, v100, fx), lerp(v010, v110, fx), fy),
                 lerp(lerp(v001, v101, fx), lerp(v011, v111, fx), fy), fz)
    cr = lerp(lerp(lerp(c000[0], c100[0], fx), lerp(c010[0], c110[0], fx), fy),
              lerp(lerp(c001[0], c101[0], fx), lerp(c011[0], c111[0], fx), fy), fz)
    cg = lerp(lerp(lerp(c000[1], c100[1], fx), lerp(c010[1], c110[1], fx), fy),
              lerp(lerp(c001[1], c101[1], fx), lerp(c011[1], c111[1], fx), fy), fz)
    cb = lerp(lerp(lerp(c000[2], c100[2], fx), lerp(c010[2], c110[2], fx), fy),
              lerp(lerp(c001[2], c101[2], fx), lerp(c011[2], c111[2], fx), fy), fz)
    return alpha, [cr, cg, cb]
```

**Parameters:**
*   Transfer functions $T_o, T_c$: User-defined [S3].
*   Light direction $\mathbf{l}$: Fixed during precomputation [S2, unofficial].
*   Diffuse coefficient $k_d$ and ambient color $\mathbf{C}_{amb}$: Fixed during precomputation [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Light/View Changes:** Changing the light source position requires recomputing the entire color field $C$ for the whole dataset [S2, unofficial]. Changing the viewing angle requires recomputing $C$ if specular shading is desired, which is prohibitively expensive [S2, unofficial].
*   **Memory:** Storing gradients and gradient magnitudes for all voxels, plus the two output volumes ($O$ and $C$), increases memory requirements significantly [S2, unofficial].
*   **Interactivity:** Any change in classification or shading parameters requires recomputing $O$ and $C$, making interactive exploration of dynamic datasets difficult for high-resolution data [S3].
*   **S1 Variant:** Some implementations compute brightness during rendering instead of precomputing it to produce smoother depictions, at the cost of increased per-ray computation [S1].

## Subtopics

### Voxel Space vs. Image Space
This method operates in voxel space by precomputing attributes, whereas image-space methods compute attributes on-the-fly during ray traversal [S3]. Voxel space is suitable for static lighting and fixed classification, while image space is preferred for interactive parameter tuning [S3].

## Operating characteristics
*   **Time Complexity:** Precomputation is $O(N_x N_y N_z)$ for gradient, opacity, and color field generation [S2, unofficial]. Rendering is $O(P \cdot S)$, where $P$ is pixels and $S$ is samples per ray, similar to standard ray casting but with faster per-sample processing (no shading/gradient calculation) [S2, unofficial].
*   **Memory Complexity:** Requires storage for the original data, gradients, opacity volume, and color volume [S2, unofficial].
*   **Strengths:** Fast rendering once precomputed; view-independent lighting; simple compositing [S2, unofficial].
*   **Limitations:** High memory usage; non-interactive for lighting/view changes; diffuse shading only (without expensive recomputation) [S2, unofficial].
*   **When to use:** Static scenes with fixed lighting and classification; offline rendering; datasets where memory allows storing precomputed volumes [S2, unofficial].
*   **When not to use:** Interactive visualization requiring dynamic light/view changes; high-resolution datasets with limited memory; scenes requiring view-dependent specular highlights [S2, unofficial].

## Background
This method is based on the work introduced by Marc Levoy [LEV88] and is widely referred to as Levoy's method [S2, unofficial]. It was one of the early approaches to volume rendering, precomputing opacity and color fields to accelerate the rendering process [S2, unofficial]. It is a foundational technique in voxel-space volume rendering [S2, unofficial].

## Sources
[S1] Surface and volume rendering in three-dimensional imaging: A comparison, https://doi.org/10.1007/bf03168161, fetched 2026-10-26
[S2] Iso-Surface Volume Rendering : speed and accuracy for medical applications, https://doi.org/10.3990/1.9789036513982, fetched 2026-10-26 (unofficial)
[S3] Three Architectures for Volume Rendering, https://vcg.seas.harvard.edu/publications/19950801-three-architectures-for-volume-rendering/paper, fetched 2026-10-29
