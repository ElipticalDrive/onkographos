# Splatting Pipeline

Also called: Rasterization Stage

## Overview
The Splatting Pipeline is the final rendering stage in 3D Gaussian Splatting (3DGS) systems, responsible for projecting selected 3D Gaussian primitives into 2D screen space and compositing them into a final image [S1, unofficial]. It solves the problem of efficiently rendering millions of Gaussian splats by projecting them, sorting by depth, and blending via alpha compositing [S1, unofficial]. Unlike object-order ray marching, this method relies on screen-space sorting and alpha compositing within fixed-size tiles, typically $16 \times 16$ pixels [G].

## How it works
The pipeline processes a subset of Gaussians selected by a preceding Level-of-Detail (LoD) search or culling stage [S1, unofficial].

**Inputs and Outputs:**
*   **Input:** A list of 3D Gaussians, each defined by mean $\boldsymbol{\mu}_i$, covariance $\boldsymbol{\Sigma}_i$, opacity $o_i$, and color $c_i$ (potentially encoded via spherical harmonics) [S1, unofficial].
*   **Output:** A 2D image buffer with accumulated color and transmittance [G].

**Data Structures:**
*   **Gaussian List:** Array of structures containing $\boldsymbol{\mu}_{cam}$, $\boldsymbol{\Sigma}_{2D}$, opacity, and color [G].
*   **Tile Buffer:** Accumulators for color $C$ and transmittance $T$ per tile (e.g., $16 \times 16$ pixels) [G].

**Steps:**

1.  **Culling and Projection:**
    Each Gaussian $i$ is transformed to camera space. The mean $\boldsymbol{\mu}_i$ becomes $\boldsymbol{\mu}_{cam} = \mathbf{W} \boldsymbol{\mu}_i$ [G]. The 2D covariance $\boldsymbol{\Sigma}_{2D}$ is computed using the Jacobian $\mathbf{J}$ of the perspective projection:
    $$
    \boldsymbol{\Sigma}_{2D} = \mathbf{J} \mathbf{W}_{view} \boldsymbol{\Sigma}_i \mathbf{W}_{view}^\top \mathbf{J}^\top
    $$
    where $\mathbf{W}_{view}$ is the upper-left $3 \times 3$ rotation part of the view matrix $\mathbf{W}$ [G]. The Jacobian $\mathbf{J}$ at $\boldsymbol{\mu}_{cam} = (x, y, z)^\top$ is:
    $$
    \mathbf{J} = \begin{bmatrix} \frac{f_x}{z} & 0 & -\frac{x f_x}{z^2} \\ 0 & \frac{f_y}{z} & -\frac{y f_y}{z^2} \end{bmatrix}
    $$
    where $f_x, f_y$ are focal lengths [G]. The 2D mean in pixel coordinates is:
    $$
    \boldsymbol{\mu}_{2D} = \left( \frac{f_x \mu_{cam,x}}{\mu_{cam,z}} + c_x, \frac{f_y \mu_{cam,y}}{\mu_{cam,z}} + c_y \right)
    $$
    [G]. Gaussians are assigned to tiles based on an Axis-Aligned Bounding Box (AABB) derived from the 99th percentile ellipse (3 standard deviations) of $\boldsymbol{\Sigma}_{2D}$ [G]. Those outside the frustum or tile are culled [G].

2.  **Sorting:**
    Within each tile, Gaussians are sorted by their camera-space depth ($z$ coordinate of $\boldsymbol{\mu}_{cam}$) to ensure correct front-to-back alpha compositing [G].

3.  **Rasterization (Alpha Compositing):**
    For each pixel in a tile, the accumulated color $C$ and transmittance $T$ are updated by iterating through the sorted Gaussians covering that pixel [G]. The alpha value $\alpha_i$ for Gaussian $i$ at pixel $p$ is:
    $$
    \alpha_i = o_i \cdot \exp\left( -\frac{1}{2} \mathbf{d}^\top \boldsymbol{\Sigma}_{2D}^{-1} \mathbf{d} \right)
    $$
    where $\mathbf{d} = p - \boldsymbol{\mu}_{2D}$ and $o_i$ is the opacity [G]. The color and transmittance are updated as:
    $$
    T_{new} = T_{old} \cdot (1 - \alpha_i)
    $$
    $$
    C_{new} = C_{old} + c_i \cdot \alpha_i \cdot T_{old}
    $$
    where $c_i$ is the Gaussian color [G]. The process stops if $T_{new}$ falls below a threshold or all covering Gaussians are processed [G]. If $\alpha_i$ is below a predefined threshold $\alpha^*$, the Gaussian is skipped [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_cpu_sorted_instanced(gaussians, camera, viewport_size):
    fx, fy = camera.get('fx', 1.0), camera.get('fy', 1.0)
    cx, cy = camera.get('cx', 0.0), camera.get('cy', 0.0)
    width, height = viewport_size
    near, far = camera['near'], camera['far']
    view_mat = camera['view_matrix']
    W_view = [row[:3] for row in view_mat[:3]]

    tiles = {}
    for i, g in enumerate(gaussians):
        mean_cam = mat_vec_mul(view_mat, (*g['mean'], 1.0))
        z = mean_cam[2]
        if not (near < z < far): continue
        x, y = mean_cam[0], mean_cam[1]
        u = fx * x / z + cx
        v = fy * y / z + cy
        if not (0 <= u < width and 0 <= v < height): continue
        if g['opacity'] < 0.05: continue

        J = [[fx/z, 0, -x*fx/(z**2)], [0, fy/z, -y*fy/(z**2)]]
        Sigma_3d = compute_3d_covariance(g['scale'], g['rotation'])
        Sigma_2d = mat_mul(J, mat_mul(mat_mul(W_view, Sigma_3d), transpose(W_view)))

        a = Sigma_2d[0][0] + 0.3
        b = Sigma_2d[1][0]
        d = Sigma_2d[1][1] + 0.3
        det = a*d - b*b
        mid = 0.5 * (a + d)
        radius = math.sqrt(max(mid*mid - det, 0.0))
        lam1 = max(mid + radius, 0.01)
        lam2 = max(mid - radius, 0.01)

        if abs(b) > 1e-5:
            e1 = normalize((b, lam1 - a))
        else:
            e1 = (1.0, 0.0) if a >= d else (0.0, 1.0)
        e2 = (-e1[1], e1[0])

        r_x = 3.0 * math.sqrt(lam1)
        r_y = 3.0 * math.sqrt(lam2)

        u_min = max(0, int(u - r_x))
        u_max = min(width, int(u + r_x))
        v_min = max(0, int(v - r_y))
        v_max = min(height, int(v + r_y))

        tile_key = (v_min // 16, v_max // 16)
        if tile_key not in tiles: tiles[tile_key] = []
        tiles[tile_key].append({'idx': i, 'mean_cam': mean_cam, 'depth': z, 'g': g, 'Sigma_2d': Sigma_2d, 'u_mean': u, 'v_mean': v})

    for key in tiles:
        tiles[key].sort(key=lambda x: x['depth'])

    pixel_accum = [[(0.0, 0.0, 0.0, 0.0)] * width for _ in range(height)]

    for key in tiles:
        for item in tiles[key]:
            g = item['g']
            mean_cam = item['mean_cam']
            z = mean_cam[2]
            x, y = mean_cam[0], mean_cam[1]
            Sigma_2d = item['Sigma_2d']
            u_mean = item['u_mean']
            v_mean = item['v_mean']

            view_dir = normalize((-x, -y, -z))
            color = eval_spherical_harmonics(g['sh_coeffs'], view_dir, g['sh_degree'])
            u_min = max(0, int(u_mean - 3.0 * math.sqrt(max(0.5 * (Sigma_2d[0][0] + Sigma_2d[1][1] + math.sqrt((Sigma_2d[0][0] - Sigma_2d[1][1])**2 + 4*Sigma_2d[0][1]**2, 0.0)), 0.01))))
            u_max = min(width, int(u_mean + 3.0 * math.sqrt(max(0.5 * (Sigma_2d[0][0] + Sigma_2d[1][1] + math.sqrt((Sigma_2d[0][0] - Sigma_2d[1][1])**2 + 4*Sigma_2d[0][1]**2, 0.0)), 0.01))))
            v_min = max(0, int(v_mean - 3.0 * math.sqrt(max(0.5 * (Sigma_2d[0][0] + Sigma_2d[1][1] - math.sqrt((Sigma_2d[0][0] - Sigma_2d[1][1])**2 + 4*Sigma_2d[0][1]**2, 0.0)), 0.01))))
            v_max = min(height, int(v_mean + 3.0 * math.sqrt(max(0.5 * (Sigma_2d[0][0] + Sigma_2d[1][1] - math.sqrt((Sigma_2d[0][0] - Sigma_2d[1][1])**2 + 4*Sigma_2d[0][1]**2, 0.0)), 0.01))))

            Sigma_2d_inv = invert_2x2(Sigma_2d)

            for v in range(v_min, v_max):
                for u in range(u_min, u_max):
                    pixel_vec = (u - u_mean, v - v_mean)
                    dist_sq = dot(pixel_vec, mat_vec_mul(Sigma_2d_inv, pixel_vec))
                    power = -0.5 * dist_sq
                    if power < -9.0: continue
                    alpha = min(0.99, g['opacity'] * math.exp(power))
                    if alpha < 0.001: continue
                    pixel_accum[v][u] = composite_pixel(pixel_accum[v][u], (color[0]*alpha, color[1]*alpha, color[2]*alpha, alpha))

    return pixel_accum

def composite_pixel(old, new):
    c_old, a_old = old[:3], old[3]
    c_new, a_new = new[:3], new[3]
    T_old = 1.0 - a_old
    C_out = tuple(c_old[i] + c_new[i] * a_new * T_old for i in range(3))
    A_out = 1.0 - T_old * (1.0 - a_new)
    return (*C_out, A_out)

def mat_vec_mul(M, v):
    return tuple(sum(M[i][j]*v[j] for j in range(len(v))) for i in range(len(M)))

def mat_mul(A, B):
    return [[sum(A[i][k]*B[k][j] for k in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]

def transpose(M):
    return [[M[j][i] for j in range(len(M))] for i in range(len(M[0]))]

def normalize(v):
    mag = math.sqrt(sum(x*x for x in v))
    return tuple(x/mag for x in v) if mag > 0 else v

def dot(v1, v2):
    return sum(a*b for a, b in zip(v1, v2))

def compute_3d_covariance(scale, rotation):
    # Standard rotation matrix R from quaternion q, then Sigma = R * diag(s^2) * R^T [G]
    # Simplified for demonstration: assumes scale-only diagonal covariance
    return [[scale[0]**2, 0, 0], [0, scale[1]**2, 0], [0, 0, scale[2]**2]]

def eval_spherical_harmonics(coeffs, direction, degree):
    # Evaluates SH color at view direction [G]
    return coeffs[0] if coeffs else (1.0, 1.0, 1.0)

def invert_2x2(M):
    det = M[0][0]*M[1][1] - M[0][1]*M[1][0]
    return [[M[1][1]/det, -M[0][1]/det], [-M[1][0]/det, M[0][0]/det]]
```

## Operating characteristics
*   **Time Complexity:** Dominated by sorting $O(N \log N)$ and rasterization $O(N \cdot A)$, where $N$ is the number of visible Gaussians and $A$ is the average number of splats per pixel [G].
*   **Memory Complexity:** $O(N)$ for storing Gaussian attributes and tile buffers [G].
*   **Strengths:** High frame rates on modern GPUs due to instanced rendering and tile-based optimization [G].
*   **Limitations:** Sorting on CPU can become a bottleneck for very large scenes [G].

## Background
The Splatting Pipeline is a core component of 3D Gaussian Splatting rendering systems, introduced in the context of real-time rendering of large-scale 3D scenes [S1, unofficial]. It builds on the foundational 3DGS method and is often paired with temporal-aware Level-of-Detail search algorithms to reduce computational workload during navigation [S1, unofficial].

## Sources
[S1] Voyager: Real-Time Splatting City-Scale 3D Gaussians on Your Phone, https://arxiv.org/abs/2506.02774, fetched 2026-11-04 (unofficial)
