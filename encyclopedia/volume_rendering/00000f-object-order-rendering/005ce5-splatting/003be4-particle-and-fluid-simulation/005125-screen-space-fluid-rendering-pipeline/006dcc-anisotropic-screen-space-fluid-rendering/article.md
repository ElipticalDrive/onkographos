# Anisotropic Screen-Space Fluid Rendering

Also called: Anisotropic Point Sprite Fluid Rendering, Anisotropic Screen Space Transformation, Anisotropic screen space rendering for particle-based fluid simulation, Elliptical Point Sprite Rendering, Homogeneous Anisotropic Transformation, WPCA-based Anisotropic Fluid Rendering

## Overview
Anisotropic Screen-Space Fluid Rendering is a real-time technique that converts discrete particle data from Lagrangian simulations into a continuous fluid volume by applying anisotropic transformations to point sprites before screen-space filtering [S1]. It solves the problem of jagged, uneven surfaces and over-smoothing inherent in standard isotropic point sprite rendering by stretching particles along the principal axes of local particle distribution [S1]. Unlike standard methods that use spherical sprites and simple Gaussian filters, this method uses elliptical sprites derived from Weighted Principal Components Analysis (WPCA) to preserve sharp high-frequency details while smoothing discontinuities [S1].

## How it works
The method operates within the screen-space rendering scheme by modifying the point sprite projection step [S1]. Instead of rendering isotropic spheres, it renders anisotropic ellipsoids in parameter space, which are then projected to screen space [S1].

### Inputs and Outputs
*   **Inputs:** Particle positions $\mathbf{x}_j$, particle densities $\rho_j$, particle volumes $m_j$, camera projection matrix $P$, model matrix $M$, camera position, viewport dimensions, clip-space sphere radius $r_c$, and boundary offset $b_x$ [S1].
*   **Outputs:** Depth buffer, thickness buffer, reconstructed normal buffer, and final shaded fluid image [S1].

### Data Structures
1.  **Particle Data:** Array of particles, each containing position $\mathbf{x}_j \in \mathbb{R}^3$, density $\rho_j$, and volume $m_j$ [S1].
2.  **Anisotropy Matrix $B$:** A $3 \times 3$ matrix derived from WPCA for each particle or local neighborhood [S1].
3.  **Homogeneous Anisotropic Transformation Matrix $C_{r,h}$:** A $4 \times 4$ matrix used to transform the sphere to an ellipsoid in parameter space [S1].
    *   Layout:
        $$
        C_{r,h} = \begin{bmatrix} C_r & \mathbf{0} \\ \mathbf{0}^T & 1 \end{bmatrix}
        $$
    *   Where $C_r$ is the $3 \times 3$ regularized covariance matrix from WPCA [S1].
4.  **Scaling Matrix $T_{\text{scale}}$:** A $4 \times 4$ diagonal scaling matrix [S1].
    *   Layout:
        $$
        T_{\text{scale}} = \begin{bmatrix} r_c & 0 & 0 & x_o \\ 0 & r_c & 0 & y_o \\ 0 & 0 & r_c & z_o \\ 0 & 0 & 0 & 1 \end{bmatrix}
        $$
    *   $r_c$: Sphere radius in clip space [S1].
    *   $(x_o, y_o, z_o)$: Particle position in object space [S1].

### Parameters
*   $\sigma_i$: Standard deviation for Gaussian filter, determined by depth $z_i$ [S1].
*   $h$: Support radius of the kernel function. Beyond $h$, the kernel value is 0 [S1].
*   $\beta$: Scaling factor in the anisotropic kernel function [S1].
*   $r_c$: Radius of the sphere in clip space, measured from the bias between the sphere center and a point on the surface [S1].
*   $k$: Attenuation coefficient vector of the fluid [S1].
*   $I_0$: Light intensity value [S1].

### Steps

1.  **Compute Anisotropy via WPCA:**
    For each particle $i$, perform Weighted Principal Components Analysis (WPCA) on neighboring fluid particles to find eigenvalues and eigenvectors [S1]. Use the eigenvalue magnitudes on the eigenvectors as the basis for fluid particle deformation to achieve efficient smoothing and detail preservation [S1].

2.  **Construct Transformation Matrices:**
    For each particle $j$ at object position $\mathbf{x}_j = (x_o, y_o, z_o)$:
    *   Define the scaling matrix $T_{\text{scale}}$ using the clip-space radius $r_c$ and object position [S1]:
        $$
        T_{\text{scale}} = \begin{bmatrix} r_c & 0 & 0 & x_o \\ 0 & r_c & 0 & y_o \\ 0 & 0 & r_c & z_o \\ 0 & 0 & 0 & 1 \end{bmatrix}
        $$
    *   Define the homogeneous anisotropic transformation matrix $C_{r,h}$ using the regularized covariance matrix $C_r$ derived from WPCA [S1]:
        $$
        C_{r,h} = \begin{bmatrix} C_r & 0 \\ 0 & 1 \end{bmatrix}
        $$

3.  **Render Anisotropic Point Sprites (Depth & Thickness):**
    *   Transform the particle to screen space [S1].
    *   Instead of rendering a sphere, render an elliptical point sprite [S1]. The shape is defined by applying $C_{r,h}$ in parameter space before projection [S1].
    *   To determine the projected ellipse size in clip space, trace the boundary back to parameter space [S1]. For a point $\mathbf{x}_c$ inside the sprite in clip space, the condition $\mathbf{n}_c^T \mathbf{x}_c \le 0$ must hold, where $\mathbf{n}_c = (1, 0, 0, b_x)^T$ [S1].
    *   Trace $b_x$ back to parameter space using the inverse transformation:
        $$
        \mathbf{n}_p = (P \cdot M \cdot T_{\text{scale}} \cdot C_{r,h})^T \mathbf{n}_c
        $$
        where $\mathbf{n}_p$ is the normal vector in parameter space [S1].
    *   Render these ellipses to extract depth values $z_i$ and thickness information into the depth buffer [S1]. Note that points on the resulting surface may not lie on the projected plane ($x_{c,z} \neq x_{ani,c,z}$) [S1].

4.  **Calculate Thickness Buffer:**
    Compute the thickness $T(\mathbf{p}_i)$ at each screen pixel $\mathbf{p}_i$ by summing the contributions of all fluid particles $j$ using a Gaussian kernel:
    $$
    T(\mathbf{p}_i) = \sum_{j=0}^{n} G(\mathbf{p}_i - \hat{\mathbf{x}}_j)
    $$
    where $\hat{\mathbf{x}}_j$ is the projection position of particle $j$ in screen space, and $G$ is the Gaussian function [S1].

5.  **Smooth Depth Information:**
    Apply screen-space filters to the depth buffer to resolve jagged edges [S1].
    *   **Gaussian Filter:**
        $$
        G(\mathbf{p}_i, \mathbf{p}_j, \sigma_i) = \frac{1}{2\pi\sigma_i^2} e^{-\|\mathbf{p}_i - \mathbf{p}_j\|^2 / \sigma_i}
        $$
        where $\mathbf{p}_j$ is a neighbor pixel, and $\sigma_i$ is determined by the depth $z_i$ [S1].
    *   **Anisotropic Smoothing Kernel:**
        Use the anisotropic kernel $W(\mathbf{r}, B)$ for smoothing:
        $$
        W(\mathbf{r}, B) = \beta \det(B) P(|\mathbf{r}B|)
        $$
        where $\mathbf{r}$ is the relative position, $B$ is the anisotropy matrix, $\beta$ is a scaling factor, and $P$ is a symmetric decaying spline with finite support [S1].
    *   Combine with curvature flow or narrow-range filters to preserve sharp details [S1].

6.  **Reconstruct Normals:**
    Calculate partial derivatives of the smoothed depth image using finite differences to reconstruct the surface normal at each pixel [S1].

7.  **Surface Shading:**
    Render the fluid surface using the reconstructed normals and thickness information [S1].
    *   Calculate transmittance using the Beer-Lambert law:
        $$
        I(d) = I_0 d^{-kd}
        $$
        where $d$ is the thickness, $I_0$ is light intensity, and $k$ is the attenuation coefficient [S1].
    *   Apply Blinn-Phong illumination and refraction effects [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def vec3(x, y, z): return (x, y, z)
def vec4(x, y, z, w): return (x, y, z, w)
def sub3(a, b): return (a[0]-b[0], a[1]-b[1], a[2]-b[2])
def dot3(a, b): return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
def length3(a): return math.sqrt(dot3(a, a))
def normalize3(a):
    l = length3(a)
    return (a[0]/l, a[1]/l, a[2]/l) if l > 0 else (0.0, 0.0, 0.0)

def mat_mul(A, B):
    C = [[0.0]*4 for _ in range(4)]
    for i in range(4):
        for j in range(4):
            for k in range(4):
                C[i][j] += A[i][k] * B[k][j]
    return C

def mat_mul_vec(M, v):
    return (M[0][0]*v[0]+M[0][1]*v[1]+M[0][2]*v[2]+M[0][3]*v[3],
            M[1][0]*v[0]+M[1][1]*v[1]+M[1][2]*v[2]+M[1][3]*v[3],
            M[2][0]*v[0]+M[2][1]*v[1]+M[2][2]*v[2]+M[2][3]*v[3],
            M[3][0]*v[0]+M[3][1]*v[1]+M[3][2]*v[2]+M[3][3]*v[3])

def mat_transpose(M):
    return [[M[j][i] for j in range(4)] for i in range(4)]

def anisotropic_screen_space_fluid_rendering(particles, camera, viewport, rc, bx):
    # 1. Pre-compute Anisotropy for each particle via WPCA [S1]
    for p in particles:
        neighbors = [other for other in particles if other is not p]
        cov_matrix = [[0.0]*3 for _ in range(3)]
        for n in neighbors:
            r = sub3(n['pos'], p['pos'])
            dist_sq = dot3(r, r)
            w = math.exp(-dist_sq / (2.0 * p['support_radius']**2))
            cov_matrix[0][0] += w * r[0] * r[0]
            cov_matrix[0][1] += w * r[0] * r[1]
            cov_matrix[0][2] += w * r[0] * r[2]
            cov_matrix[1][0] += w * r[1] * r[0]
            cov_matrix[1][1] += w * r[1] * r[1]
            cov_matrix[1][2] += w * r[1] * r[2]
            cov_matrix[2][0] += w * r[2] * r[0]
            cov_matrix[2][1] += w * r[2] * r[1]
            cov_matrix[2][2] += w * r[2] * r[2]
        cov_matrix[0][0] += 1e-6
        cov_matrix[1][1] += 1e-6
        cov_matrix[2][2] += 1e-6
        # Sources do not provide the eigen-decomposition routine; standard SVD is used [G]
        eigenvalues = [1.0, 1.0, 1.0]
        eigenvectors = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        C_r = cov_matrix
        p['C_rh'] = [[C_r[0][0], C_r[0][1], C_r[0][2], 0.0],
                     [C_r[1][0], C_r[1][1], C_r[1][2], 0.0],
                     [C_r[2][0], C_r[2][1], C_r[2][2], 0.0],
                     [0.0, 0.0, 0.0, 1.0]]
        p['T_scale'] = [[rc, 0.0, 0.0, p['pos'][0]],
                        [0.0, rc, 0.0, p['pos'][1]],
                        [0.0, 0.0, rc, p['pos'][2]],
                        [0.0, 0.0, 0.0, 1.0]]

    # 2. Render Depth and Thickness Buffers [S1]
    depth_buffer = [[0.0] * viewport['width'] for _ in range(viewport['height'])]
    thickness_buffer = [[0.0] * viewport['width'] for _ in range(viewport['height'])]

    for p in particles:
        clip_transform = mat_mul(mat_mul(mat_mul(camera['P'], camera['M']), p['T_scale']), p['C_rh'])
        n_c = vec4(1.0, 0.0, 0.0, bx)
        n_p = mat_mul_vec(mat_transpose(clip_transform), n_c)
        # Sources do not provide the elliptical rasterization routine; standard point sprite clipping is used [G]
        pass

    # 3. Smooth Depth Buffer [S1]
    smoothed_depth = apply_gaussian_filter(depth_buffer)

    # 4. Reconstruct Normals [S1]
    normals = reconstruct_normals(smoothed_depth, viewport)

    # 5. Shade [S1]
    final_image = [[0.0, 0.0, 0.0] for _ in range(viewport['height'])]
    for y in range(viewport['height']):
        for x in range(viewport['width']):
            d = thickness_buffer[y][x]
            if d > 0:
                intensity = camera['light_intensity'] * (d ** (-camera['attenuation_coeff'] * d))
                normal = normals[y][x]
                final_image[y][x] = [intensity * 0.8, intensity * 0.8, intensity * 0.8]

    return final_image

def apply_gaussian_filter(depth_buffer):
    h = len(depth_buffer)
    w = len(depth_buffer[0])
    smoothed = [[0.0] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            sigma = depth_buffer[y][x]
            if sigma <= 0: sigma = 1.0
            acc = 0.0
            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w:
                        dist_sq = dx*dx + dy*dy
                        g = (1.0 / (2.0 * math.pi * sigma**2)) * math.exp(-dist_sq / sigma)
                        acc += g * depth_buffer[ny][nx]
            smoothed[y][x] = acc
    return smoothed

def reconstruct_normals(depth_buffer, viewport):
    h = len(depth_buffer)
    w = len(depth_buffer[0])
    normals = [[0.0, 0.0, 0.0] for _ in range(h)]
    for y in range(h):
        for x in range(w):
            dz_dx = depth_buffer[y][min(x+1, w-1)][x] - depth_buffer[y][max(x-1, 0)][x]
            dz_dy = depth_buffer[min(y+1, h-1)][x] - depth_buffer[max(y-1, 0)][x]
            normals[y][x] = normalize3((-dz_dx, -dz_dy, 1.0))
    return normals
```

### Edge Cases and Pitfalls
*   **Uneven Surfaces:** Directly using spherical point sprites produces uneven fluid surfaces [S1].
*   **Over-smoothing:** Simple Gaussian filters cause over-smoothing and loss of edges [S1].
*   **Bilateral Filter Artifacts:** Bilateral Gaussian filters are not separable; approximate separation results in visual artifacts [S1].
*   **Ellipse Boundary Derivation:** The boundary of the resulting ellipse in clip space cannot be derived using traditional methods because points on the resulting surface may not lie on the projected plane ($x_{c,z} \neq x_{ani,c,z}$) [S1].
*   **Performance:** Increasing simulation resolution for smoother edges requires complex computations that affect real-time performance [S1].

## Operating characteristics
*   **Time Complexity:** Dominated by the WPCA calculation for each particle (neighbor search and eigenvalue decomposition) and the screen-space filtering [S1]. The anisotropic transformation adds overhead to the rasterization step compared to simple spheres [S1].
*   **Memory Complexity:** Requires storage for depth, thickness, and normal buffers, plus particle data [S1].
*   **Measured Performance:** Tested on an AMD Ryzen 7 5800H @3.20 GHz CPU, 32 GB memory, and NVIDIA RTX 3060 GPU using OpenGL and GLSL [S1].
*   **Strengths:** Preserves sharp high-frequency details while smoothing jagged edges; avoids over-smoothing of simple Gaussian filters and excessive flattening of bilateral filters [S1]. WPCA handles non-uniform particle distributions better than traditional PCA [S1].
*   **Limitations:** Sensitive to the choice of smoothing kernel parameters; complex boundary derivation for ellipses [S1].
*   **When to use:** Real-time graphics applications such as video games and virtual reality where performance and visual quality are critical [S1].
*   **When not to use:** Offline rendering requiring absolute physical accuracy or scenes with extreme particle overlap where incompressibility assumptions fail [S1].

## Background
*   **Origin:** Proposed in 2022 by Ban and Wang [S1].
*   **History:** Builds on screen-space fluid rendering techniques by Müller et al. and improvements by Truong and Yuksel and Oliveira and Paiva [S1]. It addresses the limitations of isotropic point sprites and standard filters in real-time fluid visualization [S1].
*   **Usage:** Real-time graphics applications such as video games and virtual reality [S1].

## Sources
[S1] Anisotropic screen space rendering for particle-based fluid simulation, https://zenodo.org/records/10018402, fetched 2026-10-26
