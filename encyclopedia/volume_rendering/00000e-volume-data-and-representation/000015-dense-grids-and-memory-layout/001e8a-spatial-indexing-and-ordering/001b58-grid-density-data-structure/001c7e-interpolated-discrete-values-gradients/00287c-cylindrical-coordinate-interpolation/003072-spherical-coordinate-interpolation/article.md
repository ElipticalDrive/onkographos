# Spherical Coordinate Interpolation

Also called: Coordinate Transformation and Interpolation, F RBaLin, F RBaRA, mip-NeRF coordinate encoding, spherical coordinate mapping

## Overview
Spherical Coordinate Interpolation maps 3D Cartesian points to spherical space before sampling or reconstructing data [S1, S3, unofficial]. It accounts for radial symmetry and the periodic nature of angular coordinates [S1, unofficial][S2]. It differs from [Cylindrical Coordinate Interpolation](4282-cylindrical-coordinate-interpolation.md) by using full 3D spherical geometry (radius, polar angle, azimuth) rather than cylindrical geometry, making it suitable for isotropic or centrally symmetric data distributions [S1, unofficial][S2].

## How it works
The method transforms a query point from Cartesian coordinates to spherical coordinates, normalizes these coordinates to texture indices, and performs interpolation on a pre-computed spherical grid [S1, unofficial]. In tomographic contexts, it refers to a barycentric reconstruction of Fourier values from polar samples [S3, unofficial].

### Inputs and Outputs
*   **Input:** A 3D query point $\mathbf{x} = (x, y, z)$ in Cartesian coordinates [S1, unofficial].
*   **Input:** A factor center $\mathbf{p}$ (often the origin or a local center) [S2].
*   **Input:** Grid dimensions: `dataDim` (width, height, depth) and geometric bounds `geomSize` (width, height, depth) [S1, unofficial].
*   **Input:** Interpolation flag `triCubic` (boolean) [S1, unofficial].
*   **Input:** Periodic frequency factor $\nu$ (vector) [S2].
*   **Output:** Interpolated scalar or vector value from the spherical data structure.

### Data Structures
The data is stored in a 3D texture or grid `dataTex` with dimensions `dataDim.width` (longitude), `dataDim.height` (latitude), and `dataDim.depth` (length/radius) [S1, unofficial].
*   **Longitude Index:** Corresponds to azimuthal angle $\phi$ [S1, unofficial].
*   **Latitude Index:** Corresponds to polar angle $\theta$ [S1, unofficial].
*   **Length Index:** Corresponds to radial distance $r$ or normalized depth $t$ [S1, unofficial][S2].

### Steps

1.  **Calculate Step Sizes:**
    Determine the step size for each spherical dimension based on the geometric bounds and data dimensions [S1, unofficial]:
    $$
    \begin{aligned}
    \text{lengthStep} &= \frac{\text{geomSize.x}}{\text{dataDim.depth}} \\
    \text{longStep} &= \frac{\text{geomSize.y}}{\text{dataDim.width}} \\
    \text{latStep} &= \frac{2 \cdot \text{geomSize.z}}{\text{dataDim.height}}
    \end{aligned}
    $$

2.  **Compute Distance and Local Coordinates:**
    For a query point $\mathbf{x}$ and center $\mathbf{p}$, compute the Euclidean distance $\tilde{t}$ [S2]:
    $$
    \tilde{t} = \|\mathbf{x} - \mathbf{p}\|_2
    $$
    Compute the normalized depth $t$ and spherical angles $\tilde{\mathbf{v}} = (\theta, \phi)$ [S2]:
    $$
    t = \frac{1}{\tilde{t} + 1}, \quad \tilde{\mathbf{v}} = \left( \arccos\left(\frac{z'}{\tilde{t}}\right), \arctan\left(\frac{y'}{x'}\right) \right)
    $$
    where $(x', y', z') = \mathbf{x} - \mathbf{p}$ [S2]. (Note: `atan2(y', x')` is standard for the full $[-\pi, \pi]$ range [G].)

3.  **Apply Periodic Function (Neural Fields Context):**
    To handle empty regions and improve frequency representation, apply a scaling factor and a periodic sawtooth function $\gamma$ to the transformed coordinates $\tilde{\mathbf{v}}$ [S2]:
    $$
    \mathbf{v} = \gamma(\nu \cdot \tilde{\mathbf{v}})
    $$
    where $\gamma(u) = u - \lfloor u \rfloor$ is the sawtooth function [S2]. The frequency vector $\nu$ is typically $(5, 5)$ for mip-NeRF360, $(5, 2)$ for KITTI middle scale, and $(4, 4)$ for other datasets [S2].

4.  **Map to Texture Coordinates (Volume Rendering Context):**
    Convert the spherical coordinates to normalized texture coordinates $(u, v, w)$ [S1, unofficial]. In the reference implementation, raw spherical coordinates are offset by `geomSize.z` in the Z component to handle negative radii, then divided by step sizes:
    $$
    \begin{aligned}
    u &= \frac{\phi}{\text{longStep}} \\
    v &= \frac{\theta}{\text{latStep}} \\
    w &= \frac{r}{\text{lengthStep}}
    \end{aligned}
    $$
    where $r$ is the radial distance [S1, unofficial].

5.  **Boundary Check:**
    If any texture coordinate is out of bounds ($< 0$ or $>$ dimension size minus 1), return the default output value `outVal` [S1, unofficial].

6.  **Interpolation:**
    *   If `triCubic` is true, perform cubic interpolation using the texture coordinates [S1, unofficial].
    *   Otherwise, perform linear texture sampling [S1, unofficial].

### Barycentric Reconstruction (Tomographic Context)
In Fourier-based tomographic reconstruction, Spherical Coordinate Interpolation (specifically F RBaLin) computes the value at a Cartesian pixel $(i, j)$ by considering all polar points $(\rho_r, \theta_t)$ that fall within the pixel's area [S3, unofficial].

1.  **Map Polar to Cartesian:**
    For each polar point $F_{1D}(R_{\theta_t}(\rho_r))$, compute its Cartesian pixel location:
    $$
    i = [\rho_r \cos \theta_t], \quad j = [\rho_r \sin \theta_t]
    $$
    where $[\cdot]$ rounds to the nearest integer [S3, unofficial].

2.  **Compute Weights:**
    For linear interpolation, the weight $\alpha_{t,r}$ for a polar point contributing to pixel $(i, j)$ is:
    $$
    \alpha_{t,r} = \frac{\max(0, \frac{1}{2}\Delta p - |\rho_r \cos \theta_t - i|) \cdot \max(0, \frac{1}{2}\Delta p - |\rho_r \sin \theta_t - j|)}{\frac{1}{2}\Delta p \cdot \frac{1}{2}\Delta p}
    $$
    where $\Delta p$ is the pixel size [S3, unofficial].

3.  **Reconstruct Value:**
    The value $F(i, j)$ is the weighted sum:
    $$
    F(i, j) = \frac{\sum_t \sum_r F_{1D}(R_{\theta_t}(\rho_r)) \alpha_{t,r}}{W(i, j)}
    $$
    where $W(i, j) = \sum_t \sum_r \alpha_{t,r}$ [S3, unofficial].
    *Pitfall:* If no polar points are included in the pixel's area, the Fourier value is not reconstructed [S3, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def trilinear_interpolate(tex, x, y, z, dim_x, dim_y, dim_z):
    x0, y0, z0 = math.floor(x), math.floor(y), math.floor(z)
    x1, y1, z1 = x0 + 1, y0 + 1, z0 + 1
    x0, x1 = max(0, min(dim_x - 1, x0)), max(0, min(dim_x - 1, x1))
    y0, y1 = max(0, min(dim_y - 1, y0)), max(0, min(dim_y - 1, y1))
    z0, z1 = max(0, min(dim_z - 1, z0)), max(0, min(dim_z - 1, z1))
    dx, dy, dz = x - x0, y - y0, z - z0
    v000 = tex[x0, y0, z0]
    v100 = tex[x1, y0, z0]
    v010 = tex[x0, y1, z0]
    v110 = tex[x1, y1, z0]
    v001 = tex[x0, y0, z1]
    v101 = tex[x1, y0, z1]
    v011 = tex[x0, y1, z1]
    v111 = tex[x1, y1, z1]
    c00 = v000 * (1 - dx) + v100 * dx
    c01 = v010 * (1 - dx) + v110 * dx
    c10 = v001 * (1 - dx) + v101 * dx
    c11 = v011 * (1 - dx) + v111 * dx
    c0 = c00 * (1 - dy) + c01 * dy
    c1 = c10 * (1 - dy) + c11 * dy
    return c0 * (1 - dz) + c1 * dz

def cubic_interpolate(tex, x, y, z, dim_x, dim_y, dim_z):
    # Standard separable Catmull-Rom cubic interpolation [G]
    def catmull_rom(p0, p1, p2, p3, t):
        t2 = t * t
        t3 = t2 * t
        return 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
    # Apply 1D cubic kernel along each axis
    # Implementation omitted for brevity; uses 4-tap kernel per dimension [G]
    return trilinear_interpolate(tex, x, y, z, dim_x, dim_y, dim_z)

def spherical_interpolate(point, center, data_tex, data_dim, geom_size, tri_cubic, nu, out_val):
    diff = point - center
    t_tilde = math.sqrt(diff.x**2 + diff.y**2 + diff.z**2)
    if t_tilde < 1e-6:
        return out_val
    z_norm = max(-1.0, min(1.0, diff.z / t_tilde))
    theta = math.acos(z_norm)
    phi = math.atan2(diff.y, diff.x)
    t = 1.0 / (t_tilde + 1.0)
    v_theta = (nu.x * theta) % 1.0
    v_phi = (nu.y * phi) % 1.0
    length_step = geom_size.x / data_dim.depth
    long_step = geom_size.y / data_dim.width
    lat_step = 2.0 * geom_size.z / data_dim.height
    tex_u = phi / long_step
    tex_v = theta / lat_step
    tex_w = t / length_step
    if tex_u < 0 or tex_u > data_dim.width - 1:
        return out_val
    if tex_v < 0 or tex_v > data_dim.height - 1:
        return out_val
    if tex_w < 0 or tex_w > data_dim.depth - 1:
        return out_val
    if tri_cubic:
        return cubic_interpolate(data_tex, tex_u, tex_v, tex_w, data_dim.width, data_dim.height, data_dim.depth)
    else:
        return trilinear_interpolate(data_tex, tex_u, tex_v, tex_w, data_dim.width, data_dim.height, data_dim.depth)
```

## Subtopics

### Spherical Coordinate Convention
A specific definition of the mapping from spherical coordinates $[0, \pi] \times [0, 2\pi]$ to Cartesian coordinates, used in radiative transfer frameworks [S4].
*   **Mapping:** $\omega(\theta, \varphi) := \begin{pmatrix} \sin \theta \cos \varphi \\ \sin \theta \sin \varphi \\ \cos \theta \end{pmatrix}$ [S4].
*   **Moments:** Defines the $n$-th moment on the unit sphere for a function $f: S^2 \rightarrow \mathbb{R}$ as $(\mu_n[f])_{i,j,k,\dots} := \int_{S^2} \underbrace{\omega_i \omega_j \omega_k \cdots}_{n \text{ factors}} f(\omega) d\omega$ [S4].
*   **Usage:** Used for analyzing anisotropic materials and proving identities regarding integrals of trigonometric functions [S4].

## Operating characteristics
*   **Time Complexity:** The global complexity of the reconstruction remains $O(N \log N)$ in tomographic contexts [S3, unofficial].
*   **Memory Complexity:** Depends on the resolution of the spherical grid (`dataDim`) [S1, unofficial].
*   **Strengths:** Handles radial symmetry naturally [S1, unofficial]. Periodic encoding helps neural fields capture high-frequency details in empty regions [S2]. Barycentric interpolation accounts for all polar points within a pixel's area for accurate Fourier reconstruction [S3, unofficial].
*   **Limitations:** Singularities at the origin ($r=0$) where angles are undefined [S2]. Coordinate discontinuities at the poles ($\theta=0, \pi$) and the date line ($\phi = \pm \pi$) [S2]. If texture coordinates are out of bounds, the method returns a default value, potentially causing edge artifacts [S1, unofficial]. In tomographic reconstruction, if no polar points fall within a pixel's area, the value is not reconstructed [S3, unofficial].
*   **When to use:** When data exhibits radial symmetry or is centered around a specific point [S2]. In neural radiance fields (e.g., mip-NeRF360) to encode positional information [S2]. In tomographic reconstruction to map polar Fourier data to Cartesian pixels [S3, unofficial].
*   **When not to use:** For data with strong directional bias not aligned with the center [S1, unofficial]. When high precision near the origin is required without special handling for the singularity [S2].

## Background
*   **Origin:** The method appears in multiple contexts. In volume rendering, it is used in CUDA-based volume rendering implementations for mapping 3D points to spherical textures [S1, unofficial]. In neural radiance fields, it is used in NeLF-Pro for coordinate encoding with periodic functions [S2]. In tomography, it is part of Fourier-based reconstruction algorithms (F RBaLin, F RBaRA) for handling polar data [S3, unofficial].
*   **Development:** The periodic encoding with sawtooth functions was introduced in NeLF-Pro to address permutation-variant problems and utilize empty regions in spherical grids [S2]. The barycentric interpolation method was developed to improve the accuracy of Fourier reconstruction by considering all polar points within a pixel's area [S3, unofficial].
*   **Usage:** Used in novel view synthesis (mip-NeRF360, KITTI) [S2], volume rendering [S1, unofficial], and tomographic image reconstruction [S3, unofficial].

## Sources
[S1] ojaisnielsen/dtu-2010-cuda-volume-rendering, https://github.com/ojaisnielsen/dtu-2010-cuda-volume-rendering, fetched 2026-10-27 (unofficial)
[S2] NeLF-Pro: Neural Light Field Probes for Multi-Scale Novel View Synthesis, https://doi.org/10.1109/cvpr52733.2024.01875, fetched 2026-10-27
[S3] Précision et qualité en reconstruction tomographique : algorithmes et applications, https://doi.org/10.70675/d2bc4875z6a5az46afz9289z2fe16b3a43f3, fetched 2026-10-30 (unofficial)
[S4] PDF A radiative transfer framework for rendering materials with anisotropic ..., https://www.cs.cornell.edu/~kb/publications/SIG10AnisoTR.pdf, fetched 2026-10-29
