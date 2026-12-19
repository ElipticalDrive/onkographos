# Irradiance Vector Grid

Also called: Irradiance Vertex Grid, Volumetric Vector-Based Representation

## Overview
The Irradiance Vector Grid (IVG) is a volumetric data structure for caching low-frequency indirect illumination in participating media or diffuse scenes, designed for efficient storage and GPU rendering [S1]. It stores a fixed set of irradiance vectors in a 3D grid to capture geometric and photometric robustness against local variations of geometry and reflectance [S1]. Unlike scalar irradiance caching or Christensen’s cache, which suffer from Voronoi-like artifacts or geometric dependency, IVG uses directional interpolation on a fixed axis-aligned grid to provide smooth, normal-aware indirect lighting [S1].

## How it works

### Inputs and Outputs
The method takes scene geometry for photon tracing intersections, grid dimensions $N_i \times N_j \times N_k$ defining the number of voxels per axis, a target number of photons, and the surface diffuse BRDF $\rho_D(p)$ as inputs [S1]. It outputs an Irradiance Vector Grid stored as a 3D texture array containing irradiance vectors at grid vertices, and a rendered image where indirect illumination is computed via fragment shader lookup and interpolation [S1].

### Data Structures
The grid uses an axis-aligned uniform rectangular 3D layout [S1]. Vertices are indexed as $v_{ijk}$ where $i \in [0, N_i], j \in [0, N_j], k \in [0, N_k]$ [S1]. At each vertex, six irradiance vectors are stored, one for each main direction $\delta \in \{+x, -x, +y, -y, +z, -z\}$ [S1]. For each direction $\delta$, an irradiance vector $I_{\delta}^{ijk}$ is stored [S1]. Since irradiance is spectral, one vector is stored per color channel, forming an irradiance matrix that totals 54 floating-point numbers per vertex ($3 \text{ channels} \times 6 \text{ directions} \times 3 \text{ components}$) [S1].
For GPU rendering, the data is compressed into two 16-bit 3D textures per direction, requiring 12 textures total for all six directions [S1]. A Color Vector Texture stores the magnitudes of the irradiance vectors for each color channel, with components $r = \|I_R\|$, $g = \|I_G\|$, and $b = \|I_B\|$ [S1]. A Direction Vector Texture stores the average direction of the combined irradiance, computed as $d = \frac{I_R + I_G + I_B}{\|I_R + I_G + I_B\|}$ [S1].

### Definitions and Formulas
For a point $p$ with normal $n$, the irradiance vector $I_n(p)$ is defined as [S1]:
$$ I_n(p) = \int_{\Omega_n} L(p \leftarrow \omega_i) \omega_i d\omega_i $$
where $L(p \leftarrow \omega_i)$ is incident radiance from direction $\omega_i$, $d\omega_i$ is the differential solid angle, and $\Omega_n$ is the hemisphere centered at $p$ oriented toward $n$ [S1].
The diffusely reflected radiance $L_r(p \rightarrow \omega_o)$ is calculated from the irradiance vector as [S1]:
$$ L_r(p \rightarrow \omega_o) = \frac{\rho_D(p)}{\pi} \langle I_n(p), n \rangle $$
where $\rho_D$ is the diffuse BRDF and $\langle , \rangle$ denotes a dot product [S1].
For a uniform rectangular 3D grid, the cell area $A_{\delta}$ is the area of the voxel face oriented in direction $\delta$ [S1]. For interior vertices, $A_{\delta}$ is the full voxel face area [S1]. For grid boundary vertices, $A_{\delta}$ is divided by two [S1]. For grid corner vertices, $A_{\delta}$ is divided by four [S1].

### Preprocessing: Building the Grid
The grid is built using Photon Tracing, which can leverage any existing global illumination software [S1]. The propagation follows these steps [S1]:
1. Shoot photons from light sources.
2. Use a ray tracing acceleration structure to find the closest intersection with the scene geometry [S1].
3. Propagate the photon into the Irradiance Vector Grid without performing intersection tests against the grid itself [S1].
4. When a photon traverses a voxel face, add its contribution to the irradiance vector $I_{\delta}^{ijk}$ associated with the nearest vertex $v_{ijk}$ and the direction $\delta$ provided by the face normal [S1].
5. When a photon hits scene geometry, apply classical stochastic reflection according to the local BRDF [S1].
6. After all photons are processed, normalize the vectors [S1]. For a vertex $v_{ijk}$ and direction $\delta$, let $N_{\delta}^{ijk}$ be the number of photons that have contributed to the irradiance vector at vertex $v_{ijk}$ in direction $\delta$ [S1]. The irradiance vector is computed as [S1]:
$$ I_{\delta}^{ijk} = \frac{1}{A_{\delta}} \sum_{n=1}^{N_{\delta}^{ijk}} \phi_n \omega_n $$
where $\phi_n$ is the flux contribution of the $n$-th photon and $\omega_n$ is its direction [S1].

### Rendering: Interpolation and Shading
To compute the indirect illumination for a point $p$ with normal $n$, two interpolation steps are performed [S1]:
Step 1 (Spatial Interpolation): Obtain the irradiance vector $I_{\delta}(p)$ for specific directions by spatially interpolating the vectors $I_{\delta}^{ijk}$ stored at the grid vertices surrounding $p$ [S1]. Only three out of six possible directions ($\pm x, \pm y, \pm z$) are interpolated [S1]. The choice between $+x$ and $-x$ (resp. $+y/-y$, $+z/-z$) is determined by the sign of the normal component $n_x$ (resp. $n_y, n_z$) [S1]. Trilinear or tricubic interpolation approximates satisfactory smooth results for spatial interpolation [S1].
Step 2 (Directional Interpolation): Remap the three spatially interpolated irradiance vectors ($I_x(p), I_y(p), I_z(p)$) according to the normal direction $n$ to obtain the final irradiance vector $I_n(p)$ [S1]:
$$ I_n(p) = I_x(p) n_x^2 + I_y(p) n_y^2 + I_z(p) n_z^2 $$
The reflected radiance is computed using the formula [S1]:
$$ L_r(p \rightarrow \omega_o) = \frac{\rho_D(p)}{\pi} \langle I_n(p), n \rangle $$
This value is added to the direct illumination in the fragment shader [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def propagate_photon(photon_origin, photon_direction, photon_flux, grid_dims, grid_min, voxel_size, scene_trace_func, grid):
    hit = scene_trace_func(photon_origin, photon_direction)
    while hit is not None:
        # Compute voxel coordinates from hit position
        voxel_i = int((hit.position.x - grid_min.x) / voxel_size.x)
        voxel_j = int((hit.position.y - grid_min.y) / voxel_size.y)
        voxel_k = int((hit.position.z - grid_min.z) / voxel_size.z)

        # Determine direction delta from face normal
        fx, fy, fz = abs(hit.face_normal.x), abs(hit.face_normal.y), abs(hit.face_normal.z)
        if fx >= fy and fx >= fz:
            delta_idx = 0 if hit.face_normal.x > 0 else 1
        elif fy >= fz:
            delta_idx = 2 if hit.face_normal.y > 0 else 3
        else:
            delta_idx = 4 if hit.face_normal.z > 0 else 5

        # Accumulate photon contribution to the vertex
        grid[voxel_i][voxel_j][voxel_k][delta_idx][0] += photon_flux * hit.face_normal
        grid[voxel_i][voxel_j][voxel_k][delta_idx][1] += 1

        if hit.is_surface:
            # Sample BRDF for stochastic reflection [G]
            new_direction = reflect_diffuse(hit.normal, photon_direction)
            photon_flux *= hit.albedo
            photon_origin = hit.position
            photon_direction = new_direction
            hit = scene_trace_func(photon_origin, photon_direction)
        else:
            # Continue propagation through grid without intersection tests
            hit = scene_trace_func(photon_origin, photon_direction)
    return hit

def normalize_grid(grid, grid_dims):
    for i in range(grid_dims[0] + 1):
        for j in range(grid_dims[1] + 1):
            for k in range(grid_dims[2] + 1):
                for delta_idx in range(6):
                    cell = grid[i][j][k][delta_idx]
                    if cell[1] > 0:
                        # Compute cell area A_delta based on boundary/corner status [S1]
                        boundary_count = (i == 0 or i == grid_dims[0]) + (j == 0 or j == grid_dims[1]) + (k == 0 or k == grid_dims[2])
                        if boundary_count == 0:
                            A_delta = 1.0
                        elif boundary_count == 1:
                            A_delta = 0.5
                        else:
                            A_delta = 0.25
                        # Normalize: I_delta = (1/A_delta) * sum(phi_n * omega_n) [S1]
                        cell[0] = cell[0] / A_delta

def trilinear_interpolate(grid, p, direction_idx, grid_min, voxel_size):
    # Compute normalized coordinates in grid space
    u = (p.x - grid_min.x) / voxel_size.x
    v = (p.y - grid_min.y) / voxel_size.y
    w = (p.z - grid_min.z) / voxel_size.z
    
    i0, j0, k0 = int(math.floor(u)), int(math.floor(v)), int(math.floor(w))
    i1, j1, k1 = i0 + 1, j0 + 1, k0 + 1
    u, v, w = u - i0, v - j0, w - k0
    
    # Clamp indices to grid bounds
    i0, i1 = max(0, min(i0, grid_dims[0])), max(0, min(i1, grid_dims[0]))
    j0, j1 = max(0, min(j0, grid_dims[1])), max(0, min(j1, grid_dims[1]))
    k0, k1 = max(0, min(k0, grid_dims[2])), max(0, min(k1, grid_dims[2]))
    
    # Fetch 8 corner vectors
    v000 = grid[i0][j0][k0][direction_idx][0]
    v100 = grid[i1][j0][k0][direction_idx][0]
    v010 = grid[i0][j1][k0][direction_idx][0]
    v110 = grid[i1][j1][k0][direction_idx][0]
    v001 = grid[i0][j0][k1][direction_idx][0]
    v101 = grid[i1][j0][k1][direction_idx][0]
    v011 = grid[i0][j1][k1][direction_idx][0]
    v111 = grid[i1][j1][k1][direction_idx][0]
    
    # Interpolate along x
    v00 = v000 * (1 - u) + v100 * u
    v01 = v010 * (1 - u) + v110 * u
    v10 = v001 * (1 - u) + v101 * u
    v11 = v011 * (1 - u) + v111 * u
    
    # Interpolate along y
    v0 = v00 * (1 - v) + v01 * v
    v1 = v10 * (1 - v) + v11 * v
    
    # Interpolate along z
    return v0 * (1 - w) + v1 * w

def get_irradiance_vector(p, n, grid, grid_min, voxel_size):
    # Spatial interpolation: choose direction based on sign of normal component [S1]
    I_x = trilinear_interpolate(grid, p, 0 if n.x >= 0 else 1, grid_min, voxel_size)
    I_y = trilinear_interpolate(grid, p, 2 if n.y >= 0 else 3, grid_min, voxel_size)
    I_z = trilinear_interpolate(grid, p, 4 if n.z >= 0 else 5, grid_min, voxel_size)

    # Directional interpolation [S1]
    I_n = I_x * (n.x ** 2) + I_y * (n.y ** 2) + I_z * (n.z ** 2)
    return I_n

def shade_point(p, n, rho_D, grid, grid_min, voxel_size):
    I_n = get_irradiance_vector(p, n, grid, grid_min, voxel_size)
    L_r = (rho_D / math.pi) * dot(I_n, n)
    return L_r
```

### Edge Cases and Pitfalls
*   **High-Frequency Effects:** The technique is intended only for low-frequency indirect illumination [S1]. High-frequency effects (sharp shadows, specular reflections, caustics) cause memory requirements to explode and are not captured correctly [S1]. These must be handled by other techniques (e.g., soft shadow maps, specular environment maps) [S1].
*   **Direct Access Artifacts:** Direct access to cached values (without interpolation) produces objectionable illumination patterns (Voronoi-like zones) [S1]. Spatial and directional interpolation is required to avoid this [S1].
*   **Noise:** Noise due to undersampling appears mostly on larger planes and higher frequency details such as shadows [S1]. The quality of the reconstruction directly scales with the number of photon shots [S1].
*   **Energy Leaks:** Unbiased estimation can lead to energy leaks or under-estimation of irradiance values depending on the relative geometric configuration with the grid [S1]. These artifacts are reduced by increasing the grid resolution [S1].
*   **Boundary Conditions:** The cell area $A_{\delta}$ must be correctly adjusted (divided by 2 or 4) for boundary and corner vertices to ensure correct density estimation [S1].

## Operating characteristics

**Time and Memory Complexity:**
*   **Preprocessing:** Grows mainly linearly with the number of photons, with a small overhead for increasing grid size [S1].
*   **Rendering (GPU):** Access time is constant with respect to the number of cached samples, unlike Christensen's kd-tree which is logarithmic [S1]. Complexity is pixel-dependent as interpolation occurs in the fragment stage [S1].
*   **Memory:** Low memory requirements. A 16x16x16 compressed grid requires only 288 KB [S1].

**Measured Performance:**
*   **GPU (Nvidia 7950 GTX):** A 16x16x16 compressed grid (288 KB) with a dragon model (400K triangles) achieves 91 fps with trilinear interpolation and 87 fps with tricubic interpolation at 600x600 resolution [S1].
*   **Software (Direct Illumination Scene):** With 5M photons and a 40x50x40 grid, indirect illumination computation took 51s for IVG vs 5527s for Christensen's cache [S1]. Total rendering time was 1341s vs 6618s [S1].
*   **Software (Indirect Illumination Scene):** With 80M photons and a 12x8x20 grid, IVG took 150s precomputation and 2376s reconstruction, vs 466s precomputation and 10050s reconstruction for Christensen's method [S1].
*   **Geometric Robustness:** Using the same grid (20x22x20) and photon count (8M), precomputation on low-detail geometry (24K triangles) took 58s, while high-detail geometry (2M triangles) took 180s [S1]. The resulting illuminations had less than 1% maximum pixel difference [S1].

**Strengths and Limitations:**
*   **Strengths:** Geometric robustness against local variations of normal vectors and diffuse reflectance; smoothness everywhere in the 3D scene; low memory consumption; efficient GPU implementation; constant access time [S1].
*   **Limitations:** Cannot capture high-frequency effects; noise from undersampling; potential energy leaks/under-estimation in complex geometries; requires preprocessing [S1].

**When to Use:**
*   Use for low-frequency indirect illumination in real-time rendering or software global illumination where geometric robustness and smoothness are prioritized over high-frequency detail [S1].
*   Use when scene geometry changes moderately, as the fixed grid remains robust [G].

**When Not to Use:**
*   Do not use for scenes requiring sharp shadows, specular highlights, or caustics [S1].
*   Do not use if direct access to cache is preferred (leads to artifacts) [S1].

## Background

**Origin:**
The Irradiance Vector Grid was introduced by Pacanowski, Granier, Poulin, and Schlick in 2009 [S1]. It extends the work of Pacanowski et al. [PRG+ 08, PRL+ 08] and is based on the irradiance vector concept introduced by Arvo [Arv94] [S1]. The work was published as INRIA Research Report n° 6983 [S1].

**History and Development:**
The method was developed to address the limitations of irradiance caching (geometric dependency) and radiance caching (geometry-dependent sample placement) by using a fixed 3D grid [S1]. It was designed to be easily adaptable to GPU hardware and to provide robustness against local variations of diffuse reflectance and normal vectors [S1].

**Usage:**
It is used as an efficient and high-quality caching data structure for bidirectional rendering techniques and for real-time GPU rendering engines to include global illumination effects [S1].

## Sources

[S1] Volumetric Vector-Based Representation for Indirect Illumination Caching, https://inria.hal.science/inria-00402817v1, fetched 2026-10-26
