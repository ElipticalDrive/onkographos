# 3D Texture Proxy Geometry — 3D Texture Proxy, View-Aligned Slices, 3D-Texture Volume Rendering, 3D Texture-Based Volume Rendering

Also called: 3D Texture Proxy, 3D Texture Proxy Geometry, 3D Texture-Based Volume Rendering, Direct Volume Rendering with Shading via Three-Dimensional Textures, View-Aligned Slices, Voltx

## Overview
3D Texture Proxy Geometry is a direct volume rendering method that represents the volume as a stack of parallel planes (slabs) textured with 3D texture maps, rasterized and composited using hardware-accelerated tri-linear interpolation [S4, unofficial][S8][S5, unofficial]. It solves the problem of interactive volume visualization by offloading the resampling and interpolation of volumetric data to the graphics hardware's texture mapping unit, using view-aligned proxy geometry (polygons parallel to the image plane) to traverse the volume [S1][S7, unofficial]. It differs from [Tri-linear Interpolation via LRP](913-tri-linear-interpolation-via-lrp.md) by using explicit geometric proxy planes rather than linear ray casting, and from [Shear-Warp](870-view-aligned-slicing-with-3d-textures.md) by keeping planes parallel to the projection plane (oblique to the volume) rather than aligned with volume slices, which avoids shear-warp's rotation artifacts and allows perspective projection without performance degradation [S4, unofficial][S8].

## How it works
**Inputs and Outputs:**
*   **Input:** A rectilinear volume dataset $V$ with dimensions $(n_x, n_y, n_z)$ and voxel spacings $(A_x, A_y, A_z)$. Optional: a gradient-magnitude threshold for material classification [S4, unofficial][S7, unofficial].
*   **Output:** A 2D image frame buffer [S4, unofficial].

**Data Structures:**
1.  **3D Texture Map:** Stores pre-computed color and opacity (RGBA) values, one texel per voxel [S4, unofficial]. Resolution $(N_x, N_y, N_z)$ where $N_i$ is the least power of two $\ge n_i$ [S4, unofficial].
2.  **Lookup Table (LUT):** Maps (quantized gradient index, material classification) to RGBA values [S5, unofficial]. Size is independent of volume size: $(m+1) \times g$, where $m$ is the number of materials and $g$ is the number of quantized gradients [S4, unofficial].
3.  **Proxy Geometry:** A stack of $K$ squares (polygons) parallel to the screen plane, spanning the bounding cube of the volume [S4, unofficial].

**Preprocessing:**
1.  **Classification:** For each voxel, compute the gradient magnitude and classify as 'reflecting' if near a material boundary (based on field value range and gradient) or 'ambient' otherwise [S4, unofficial].
2.  **Gradient Quantization:** Quantize gradient vectors to indices for the LUT [S4, unofficial].
3.  **LUT Construction:** For each combination of quantized gradient and material, compute color $C_p$ and opacity $A$ accounting for slab thickness $\Delta$ [S4, unofficial]:
    $$ C_p = \frac{\alpha_i (1 - e^{-\alpha \Delta})}{\alpha} $$
    $$ A = 1 - e^{-\alpha \Delta} $$
    where $\alpha_i$ is opacity per unit distance, $\alpha$ is color emission per unit distance, and $\Delta$ is slab thickness [S4, unofficial].
4.  **Texture Map Filling:** Fill the 3D texture map with pre-computed RGBA values using the LUT indices [S5, unofficial]. Large volumes are partitioned into multiple texture maps if texture memory is insufficient [S4, unofficial].

**Rendering:**
1.  **Bounding Cube:** Construct a bounding cube centered on the origin with side length $d = \sqrt{L_x^2 + L_y^2 + L_z^2}$, where $L_i = N_i A_i$ [S4, unofficial].
2.  **Plane Generation:** Generate $K$ parallel planes (squares) orthogonal to the screen-z axis, spaced to cover the bounding cube [S4, unofficial]. Default $K = d/A_z$, typically 2–4 times this value [S4, unofficial].
3.  **Texture Coordinate Transformation:** For each square, compute texture coordinates $(s,t,r)$ for its four corners [S4, unofficial]. The transformation from world space $(x,y,z)$ to texture space $(s,t,r)$ is:
    $$ (s,t,r) = (x,y,z) R^{-1} D^{-1} S T $$
    where $R$ is the view rotation matrix, $D$ is uniform scale by $d$, $S$ is non-uniform scale by $(d/L_x, d/L_y, d/L_z)$, and $T$ is translation by $(\frac{1}{2}n_x/N_x, \frac{1}{2}n_y/N_y, \frac{1}{2}n_z/N_z)$ [S4, unofficial]. Rotation must precede non-uniform scaling to avoid shearing distortion [S4, unofficial].
4.  **Clipping:** Use six programmable world-space clipping planes at the volume faces to discard fragments outside the volume [S4, unofficial].
5.  **Rasterization and Blending:** Render squares back-to-front [S4, unofficial]. Hardware interpolates texture coordinates; out-of-range coordinates interpolate to in-range values only within the volume [S4, unofficial]. Fragments sample the 3D texture via tri-linear interpolation [S6, unofficial]. Blend using back-to-front equation:
    $$ C_{dst} = (1 - \alpha_{src})C_{dst} + \alpha_{src}C_{src} $$
    $$ \alpha_{dst} = (1 - \alpha_{src})\alpha_{dst} + \alpha_{src} $$
    [S6, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_volume_proxy_geometry(volume_data, view_rotation_matrix, num_planes):
    # Preprocessing (done once or when classification/lighting changes)
    # 1. Classify voxels and quantize gradients
    voxel_materials = classify_voxels(volume_data)  # Returns material index per voxel
    gradient_indices = quantize_gradients(volume_data)  # Returns quantized gradient index per voxel
    
    # 2. Build Lookup Table (LUT)
    # LUT maps (material, gradient_index) -> (color, opacity)
    lut = build_lut(voxel_materials, gradient_indices, volume_data)
    
    # 3. Fill 3D Texture Map
    Nx, Ny, Nz = next_power_of_two(volume_data.resolution)
    texture_map = create_3d_texture(lut, Nx, Ny, Nz)
    
    # Setup Geometry & Transformation
    Lx, Ly, Lz = compute_volume_dimensions(volume_data, Nx, Ny, Nz)
    d = math.sqrt(Lx**2 + Ly**2 + Lz**2)
    
    # Transformation matrices (applied to vertex coordinates)
    # D_inv: uniform scale by 1/d
    # S: non-uniform scale by (d/Lx, d/Ly, d/Lz)
    # T: translation by (0.5*nx/Nx, 0.5*ny/Ny, 0.5*nz/Nz)
    # Order: R_inv -> D_inv -> S -> T
    R_inv = view_rotation_matrix.inverse()
    
    # Clipping planes setup (handled by GPU state)
    
    # Rendering Loop
    for plane_idx in range(num_planes):
        # Compute plane z in screen space (centered on origin, spanning -d/2 to d/2)
        z_screen = compute_plane_z(plane_idx, d, num_planes)
        
        # Generate square vertices in world space
        vertices = generate_square_vertices(d, z_screen)
        
        # Transform vertices to texture space
        for v in vertices:
            # Apply inverse rotation
            v.xyz = R_inv @ v.xyz
            # Apply uniform scale inverse
            v.xyz = v.xyz / d
            # Apply non-uniform scale
            v.xyz = v.xyz * [d/Lx, d/Ly, d/Lz]
            # Apply translation
            v.xyz = v.xyz + [0.5 * volume_data.nx / Nx, 0.5 * volume_data.ny / Ny, 0.5 * volume_data.nz / Nz]
            v.tex_coords = v.xyz
            
        # GPU rasterizes square with 3D texture map and blends back-to-front

# Helper definitions (standard operations)
def classify_voxels(vol): return [classify(v) for v in vol]
def quantize_gradients(vol): return [quantize(v.grad) for v in vol]
def build_lut(materials, gradients, vol): return { (m, g): compute_color_opacity(m, g, vol) for m in materials for g in gradients }
def create_3d_texture(lut, Nx, Ny, Nz): return allocate_3d_texture(Nx, Ny, Nz, lut)
def compute_volume_dimensions(vol, Nx, Ny, Nz): return [Nx*vol.Ax, Ny*vol.Ay, Nz*vol.Az]
def next_power_of_two(res): return [2**math.ceil(math.log2(n)) for n in res]
def compute_plane_z(idx, d, K): return -d/2 + (idx + 0.5) * (d / K)
def generate_square_vertices(d, z): return [( -d/2, -d/2, z), ( d/2, -d/2, z), ( d/2,  d/2, z), ( -d/2,  d/2, z)]
```

## Subtopics

### [Discontinuous Displacement Mapping for Volume Graphics](10637-discontinuous-displacement-mapping-for-volume-graphics.md)
Discontinuous Displacement Mapping deforms a proxy scene geometry (typically a bounding box) using a 3D displacement texture to sample an original object texture, handling discontinuities such as cuts and fractures via an alpha mask to prevent interpolation artifacts. It differs from standard displacement mapping by explicitly modeling discontinuities through a separate alpha channel and transforming normals at cut boundaries to maintain correct lighting, enabling real-time effects like fracturing, slicing, and deforming.

### Volume Assembly via Texture Scaling
An approach to assemble different resolution buffers into the entire volume by mapping each subvolume to the same full-screen stack of view-aligned proxy geometry, scaling and translating the texture to place it correctly [S10]. It uses normalized offset points $p=(p_x, p_y, p_z)$ and $q=(q_x, q_y, q_z)$ to compute translation vectors, with actual dimensions derived from $dx = q_x - p_x$, etc. [S10].

## Operating characteristics
*   **Time Complexity:** Preprocessing (classification/LUT) is $O(V)$ where $V$ is volume size, but involves only integer operations [S4, unofficial]. Rendering time is dominated by the number of planes $K$ and resolution [S3, unofficial][S4, unofficial]. Rendering times were measured on SGI Reality Engine II with 2MB 3D texture hardware; times without directional lighting are about 10 times faster [S4, unofficial][S8].
*   **Memory Complexity:** Requires $O(N_x N_y N_z)$ for the 3D texture map [S4, unofficial]. Large volumes require partitioning into multiple texture maps, limited by hardware texture memory (e.g., 2MB on SGI Reality Engine) [S4, unofficial].
*   **Performance:** Interactive rates achievable for volumes up to $\sim 256^3$ [S3, unofficial]. The number of planes can be adjusted at runtime and is automatically reduced during rotation to maintain interactive rates [S1]. Performance is less sensitive to rotation than shear-warp, but perspective projection causes irregular sampling and up to 14% error in slab thickness estimation for large windows [S4, unofficial][S8].
*   **Strengths:** Simple implementation, leverages standard 3D texture hardware, supports perspective and stereo views without performance penalty, robust to rotation [S4, unofficial].
*   **Limitations:** Aliasing from discontinuous transfer functions, inaccuracies from interpolating pre-computed color (not raw data) with nonlinear transfer functions, high geometric cost for large numbers of planes, perspective artifacts [S4, unofficial][S6, unofficial][S8].

## Background
Introduced by Cullip and Neumann in 1993 [CN94] and improved by Cabral et al. in 1994 [CCF94] to exploit 3D texture interpolation [S3, unofficial]. The specific implementation "Voltx" by Van Gelder and Kim was described in 1996/1997 [S4, unofficial][S8]. It was implemented on Silicon Graphics Reality Engine II hardware [S4, unofficial][S8].

## Sources
[S1] Volume visualization and exploration through flexible transfer function design, https://doi.org/10.1016/j.cag.2008.04.004, fetched 2026-10-27
[S2] Structural focus+context rendering of multiclassified volume data, http://hdl.handle.net/2117/86811, fetched 2026-10-26 (unofficial)
[S3] Représentation et algorithmes pour l'exploration interactive de volumes procéduraux étendus et détaillés, https://inria.hal.science/inria-00598406v1, fetched 2026-10-26 (unofficial)
[S4] NASA Technical Reports Server (NTRS) 19970021689: Direct Volume Rendering with Shading via Three-Dimensional Textures, https://archive.org/details/NASA_NTRS_Archive_19970021689, fetched 2026-10-26 (unofficial)
[S5] NASA Technical Reports Server (NTRS) 19970022121: Direct Volume Rendering with Shading via Three-Dimensional Textures, https://archive.org/details/NASA_NTRS_Archive_19970022121, fetched 2026-10-26 (unofficial)
[S6] [PDF] Acceleration Techniques for GPU-based Volume Rendering, https://www.cs.cit.tum.de/fileadmin/w00cfj/cg/Research/Publications/2003/Acceleration_Techniques_for_GPU-based_Volume_Rendering/vis03-rc.pdf, fetched 2026-10-26 (unofficial)
[S7] Hardware-Accelerated Volume Rendering, https://vcg.seas.harvard.edu/publications/20040101-hardware-accelerated-volume-rendering/paper, fetched 2026-10-27 (unofficial)
[S8] Direct Volume Rendering with Shading via Three- ..., https://www.cg.tuwien.ac.at/~bruckner/ss2004/seminar/A1a/VanGelder1996%20-%20Direct%20Volume%20Rendering%20with%20Shading%20via%20Three-Dimensional%20Textures.pdf, fetched 2026-10-28
[S9] o,,ect Volume Rendering with Shading via Three- ..., https://ntrs.nasa.gov/api/citations/19970021689/downloads/19970021689.pdf?attachment=true, fetched 2026-10-29 (unofficial)
[S10] Giga-Scale Multiresolution Volume Rendering on Distributed Display Clusters, https://doi.org/10.1007/978-3-642-19641-6_10, fetched 2026-10-26
