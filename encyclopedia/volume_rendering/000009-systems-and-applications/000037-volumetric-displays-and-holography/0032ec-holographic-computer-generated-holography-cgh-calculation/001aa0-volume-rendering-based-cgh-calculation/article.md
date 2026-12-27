# Volume Rendering based CGH Calculation

Also called: Direct volume rendering method for holograms, Approximate Volume Rendering Based CGH Calculation, Approximate Volume Rendering Based CGH Calculation with Elemental Holograms, Approximate volume rendering based CGH calculation method with elemental holograms

## Overview
Volume Rendering based CGH Calculation generates Computer-Generated Holograms (CGH) for 3D volume data by treating voxels as transparent objects with diffuse reflection properties [S3, unofficial]. Unlike Maximum Intensity Projection (MIP) methods which only display objects with maximum voxel values, this approach simulates light propagation from a source to the voxel, diffuse reflection at the voxel, and propagation from the voxel to the viewpoint, allowing for the generation of clear holograms for transparent and multi-layer objects [S3, unofficial]. It serves as an alternative to polygon-based methods, offering superior detail for volumetric data at the cost of significantly higher computational complexity [S3, unofficial].

## How it works
The method calculates the complex amplitude at the hologram plane by summing contributions from all voxels, modeled as point light sources after rendering [S3, unofficial]. The process involves initializing voxel properties, simulating light transport with attenuation and diffuse reflection, and finally computing the holographic interference pattern [S3, unofficial].

### Inputs and Outputs
*   **Inputs:**
    *   Volume data grid of size $M \times M \times M$ (or general dimensions), where each voxel $i$ has a scalar value $I_i$ [S3, unofficial].
    *   Color map and Alpha ($\alpha$) map definitions [S3, unofficial].
    *   Light source position and intensity $I_{d0}$ [S3, unofficial].
    *   Viewpoint position (for the standard method) [S3, unofficial].
    *   Wavelength $\lambda$ and wavenumber $k = 2\pi/\lambda$ [G].
*   **Outputs:**
    *   Complex amplitude distribution $\mu(\xi, \eta)$ for each pixel $(\xi, \eta)$ on the hologram plane [S3, unofficial].

### Data Structures
*   **Voxel Array:** Stores $R, G, B, \alpha$ for each voxel [S3, unofficial].
*   **Hologram Plane:** 2D grid of complex numbers [G].
*   **Elemental Holograms (Approximate Method):** A subset of the hologram plane, where each elemental hologram is represented by its center pixel for propagation calculations [S3, unofficial].

### Steps

1.  **Initialize Color and Opacity:**
    For each voxel $x$ with value $I_x$, calculate its color components $C_x$ (where $C \in \{R, G, B, \alpha\}$) using linear interpolation on the provided maps [S3, unofficial]:
    $$ C_x = C_3 - (C_3 - C_2) \frac{I_3 - I_x}{I_3 - I_2} $$
    where $C_2, C_3$ are known parameters of the color/alpha map at endpoints with voxel values $I_2, I_3$ [S3, unofficial].

2.  **Light Propagation to Voxel (Attenuation):**
    For a voxel $eli$, calculate the incident light intensity $I_{di}$ from the light source [S3, unofficial]. Light attenuates as it passes through preceding voxels $j$ along the path [S3, unofficial]:
    $$ I_{di} = I_{d0} \prod_{j=0} (1 - \alpha_j) $$
    where $I_{d0}$ is the source intensity and $\alpha_j$ is the opacity of voxel $j$ [S3, unofficial].

3.  **Diffuse Reflection Calculation:**
    Calculate the reflected light intensity $I_{ri}$ using the Lambertian reflection model [S3, unofficial]:
    $$ I_{ri} = k_{di} I_{di} \max(0, \mathbf{L} \cdot \mathbf{N}) $$
    where:
    *   $k_{di}$ is the ratio of Lambert light [S3, unofficial].
    *   $\mathbf{L}$ is the unit vector pointing from the voxel to the light source [S3, unofficial].
    *   $\mathbf{N}$ is the normal unit vector, derived from the gradient of the $\alpha$ map in $x, y, z$ directions [S3, unofficial].

4.  **Light Propagation to Viewpoint (Attenuation):**
    Calculate the final reflected light intensity $I_{rLi}$ reaching the viewpoint from voxel $eli$ [S3, unofficial]. Light attenuates through subsequent voxels $j$ between the voxel and the viewpoint [S3, unofficial]:
    $$ I_{rLi} = I_{ri} \prod_{j=i+1} (1 - \alpha_j) $$
    Note: $I_{di}$ and $I_{ri}$ are independent of the viewpoint direction, but $I_{rLi}$ must be recalculated for each viewpoint [S3, unofficial].

5.  **CGH Calculation (Point Light Source Method):**
    Treat each voxel as a point light source [S3, unofficial]. The complex amplitude $\mu_i(\xi, \eta)$ contributed by voxel $i$ at hologram pixel $(\xi, \eta)$ is [S3, unofficial]:
    $$ \mu_i(\xi, \eta) = \frac{\sqrt{I_{rLi}}}{r_i} \exp(-j k r_i) $$
    where $r_i$ is the distance from voxel $i$ to the hologram pixel [G]. The total complex amplitude $U_h(\xi, \eta)$ is the superposition of all voxels:
    $$ U_h(\xi, \eta) = \sum_{i=1}^{M} \mu_i(\xi, \eta) $$

6.  **Approximate Calculation with Elemental Holograms (Optional Optimization):**
    To reduce computation, divide the hologram plane into $N_e$ elemental holograms [S3, unofficial]. For each elemental hologram $k$, use only the center pixel to represent the entire elemental hologram for the final light propagation calculation [S3, unofficial]. The amplitude for elemental hologram $k$ is $I_{ek_{rLi}}$ [S3, unofficial]. The complexity is reduced from $O(M^2 N)$ to $O(M^2 N_e)$ for the propagation step [S3, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import cmath

def volume_rendering_cgh(volume_data, color_map, alpha_map, light_source_pos, light_source_intensity, viewpoint_pos, wavelength, hologram_plane):
    """
    Calculate CGH using Volume Rendering based method.
    
    Args:
        volume_data: 3D array of voxel values I, shape (Mx, My, Mz).
        color_map: function(I) -> (R, G, B)
        alpha_map: function(I) -> alpha
        light_source_pos: 3D vector (Lx, Ly, Lz)
        light_source_intensity: float, I_d0
        viewpoint_pos: 3D vector (Vx, Vy, Vz)
        wavelength: float, lambda
        hologram_plane: 2D array of complex numbers, shape (H, W)
        
    Returns:
        hologram_plane: Complex amplitude distribution.
    """
    k = 2.0 * math.pi / wavelength
    Mx, My, Mz = volume_data.shape
    voxel_list = []

    # Pre-calculate voxel properties and positions
    for iz in range(Mz):
        for iy in range(My):
            for ix in range(Mx):
                val = volume_data[ix, iy, iz]
                R, G, B = color_map(val)
                alpha = alpha_map(val)
                pos = (ix, iy, iz)
                voxel_list.append({'pos': pos, 'R': R, 'G': G, 'B': B, 'alpha': alpha, 'val': val})

    # Step 2-4: Light Transport for each voxel
    voxel_contributions = []
    for v in voxel_list:
        pos = v['pos']
        alpha = v['alpha']

        # Step 2: Light Propagation to Voxel (Attenuation)
        I_di = light_source_intensity * ray_march_attenuation(light_source_pos, pos, volume_data, alpha_map)

        # Step 3: Diffuse Reflection
        N = compute_alpha_gradient(pos, volume_data, alpha_map)
        L = normalize(subtract(light_source_pos, pos))
        k_di = 1.0
        dot_val = max(0.0, dot(L, N))
        I_ri = k_di * I_di * dot_val

        # Step 4: Light Propagation to Viewpoint (Attenuation)
        I_rLi = I_ri * ray_march_attenuation(pos, viewpoint_pos, volume_data, alpha_map)

        voxel_contributions.append({'pos': pos, 'intensity': I_rLi})

    # Step 5: CGH Calculation
    H, W = hologram_plane.shape
    for y in range(H):
        for x in range(W):
            pixel_pos = (x, y, 0.0)
            total_amplitude = complex(0.0, 0.0)
            for vc in voxel_contributions:
                v_pos = vc['pos']
                I_rLi = vc['intensity']
                r_i = distance(v_pos, pixel_pos)
                if r_i == 0: r_i = 1e-6
                phase = k * r_i
                amplitude = math.sqrt(I_rLi) / r_i
                complex_contrib = amplitude * cmath.exp(-1j * phase)
                total_amplitude += complex_contrib
            hologram_plane[y, x] = total_amplitude

    return hologram_plane

def subtract(a, b): return (a[0]-b[0], a[1]-b[1], a[2]-b[2])
def add(a, b): return (a[0]+b[0], a[1]+b[1], a[2]+b[2])
def dot(a, b): return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
def normalize(v):
    mag = math.sqrt(dot(v, v))
    return (v[0]/mag, v[1]/mag, v[2]/mag) if mag > 0 else (0.0, 0.0, 0.0)
def distance(a, b):
    return math.sqrt(dot(subtract(a, b), subtract(a, b)))
def scale(v, s): return (v[0]*s, v[1]*s, v[2]*s)

def compute_alpha_gradient(pos, volume_data, alpha_map):
    ix, iy, iz = pos
    Mx, My, Mz = volume_data.shape
    def get_alpha(x, y, z):
        x = max(0, min(x, Mx-1))
        y = max(0, min(y, My-1))
        z = max(0, min(z, Mz-1))
        return alpha_map(volume_data[x, y, z])
    dx = get_alpha(ix+1, iy, iz) - get_alpha(ix-1, iy, iz)
    dy = get_alpha(ix, iy+1, iz) - get_alpha(ix, iy-1, iz)
    dz = get_alpha(ix, iy, iz+1) - get_alpha(ix, iy, iz-1)
    return normalize((dx, dy, dz))

def ray_march_attenuation(start, end, volume_data, alpha_map):
    # Discrete approximation of the product formula over the ray path [G]
    steps = max(1, int(math.sqrt(sum((end[i]-start[i])**2 for i in range(3))) * 10))
    if steps == 0: return 1.0
    attenuation = 1.0
    for t in range(steps + 1):
        frac = t / steps
        curr = add(start, scale(subtract(end, start), frac))
        ix, iy, iz = int(curr[0]), int(curr[1]), int(curr[2])
        if 0 <= ix < volume_data.shape[0] and 0 <= iy < volume_data.shape[1] and 0 <= iz < volume_data.shape[2]:
            alpha = alpha_map(volume_data[ix, iy, iz])
            attenuation *= (1.0 - alpha)
    return attenuation
```

### Parameters
*   **Wavelength ($\lambda$):** Determines the wavenumber $k$ [G].
*   **Color/Alpha Maps:** Define the mapping from voxel intensity to RGB and opacity [S3, unofficial].
*   **Number of Viewpoints ($n$):** The method calculates intensity for each voxel and each viewpoint [S3, unofficial].
*   **Number of Elemental Holograms ($N_e$):** Used in the approximate method [S3, unofficial]. If $N_e$ is small relative to $N$, calculation time is greatly shortened [S3, unofficial].

### Edge Cases and Pitfalls
*   **Computational Complexity:** The calculation amount is very large, making the method computationally expensive compared to polygon-based or MIP-based methods [S3, unofficial].
*   **Precision:** Attenuation products $\prod (1-\alpha_j)$ can underflow if many semi-transparent voxels are traversed [G].
*   **Boundary Conditions:** Ray marching must handle voxels outside the volume grid gracefully [G].

## Subtopics

### [View Volume Transformation Based Layered Method](12609-view-volume-transformation-based-layered-method.md)
A layered rendering method for generating computer-generated holograms (CGH) of 3D objects that uses view volume transformation to avoid shape distortion and size deviation in the reconstructed image, preserving the real size of the original model. Unlike conventional layer-based methods where sampling pitch in Fresnel diffraction is proportional to reconstruction distance (causing inconsistent sizes), this method preserves the real size of the original model.

### [View Volume Transformation Based Layered Method](12609-view-volume-transformation-based-layered-method.md)
A calculating method that generates a 3D hologram by encoding 2D projection images of an object captured from multiple angles. Method 1 adds inclination factors to each 2D projection image, conducts an integral calculation, uses the integrals as pixel values for corresponding points in the projection image, and combines pixel values to form the hologram. Method 2 transforms 2D projection images into 2D spectral matrices via Fourier transform, combines all 2D matrices into a 3D matrix, extracts a 2D matrix indicating 3D characteristics by analyzing the functional expression of the optical field distribution, and encodes the 2D matrix to obtain the hologram.

## Operating characteristics
*   **Time Complexity:**
    *   Incident light calculation: $O(M^2)$ [S3, unofficial].
    *   Reflected light calculation: $O(M)$ [S3, unofficial].
    *   Final light propagation: $O(M^2 \cdot N_e)$ for the approximate method with elemental holograms, or $O(M^2 \cdot N)$ for the standard method [S3, unofficial].
    *   Total CGH calculation complexity: $O(M \cdot N)$ for the standard method, or $O(M^2 \cdot N)$ for the approximate method [S3, unofficial].
*   **Memory Complexity:** Proportional to the number of voxels $M$ and hologram pixels $N$ [G].
*   **Measured Performance:** In experiments, the proposed method took 24.3 hours for rendering and 3.8 minutes for CGH calculation, compared to 1.5 seconds/0.3 seconds for polygon-based and 0.2 seconds/0.6 seconds for MIP-based methods [S3, unofficial]. The approximate method with elemental holograms reduced rendering time to 3.6 hours and CGH calculation to 3.7 minutes [S3, unofficial].
*   **Strengths:** Generates clear holograms for transparent and multi-layer objects; better detail than polygon-based methods [S3, unofficial].
*   **Limitations:** Extremely high computational cost; requires special lighting conditions for reconstruction (point monochrome light source at a specific angle) [S1, unofficial].

## Background
Holography is a form of lensless photography based on the recording of amplitude and phase of light illuminating an object [S1, unofficial]. Computed holograms are created by calculating the interference pattern and recording it on film [S1, unofficial]. However, output devices often cannot transfer the pattern to film at the required resolution, and fully computed holograms are difficult and expensive to record [S1, unofficial]. This method was proposed to address the limitations of MIP-based methods, which only show objects with maximum voxel values, by applying direct volume rendering with transparency and diffuse reflection [S3, unofficial].

## Sources
[S1] Volumetric rendering of medical data : applications to stereotactic neurosurgery planning, https://doi.org/10.82308/10070, fetched 2026-10-26 (unofficial)
[S2] Colour volumetric display based on holographic-laser-excited graphics using drawing space separation, https://www.youtube.com/watch?v=W-CbMq23NKk, fetched 2026-10-28
[S3] Holographic display method for volume data by volume rendering, https://www.researchgate.net/publication/330223296_Holographic_display_method_for_volume_data_by_volume_rendering, fetched 2026-10-27 (unofficial)
[S4] Principle and Outlook of Holography, https://doi.org/10.2991/icmmita-16.2016.54, fetched 2026-10-26
