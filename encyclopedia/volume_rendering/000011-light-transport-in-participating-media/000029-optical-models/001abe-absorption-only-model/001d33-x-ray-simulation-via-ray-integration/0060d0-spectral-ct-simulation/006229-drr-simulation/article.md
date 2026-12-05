# DRR Simulation

Also called: Beer-Lambert DRR simulation, HADES simulation, Ray-tracing radiographic simulation, path length computation, straight-ray tracing

## Overview
DRR Simulation generates synthetic radiographic projections from volumetric data by tracing straight rays from a source through the volume to a detector plane, computing the total path length or integrated attenuation for each pixel [S1, unofficial][S2, unofficial]. It solves the problem of fast, deterministic forward projection for X-ray, neutron, or proton imaging [S2, unofficial]. It is distinguished from Monte Carlo radiography by its deterministic straight-ray integration and absence of in-code scattering computation, and from general volume rendering by its strict adherence to the Beer-Lambert attenuation law [S1, unofficial][S2, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
1.  **Volume Data:** A 3D mesh (finite-element, finite-difference, Cartesian, or unstructured hexahedral) or a set of solid-body objects (plates, spheres, CSG combinations) [S2, unofficial]. For medical applications, this is typically a CT volume converted to Hounsfield Units (HU) [S1, unofficial].
2.  **Source Parameters:** Energy spectrum (monochromatic or spectral bins), source dose (e.g., in Roentgen at 1 meter), and source position/orientation [S1, unofficial][S2, unofficial].
3.  **Detector Parameters:** Resolution ($W \times H$), radial blur function as a function of incident energy, total energy deposit and Detector Quantum Efficiency (DQE) as a function of incident energy, and camera-to-world transform (distance $d$, focal length $f$) [S1, unofficial][S2, unofficial].
4.  **Physics Data:** Linear attenuation coefficients $\mu(x)$ or cross-sections (e.g., Livermore Evaluated Photon Data Library for X-rays, Livermore Evaluated Neutron Data Library for neutrons, Letaw/Dahl for protons) [S2, unofficial].

**Outputs:**
*   A 2D radiographic image where each pixel value represents the integrated signal, accounting for attenuation, spectral weighting, blur, and DQE [S1, unofficial][S2, unofficial].

### Data Structures
*   **Volume Grid:** A 3D array or mesh structure storing material properties (density, atomic number, or HU values) at voxel centers or mesh nodes [S1, unofficial][S2, unofficial].
*   **Camera Transform Matrix ($C$):** A $4 \times 4$ matrix defining the camera pose in world coordinates [S1, unofficial]. Standard orthogonal views are defined as [S1, unofficial]:
    *   Coronal:
        $$ C_{cor} = \begin{pmatrix} 1 & 0 & 0 & 0 \\ 0 & 0 & -1 & d \\ 0 & 0 & 1 & d \\ 0 & 0 & 0 & 1 \end{pmatrix} $$
    *   Sagittal:
        $$ C_{sag} = \begin{pmatrix} 1 & 0 & 0 & 0 \\ 0 & -1 & 0 & 0 \\ 0 & -1 & 0 & 0 \\ 0 & 0 & 0 & 1 \end{pmatrix} $$
    *   Axial:
        $$ C_{ax} = \begin{pmatrix} 1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \\ 0 & 0 & 1 & d \\ 0 & 0 & 0 & 1 \end{pmatrix} $$
    *   The axial transform places the source at $z=d$ looking toward $z=0$ [S1, unofficial]. The ray direction formula implies the camera looks down the negative Z axis in its local space [S1, unofficial].
*   **Ray Buffer:** A 2D array of size $W \times H$ storing the computed path length or optical depth for each pixel [S2, unofficial].

### Steps
1.  **Preprocessing:** Convert raw pixel values to Hounsfield Units (HU) if using medical CT data: $HU = p \cdot s + b$, where $p$ is raw value, $s$ is RescaleSlope, and $b$ is RescaleIntercept [S1, unofficial]. Clip HU values to a diagnostic range (e.g., $[-1000, 400]$) and normalize [S1, unofficial].
2.  **Ray Generation:** For each pixel $(i, j)$ in the detector grid ($0 \le i < W, 0 \le j < H$):
    *   Calculate the ray direction in camera space:
        $$ \mathbf{d}_{ij} = \text{normalize}\left( \frac{i - W/2}{f}, -\frac{j - H/2}{f}, -1 \right) $$
        where $f$ is the focal length in pixels [S1, unofficial].
    *   Transform the ray origin and direction to world space using the camera transform matrix $C$ [S1, unofficial][S2, unofficial].
3.  **Path Length / Attenuation Integration:**
    *   Trace the ray through the volume mesh or grid [S2, unofficial].
    *   Compute the total path length $L$ or the integral of the linear attenuation coefficient $\mu(x)$ along the ray:
        $$ \text{Optical Depth} = \int \mu(x) \, dx $$
    *   For medical DRRs, $\mu(x)$ is approximated by summing normalized HU values along the projection direction [S1, unofficial].
    *   Store the result in the path length image for the corresponding energy bin [S2, unofficial].
4.  **Spectral Combination (if spectral source):**
    *   Repeat steps 2-3 for each energy bin in the source spectrum [S2, unofficial].
    *   Apply the Beer-Lambert law to compute transmission for each bin:
        $$ I(E) = I_0(E) \cdot \exp\left( -\int \mu(x, E) \, dx \right) $$
        where $I_0(E)$ is the incident intensity at energy $E$ [S1, unofficial][S2, unofficial].
5.  **Detector Response:**
    *   Apply the radial blur function specific to the incident energy [S2, unofficial].
    *   Weight the transmitted intensity by the Detector Quantum Efficiency (DQE) and total energy deposit for each energy bin [S2, unofficial].
    *   Sum the contributions from all energy bins to produce the final radiographic image [S2, unofficial].

### Pseudocode
```python
def simulate_drr(volume_data, camera_transform, source_spectrum, detector_params, resolution):
    """
    Simulate a DRR using straight-ray tracing and Beer-Lambert attenuation.
    
    Args:
        volume_data: 3D array or mesh with .spacing, .max_extent, and .sample(pos) methods.
        camera_transform: 4x4 matrix C defining camera pose.
        source_spectrum: List of tuples (energy_bin, intensity_0, dose_weight).
        detector_params: Object containing .focal_length, .blur_function(e), .dqe(e), .energy_deposit(e).
        resolution: Tuple (W, H).
        
    Returns:
        2D list representing the radiographic image.
    """
    W, H = resolution
    f = detector_params.focal_length
    d = camera_transform[2][3]
    final_image = [[0.0] * W for _ in range(H)]

    for energy_bin, intensity_0, dose_weight in source_spectrum:
        path_length_image = [[0.0] * W for _ in range(H)]
        for j in range(H):
            for i in range(W):
                dx = (i - W / 2.0) / f
                dy = -(j - H / 2.0) / f
                dz = -1.0
                norm = (dx*dx + dy*dy + dz*dz) ** 0.5
                ray_dir_cam = (dx/norm, dy/norm, dz/norm)

                ray_origin_world = transform_point(camera_transform, (0.0, 0.0, 0.0, 1.0))
                ray_dir_world = transform_vector(camera_transform, (ray_dir_cam[0], ray_dir_cam[1], ray_dir_cam[2], 0.0))

                optical_depth = 0.0
                step_size = volume_data.spacing
                max_steps = int(volume_data.max_extent / step_size)
                current_pos = ray_origin_world
                for _ in range(max_steps):
                    voxel_val = volume_data.sample(current_pos)
                    mu = voxel_val
                    optical_depth += mu * step_size
                    current_pos = (current_pos[0] + ray_dir_world[0]*step_size,
                                   current_pos[1] + ray_dir_world[1]*step_size,
                                   current_pos[2] + ray_dir_world[2]*step_size)
                path_length_image[j][i] = optical_depth

        transmission_image = [[intensity_0 * exp(-path_length_image[j][i]) for i in range(W)] for j in range(H)]
        blurred_image = apply_radial_blur(transmission_image, detector_params.blur_function(energy_bin))
        weight = detector_params.dqe(energy_bin) * detector_params.energy_deposit(energy_bin)
        for j in range(H):
            for i in range(W):
                final_image[j][i] += blurred_image[j][i] * weight
    return final_image

def transform_point(M, p):
    return (M[0][0]*p[0] + M[0][1]*p[1] + M[0][2]*p[2] + M[0][3],
            M[1][0]*p[0] + M[1][1]*p[1] + M[1][2]*p[2] + M[1][3],
            M[2][0]*p[0] + M[2][1]*p[1] + M[2][2]*p[2] + M[2][3],
            M[3][0]*p[0] + M[3][1]*p[1] + M[3][2]*p[2] + M[3][3])

def transform_vector(M, v):
    return (M[0][0]*v[0] + M[0][1]*v[1] + M[0][2]*v[2],
            M[1][0]*v[0] + M[1][1]*v[1] + M[1][2]*v[2],
            M[2][0]*v[0] + M[2][1]*v[1] + M[2][2]*v[2])

def apply_radial_blur(image, blur_kernel):
    H, W = len(image), len(image[0])
    blurred = [[0.0]*W for _ in range(H)]
    for j in range(H):
        for i in range(W):
            acc = 0.0
            for kj in range(len(blur_kernel)):
                for ki in range(len(blur_kernel[0])):
                    ni, nj = i + ki - len(blur_kernel[0])//2, j + kj - len(blur_kernel)//2
                    if 0 <= ni < W and 0 <= nj < H:
                        acc += image[nj][ni] * blur_kernel[kj][ki]
            blurred[j][i] = acc
    return blurred
```

### Parameters and Typical Values
*   **Resolution:** $128 \times 128$ pixels is common for training/simulation [S1, unofficial].
*   **Focal Length ($f$):** 1280 pixels (approx. $10^\circ$ Field of View) [S1, unofficial].
*   **Camera Distance ($d$):** 50.0 units [S1, unofficial].
*   **X-Ray Energy Range:** ~1 keV to 100 MeV [S2, unofficial].
*   **Neutron Energy Range:** Thermal to 30 MeV [S2, unofficial].
*   **Proton Energy Range:** ~800 MeV to ~100 GeV [S2, unofficial].
*   **Training Rays:** 49,152 per patient (3 views $\times$ 128 $\times$ 128) [S1, unofficial].

### Edge Cases and Pitfalls
*   **Scatter:** The method assumes straight rays and does not compute scattering. Real acquisitions violate the Beer-Lambert model due to scatter, which cannot be compensated by regularization alone [S1, unofficial].
*   **Calibration:** Assumes perfect geometric calibration and exact orthogonality [S1, unofficial].
*   **Source/Detector Data:** Requires accurate source and detector files (spectrum, DQE, blur) which are often only calculable via Monte Carlo simulations [S2, unofficial].
*   **Mesh Complexity:** Supports various mesh types (Cartesian, unstructured hexahedral, 2D r-z), but tracing through unstructured meshes may be computationally more expensive than Cartesian grids [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Can be performed on workstations or fast PCs/Macs [S2, unofficial].
*   **Strengths:** Fast turnaround time; supports spectral and monochromatic sources; supports complex mesh geometries and CSG operations; allows coupling with optimization algorithms for reconstruction [S2, unofficial].
*   **Limitations:** Does not model scattering; assumes perfect calibration; requires accurate input physics data (cross-sections, detector response) [S1, unofficial][S2, unofficial].
*   **When to Use:** Fast simulation of radiographic projections for NDE, medical imaging benchmarking, or as a forward model in tomographic reconstruction when scatter is negligible or handled separately [S1, unofficial][S2, unofficial].
*   **When Not to Use:** When accurate modeling of scattered radiation is critical and cannot be approximated post-hoc [S1, unofficial].

## Background
DRR Simulation via ray-tracing was developed for industrial Non-Destructive Evaluation (NDE) and medical imaging applications [S2, unofficial]. The HADES code, a prominent implementation, was developed at Lawrence Livermore National Laboratory [S2, unofficial]. It leverages the Livermore Evaluated Photon and Neutron Data Libraries for accurate cross-section data [S2, unofficial]. The method is based on the Beer-Lambert law, a fundamental principle in radiography [S1, unofficial]. It is used in codes such as XRSIM, SINDBAD, and HADES [S2, unofficial]. In medical imaging, it is used for generating synthetic projections from CT volumes for tasks like sparse-view reconstruction and NeRF training [S1, unofficial].

## Sources
[S1] Sparse-View Lung Nodule Volumetry from Digitally Reconstructed Radiographs via AReT: Anatomy-Regularized TensoRF, https://doi.org/10.48550/arxiv.2606.02639, fetched 2026-10-26 (unofficial)
[S2] Concluding Report: Quantitative Tomography Simulations and Reconstruction Algorithms, https://digital.library.unt.edu/ark:/67531/metadc1402437/?q=tomographic reconstruction, fetched 2026-10-28 (unofficial)
