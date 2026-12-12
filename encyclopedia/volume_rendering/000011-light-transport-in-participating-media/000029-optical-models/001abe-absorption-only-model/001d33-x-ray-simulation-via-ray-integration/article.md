# X-ray simulation via ray integration

Also called: X-Ray Rendering, X-ray Projection Rendering, CT Projection Rendering, ray-tracing radiography simulation, Digitally Reconstructed Radiograph, Simulated radiography

## Overview
X-ray simulation via ray integration approximates the volume rendering integral by ignoring emission and scattering, accumulating only absorption along viewing rays to produce images resembling typical X-rays [S1]. It solves the problem of generating synthetic projection data from volumetric datasets without the computational cost of full light transport, distinguishing itself from siblings like the [Prism Model](3153-prism-model.md) by relying on the Beer-Lambert law rather than geometric cross-sections [S2, unofficial]. Unlike [Absorbing Particle Rendering](9665-absorbing-particle-rendering.md), it integrates continuous density fields (such as Hounsfield Units) rather than discrete particle counts [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A volumetric dataset (e.g., CT volume) where scalar values represent X-ray absorption density or Hounsfield Units (HU) [S3, S2, unofficial]. A source position, a detector plane defined by a pixel grid and resolution, and an exposure parameter [S4, S2, unofficial].
*   **Output:** A 2D radiograph image where pixel intensity represents transmitted X-ray intensity [S1][S2, unofficial].

**Data Structures:**
*   **Volume Data:** A 3D grid of scalar values. If CT data, values are in HU [S2, S3, unofficial].
*   **Detector Grid:** 2D array of pixels $(m, n)$ where rays are traced from the source to the center of each pixel [S4, unofficial].
*   **Ray Data:** For each pixel, a ray defined by origin (source) and direction (towards pixel center) [S4, unofficial].

**Formulas:**
1.  **Linear Attenuation Coefficient ($\mu$):** Derived from Hounsfield Units (HU) assuming a single energy (typically ~70 keV) [S2, unofficial]:
    $$ \mu = \mu_{water} \times \left(1 + \frac{HU}{1000}\right) $$
    where $\mu_{water} = 0.0193 \, \text{mm}^{-1}$ at ~70 keV [S2, unofficial].
    *Note: If the input volume already stores linear attenuation coefficients directly, $\mu$ is sampled directly from the volume [S3, unofficial].*
2.  **Optical Depth Integration:** For a ray intersecting multiple objects or voxels $i$, the total optical depth $P$ is the sum of path lengths $\lambda_{i}$ weighted by the linear attenuation coefficient $\mu_i$ [S4, unofficial]:
    $$ P = \sum_i \mu_i \lambda_i $$
    In a voxel-based integration, this becomes a discrete sum over steps $k$ along the ray:
    $$ P = \sum_k \mu_k \cdot \Delta l_k $$
    where $\Delta l_k$ is the step size in millimeters [S2, S4, unofficial].
3.  **Transmitted Intensity ($I$):** The final pixel value is calculated using the Beer-Lambert law [S5, unofficial]:
    $$ I = I_0 \cdot e^{-P} $$
    where $I_0$ is the initial intensity (source output) [S2, S5, unofficial].

**Parameters:**
*   **Exposure:** A scalar multiplier applied to $I_0$ or the final intensity $I$. It represents tube output and detector gain combined, NOT radiation dose in milligrays [S2, unofficial].
*   **Step Size:** The distance between integration samples along the ray. Must be in millimeters to match the units of $\mu$ [S2, unofficial].
*   **Energy:** Implicitly fixed in the monochromatic model (e.g., 70 keV for the $\mu_{water}$ constant). No beam hardening is simulated [S2, unofficial].

**Numbered Steps:**
1.  **Initialize Detector:** Create a 2D image buffer for the detector pixels $(m, n)$ [S4, unofficial].
2.  **Iterate Pixels:** For each pixel $(m, n)$ on the detector:
    a.  **Trace Ray:** Define a ray originating from the X-ray source position and passing through the center of pixel $(m, n)$ [S4, unofficial].
    b.  **Intersect Volume:** Determine all intersections of the ray with the volume geometry or voxel grid [S4, unofficial].
    c.  **Integrate Attenuation:**
        i.  Initialize total optical depth $P = 0$.
        ii. For each segment of the ray within the volume (defined by entry and exit points or voxel steps):
            - Sample the volume value $f$ at the current position [S3, unofficial].
            - Convert $f$ to linear attenuation coefficient $\mu$ (if $f$ is HU, use $\mu = \mu_{water}(1 + f/1000)$; if $f$ is density/absorption, use $\tau(f)=f$ as identity) [S2, S3, unofficial].
            - Calculate the path length $\Delta l$ of this segment in millimeters [S2, S4, unofficial].
            - Add to optical depth: $P \leftarrow P + \mu \cdot \Delta l$ [S2, S4, unofficial].
    d.  **Compute Intensity:** Calculate $I = I_0 \cdot e^{-P}$ [S2, S5, unofficial].
    e.  **Apply Exposure:** Scale $I$ by the exposure parameter [S2, unofficial].
    f.  **Store:** Write $I$ to pixel $(m, n)$ [S1].
3.  **Return Image:** Output the 2D radiograph [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def simulate_xray(volume, source_pos, detector, exposure, mu_water=0.0193, step_size_mm=0.1):
    """
    Simulate X-ray projection using ray integration.
    
    Args:
        volume: 3D array of Hounsfield Units (HU).
        source_pos: 3D vector (x, y, z) of the X-ray source in mm.
        detector: Object containing pixel resolution (height, width) and a method to get ray direction.
        exposure: Scalar multiplier for tube output/detector gain.
        mu_water: Linear attenuation coefficient of water in mm^-1 at ~70 keV.
        step_size_mm: Integration step size in millimeters.
        
    Returns:
        2D array representing the radiograph.
    """
    height, width = detector.resolution
    image = [[0.0] * width for _ in range(height)]
    
    # Pre-calculate ray directions for all pixels
    for y in range(height):
        for x in range(width):
            pixel_center = detector.pixel_center(x, y)
            direction = normalize(pixel_center - source_pos)
            
            # 1. Trace ray and integrate attenuation
            total_optical_depth = 0.0
            
            # Determine ray bounds within the volume bounding box
            t_min, t_max = ray_aabb_intersect(source_pos, direction, volume.bbox)
            
            if t_max <= t_min:
                # Ray misses volume, full transmission (I0 normalized to 1)
                image[y, x] = exposure
                continue
                
            # 2. Discrete integration along the ray
            num_steps = int((t_max - t_min) / step_size_mm)
            
            for i in range(num_steps):
                t = t_min + i * step_size_mm
                pos = source_pos + direction * t
                
                # Check if pos is inside volume bounds
                if not point_in_bbox(pos, volume.bbox):
                    continue
                    
                # Sample volume value (HU)
                hu_value = volume.sample(pos)
                
                # Convert HU to linear attenuation coefficient
                mu = mu_water * (1.0 + hu_value / 1000.0)
                
                # Add to optical depth (exponent sum)
                total_optical_depth += mu * step_size_mm
                
            # 3. Apply Beer-Lambert Law
            intensity = exposure * exp(-total_optical_depth)
            image[y, x] = intensity
            
    return image

def normalize(v):
    mag = (v[0]**2 + v[1]**2 + v[2]**2)**0.5
    return (v[0]/mag, v[1]/mag, v[2]/mag)

def ray_aabb_intersect(origin, direction, bbox):
    # Returns (t_min, t_max) for ray vs axis-aligned bounding box
    t_min, t_max = 0.0, float('inf')
    for i in range(3):
        if direction[i] == 0:
            if origin[i] < bbox.min[i] or origin[i] > bbox.max[i]:
                return 0.0, 0.0
        else:
            t1 = (bbox.min[i] - origin[i]) / direction[i]
            t2 = (bbox.max[i] - origin[i]) / direction[i]
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
    return t_min, t_max

def point_in_bbox(point, bbox):
    return (bbox.min[0] <= point[0] <= bbox.max[0] and
            bbox.min[1] <= point[1] <= bbox.max[1] and
            bbox.min[2] <= point[2] <= bbox.max[2])
```

**Edge Cases and Pitfalls:**
*   **Unit Consistency:** The step size $\Delta l$ must be in millimeters to match the units of $\mu$ (typically $\text{mm}^{-1}$). Using pixel steps without converting to physical units breaks the physics [S2, unofficial].
*   **HU Range:** Hounsfield Units can be negative (air, fat). The formula $\mu = \mu_{water}(1 + HU/1000)$ handles this correctly, resulting in $\mu < \mu_{water}$ for negative HU [S2, unofficial].
*   **Exposure Misinterpretation:** The exposure parameter is not radiation dose. It is a gain factor. Confusing the two leads to incorrect physical interpretations [S2, unofficial].
*   **No Early Termination:** Since there is no emission and only absorption, early ray termination (common in volume rendering) is not applicable in the same way; the ray must traverse the entire volume to accumulate total attenuation [S1].
*   **Monochromatic Assumption:** The method assumes a single energy. It does not account for beam hardening, which occurs in real polychromatic X-rays [S2, unofficial].

## Subtopics

### [Hardware-Accelerated Simulated Radiography (Non-Emissive)](10237-hardware-accelerated-simulated-radiography-non-emissive.md)
A GPU-based technique that rasterizes geometric cells (hexahedra/tetrahedra) to accumulate attenuation in a P-buffer, handling unsorted overlapping geometry without front-to-back sorting.

### [Spectral CT Simulation](18242-spectral-ct-simulation.md)
Extends the basic model by integrating energy-dependent attenuation components weighted by an X-ray spectrum, applying filtration and Poisson noise to simulate beam hardening and realistic detector response.

## Operating characteristics
*   **Time Complexity:** $O(N \cdot L)$, where $N$ is the number of pixels and $L$ is the average number of integration steps or intersections per ray [S4, unofficial]. For voxel grids, $L$ depends on the volume resolution and ray length [G].
*   **Memory Complexity:** $O(V)$ for the volume data, where $V$ is the number of voxels, plus $O(N)$ for the output image [S1].
*   **Performance:** Software implementations are straightforward but can be slow for high-resolution volumes. Hardware acceleration (e.g., using P-buffers or ray tracing cores) significantly speeds up the integration process by leveraging parallel rasterization or GPU ray traversal [S1].
*   **Strengths:** Computationally efficient compared to full Monte Carlo or spectral simulations. Simple to implement [S1][S2, unofficial].
*   **Limitations:** Assumes monochromatic X-rays (no beam hardening). Ignores scatter and detector response effects. Accuracy depends on the correctness of the $\mu$-HU conversion and step size [S2, unofficial].
*   **When to Use:** Quick generation of synthetic radiographs for visualization, algorithm testing, or educational purposes where spectral effects are negligible [S2, S3, unofficial].
*   **When Not to Use:** Quantitative CT simulation requiring accurate beam hardening correction, dose calculation, or spectral analysis [S2, unofficial][S1].

## Background
The method originates from the application of the Beer-Lambert law to volume rendering, where the volume rendering integral is simplified by ignoring emission and scattering [S1][S5, unofficial]. It is closely related to the generation of Digitally Reconstructed Radiographs (DRRs) in medical imaging [S2, unofficial]. The use of Hounsfield Units to derive attenuation coefficients is standard in CT imaging, with $\mu_{water}$ values derived from empirical measurements at specific energies (e.g., 70 keV) [S2, S5, unofficial]. The technique is widely used in medical physics for treatment planning verification and educational visualization [S3, S5, unofficial].

## Sources
[S1] Interactive Volume Rendering with Ray Tracing, https://doi.org/10.2312/egst.20061055, fetched 2026-10-24
[S2] feat(body-exposure): render a DICOM series in 3D, not a description of one, https://github.com/rizkyazhar486/Panacea/pull/1585, fetched 2026-10-26 (unofficial)
[S3] Optical Models for Direct Volume Rendering - DocsLib, https://docslib.org/doc/3914352/optical-models-for-direct-volume-rendering, fetched 2026-10-27 (unofficial)
[S4] Concluding Report: Quantitative Tomography Simulations and Reconstruction Algorithms, https://digital.library.unt.edu/ark:/67531/metadc1402437/?q=tomographic reconstruction, fetched 2026-10-28 (unofficial)
[S5] Llama version of Ct Volume Rendering, https://www.flyriver.com/l/ct-volume-rendering, fetched 2026-10-29 (unofficial)
