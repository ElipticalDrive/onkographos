# True 3D Hologram Calculation

Also called: Fresnel holography with phase correction

## Overview
True 3D Hologram Calculation generates computer-generated holograms (CGH) for volumetric scenes by treating scene elements as point sources located at their actual 3D coordinates, rather than projecting them onto a single focal plane [S1]. It solves the problem of depth inconsistency in phase-only holographic displays by applying a specific phase correction to each object point, ensuring that the resulting wavefront remains smooth and consistent across the hologram plane [S1]. It differs from [Holographic Stereogram](7067-holographic-stereogram.md) and [Layer-Based Holographic Algorithm](13372-layer-based-holographic-algorithm.md) by preserving continuous depth cues without discretizing the scene into discrete layers or stereoscopic pairs, and from [Point-Cloud Based CGH Calculation](13819-point-cloud-based-cgh-calculation.md) by explicitly incorporating a phase correction term to mitigate noise caused by rapid phase variations in true 3D configurations [S1].

## How it works
**Inputs:**
*   Scene geometry represented as a point cloud $O = \{o_i\}$, where each $o_i$ is a 3D position vector $(x_i, y_i, z_i)$ [S1].
*   Hologram plane parameters: width $W$, height $H$, pixel pitch $p$, and wavelength $\lambda$ [G].
*   Viewer eye position $E$ (used for culling and sub-hologram centering) [S1].

**Outputs:**
*   Complex amplitude distribution $U_h(x,y)$ on the hologram plane, typically quantized to phase values $[0, 2\pi]$ for phase-only Spatial Light Modulators (SLMs) [S1, S2].

**Data Structures:**
*   **Point Cloud:** List of objects with fields: `position` (vec3), `amplitude` (float), `initial_phase` (float) [S1, G].
*   **Hologram Plane:** 2D array of complex numbers or phase values, size $W \times H$ [G].
*   **Sub-hologram Center:** For each object point $o_i$, a 2D coordinate $pc_{o_i}$ representing the center of its contribution region on the hologram plane [S1].

**Steps:**

1.  **Point Cloud Generation:** Form a point cloud from the viewer's eye position using color and depth buffers from the rendering pipeline. Cull occluded points to retain only visible surface points [S1].
2.  **Initialization:** Initialize the hologram plane complex amplitude $U_h(x,y)$ to zero for all pixels $(x,y)$ [G].
3.  **Wavefield Superposition:** For each visible object point $o_i$ in the point cloud:
    a.  Calculate the distance $r_i(x,y)$ from $o_i$ to each hologram pixel $(x,y)$:
        $$ r_i(x,y) = \sqrt{(x - x_i)^2 + (y - y_i)^2 + z_i^2} $$
        where $(x_i, y_i, z_i)$ are the coordinates of $o_i$ relative to the hologram plane center, and $z_i$ is the depth [S1, G].
    b.  Calculate the wavenumber $k = 2\pi/\lambda$ [G].
    c.  Calculate the corrected object phase $\phi_{o_i}$ using the formula:
        $$ \phi_{o_i} = -\frac{2\pi}{\lambda} \left( k |pc_{o_i} - o_i| - |o_i|k + k |pc_{o_i} - o_i| \right) $$
        where $pc_{o_i}$ corresponds to the center point of the sub-hologram of object point $o_i$ [S1]. This correction ensures the object phase remains consistent across the hologram plane, avoiding poor results caused by widely varying phase in true 3D configurations [S1].
    d.  Calculate the contribution of point $o_i$ to pixel $(x,y)$:
        $$ U_i(x,y) = A_i \exp\left(i (k r_i(x,y) + \phi_{o_i})\right) $$
        where $A_i$ is the amplitude of point $o_i$ [S1, G].
    e.  Add $U_i(x,y)$ to $U_h(x,y)$:
        $$ U_h(x,y) \leftarrow U_h(x,y) + U_i(x,y) $$
4.  **Quantization:** Convert the complex amplitude $U_h(x,y)$ to a phase-only representation $\Phi(x,y) = \arg(U_h(x,y))$ or use a double-phase method to utilize the full device phase range $> 2\pi$ to avoid errors in phase wrapping [S1].

**Parameters:**
*   $\lambda$: Wavelength of reconstruction light. The sources describe implementations using a He-Ne laser [S2].
*   $p$: Pixel pitch of the SLM [G].
*   $pc_{o_i}$: Center point of the sub-hologram for object point $o_i$. This is typically the projection of $o_i$ onto the hologram plane along the optical axis or the viewer's line of sight [S1].

**Edge Cases and Pitfalls:**
*   **Phase Variation:** Using a constant object phase $\phi_o$ for true 3D holograms results in widely varying object phase at the hologram plane, producing poor results with high noise [S1]. The correction formula is essential for depth-varying scenes [S1].
*   **Occlusion:** Failure to cull occluded points leads to ghosting and incorrect depth perception [S1].
*   **Intra-pupil Effects:** The method assumes a single viewpoint per eye and does not account for intra-pupil view-dependent effects (e.g., specular highlights changing across the pupil), which may cause artifacts [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def true_3d_hologram_calculation(points, hologram_width, hologram_height, pixel_pitch, wavelength, eye_position):
    """
    Calculate a true 3D hologram using Fresnel propagation with phase correction.
    
    Args:
        points: List of dicts with keys 'x', 'y', 'z', 'amplitude'. Coordinates in meters.
        hologram_width: Width of hologram in pixels.
        hologram_height: Height of hologram in pixels.
        pixel_pitch: Pitch of SLM pixels in meters.
        wavelength: Wavelength of light in meters.
        eye_position: 3D tuple (x, y, z) of the viewer's eye position in meters.
        
    Returns:
        hologram_phase: 2D numpy array of phase values in radians [0, 2*pi).
    """
    k = 2 * np.pi / wavelength
    h_x = np.arange(hologram_width) * pixel_pitch
    h_y = np.arange(hologram_height) * pixel_pitch
    H, W = hologram_height, hologram_width
    
    # Create meshgrid for hologram plane coordinates
    x_h, y_h = np.meshgrid(h_x - (W-1)*pixel_pitch/2, h_y - (H-1)*pixel_pitch/2)
    
    # Initialize complex amplitude
    U_h = np.zeros((H, W), dtype=np.complex128)
    
    for p in points:
        ox, oy, oz = p['x'], p['y'], p['z']
        amp = p['amplitude']
        
        # Calculate distance from point to each hologram pixel
        dx = x_h - ox
        dy = y_h - oy
        dz = -oz  # Hologram plane at z=0
        r = np.sqrt(dx**2 + dy**2 + dz**2)
        
        # Calculate sub-hologram center pc_o via perspective projection from eye
        ex, ey, ez = eye_position
        vx, vy, vz = ox - ex, oy - ey, oz - ez
        if abs(vz) < 1e-9:
            continue
        t = -ez / vz
        pc_x = ex + t * vx
        pc_y = ey + t * vy
        
        # Calculate corrected object phase phi_o
        dist_pc_o = np.sqrt((ox - pc_x)**2 + (oy - pc_y)**2 + (oz - 0)**2)
        dist_o = np.sqrt(ox**2 + oy**2 + oz**2)
        
        # Formula from [S1]: phi_o = -(2*pi/lambda) * (k * |pc_o - o| - |o|k + k * |pc_o - o|)
        phase_correction_term = k * dist_pc_o - dist_o * k + k * dist_pc_o
        phi_o = - (2 * np.pi / wavelength) * phase_correction_term
        
        # Calculate wavefield contribution
        phase = k * r + phi_o
        U_i = amp * np.exp(1j * phase)
        
        U_h += U_i
        
    # Quantize to phase-only
    hologram_phase = np.angle(U_h)
    return hologram_phase
```

## Subtopics

### [Holographic Defocus Blur Matching](15055-holographic-defocus-blur-matching.md)
Holographic Defocus Blur Matching calculates the maximum propagation distance $\Delta z$ and the diameter of the blur circle $CoC_{eye}$ in display pixels to ensure holographic defocus matches the optical defocus blur of the human eye. It sets apart from sibling methods by linking SLM and lens array constraints to physiological pupil limits, allowing for the determination of rendering camera aperture sizes that produce perceptually correct depth cues.

### [Longitudinally Engineered Metasurface for 3D Vectorial Holography](18693-longitudinally-engineered-metasurface-for-3d-vectorial-holog.md)
This method achieves full 3D vectorial holography by decomposing a target 3D optical field into an array of quasi-non-diffracting beams with independently programmable axial intensity and polarization profiles. Unlike conventional SLM-based approaches restricted to 2D vectorial holography, it coordinates amplitude, depth, and polarization modulation across an entire volume using longitudinally engineered beam arrays.

### [Aberration-Space Holography](20632-aberration-space-holography.md)
Aberration-space holography is a CGH technique that simultaneously corrects spatially varying (anisoplanatic) aberrations across an entire Nyquist-limited volume or field of view. It combines individual propagation kernels—each tailored to negate local aberration at a specific target point—into a single SLM hologram, enabling diffraction-limited control of multiple optical beams in parallel across 2D fields and 3D volumes, overcoming the anisoplanatic limit.

### [Hologram Size and Bandwidth Calculation for Moving Observers](24140-hologram-size-and-bandwidth-calculation-for-moving-observers.md)
This method determines the required spatial resolution and physical size of a holographic display device to support a human observer who is free to move laterally and rotate, based on the Space-Bandwidth Product (SBP) and human visual system limitations. It explicitly calculates the geometric expansion of the hologram area and the increase in maximum spatial frequency required to compensate for observer motion, ensuring the reconstructed 3D image remains within the high-resolution viewing range of the eye.

### Digital 3D display system based on image synthesizing technology
A processing method that captures 2D elemental images via a micro lens array, calculates holograms using a corrected Iterative Fourier Transform Algorithm (IFTA), uploads them to an SLM, and reconstructs a 3D image using output-side micro lens array imaging [S2]. Implemented by Choi et al. (2005) to construct a full-parallax wide-viewing-angle 3D holographic display system [S2].

### Off-axis Holography
This geometry separates the desired reconstruction from unwanted terms (twin images) by shifting them into different diffraction orders, enabling clean three-dimensional holograms [S3, unofficial]. Developed by Emmett Leith and Juris Upatnieks after the availability of coherent laser sources, it uses an angled reference beam [S3, unofficial].

### In-line Holography
The method preserves phase relationships indirectly by interference with a known reference wave, saving a record from which phase-dependent optical relationships can be recovered [S3, unofficial]. Introduced by Dennis Gabor in 1948 in the context of microscopy, it suffers from the twin-image problem where the desired reconstructed image and an unwanted conjugate image overlap [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(M \cdot W \cdot H)$, where $M$ is the number of visible object points, and $W \times H$ is the hologram resolution. This is extremely expensive for high-resolution holograms and large scenes [G].
*   **Memory Complexity:** $O(W \cdot H)$ for storing the hologram plane, plus $O(M)$ for the point cloud [G].
*   **Strengths:** Provides continuous depth cues and true 3D perception without layer discretization artifacts [S1]. Phase correction allows for high-quality holograms with widely varying depth [S1].
*   **Limitations:** Computationally intensive. Requires accurate depth information and occlusion culling [S1]. Does not account for intra-pupil view-dependent effects [S1].
*   **When to use:** When true 3D depth perception is critical and computational resources are sufficient. Suitable for near-eye displays where head tracking can update the point cloud [S1].
*   **When not to use:** For real-time applications with limited hardware or when discrete depth layers are acceptable [G].

## Background
True 3D Hologram Calculation is based on Fresnel holography principles, where the wavefront from each point source is calculated individually [S1]. The specific phase correction technique was introduced to address the poor results obtained when using constant object phase for true 3D scenes, as published in "Holographic near-eye displays for virtual and augmented reality" [S1]. The underlying concept of holography dates back to Dennis Gabor in 1948, with off-axis holography developed by Leith and Upatnieks using lasers [S3, unofficial].

## Sources
[S1] Holographic near-eye displays for virtual and augmented reality, https://doi.org/10.1145/3072959.3073624, fetched 2026-10-30
[S2] Principle and Outlook of Holography, https://doi.org/10.2991/icmmita-16.2016.54, fetched 2026-10-26
[S3] Holography as Encoded Reconstruction, https://archania.org/p/technologies/displays/holography-as-encoded-reconstruction, fetched 2026-10-29 (unofficial)
