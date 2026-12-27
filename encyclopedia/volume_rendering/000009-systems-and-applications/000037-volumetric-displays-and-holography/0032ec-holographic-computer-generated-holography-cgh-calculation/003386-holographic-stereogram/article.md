# Holographic Stereogram

Also called: HPO Stereogram, Horizontal-Parallax-Only Stereogram, Parallax stereogram, Stereograms

## Overview
A Holographic Stereogram is a type of hologram composed of a series of discrete 2D perspective views of an object scene, where each view is visible only when the observer's eye is in the correct orientation relative to the holographic film plane [S1][S2, unofficial]. Specifically, a Horizontal-Parallax-Only (HPO) stereogram produces a view-dependent image that presents the corresponding perspective view in each horizontally displaced direction, functioning similarly to lenticular or parallax barrier displays [S1]. Unlike full-parallax methods that simulate wavefronts across the entire hologram plane, this method generates a fringe by combining laterally stepped camera views, allowing for computation at nearly interactive rates on specialized hardware [S1].

## How it works
The method generates a hologram by simulating the recording of interference patterns from multiple perspective views [S2, unofficial]. While traditional holography records interference between a reference beam and an object beam [S2, unofficial], computer-generated holographic stereograms simulate this wave propagation mathematically using diffraction theories (Fraunhofer, Fresnel, or near-field) [S2, unofficial]. The core superposition mechanism follows the shared principles of CGH calculation [Parent](6884-holographic-computer-generated-holography-cgh-calculation.md) [G].

### Inputs and Outputs
*   **Inputs**:
    *   A 3D scene or object model [G].
    *   Camera parameters: field of view (FOV) and number of views $N$ [S2, unofficial]. Lateral step size is derived from the FOV and $N$ [G].
    *   Hologram parameters: pixel pitch $p$, stand-off distance $p_e$, and half eye separation $e$ (if using a parallax barrier mask) [S3, unofficial].
*   **Outputs**:
    *   A 2D holographic fringe pattern (complex amplitude or quantized phase) suitable for display on a spatial light modulator (SLM) or photographic medium [S2, unofficial][G].

### Data Structures
1.  **View Array**: A sequence of $N$ 2D images $V_i$, where $i \in [0, N-1]$, each corresponding to a laterally displaced camera position [S1].
2.  **Hologram Plane**: A 2D grid of complex values $U_h(x,y)$ or phase values $\phi(x,y)$ representing the superposition of wavefields from all views [G].

### Steps
1.  **Generate Perspective Views**: Render $N$ images of the 3D scene by moving a virtual camera laterally in discrete steps. The number of views $N$ is determined by the desired FOV; for example, 108 views are required to achieve a 36-degree FOV [S2, unofficial].
2.  **Compute Wave Propagation**: For each view $V_i$, compute the complex wavefield $U_i(x,y)$ at the hologram plane by simulating wave propagation using Fraunhofer, Fresnel, or near-field diffraction integrals [S2, unofficial]. Let $r_i(x,y)$ be the distance from a point in view $i$ to the hologram pixel $(x,y)$ [G]. The phase contribution is $\phi_i(x,y) = k r_i(x,y) + \phi_{0,i}$, where $k = 2\pi/\lambda$ is the wavenumber [G].
3.  **Superposition**: Sum the complex amplitudes from all $N$ views to form the total hologram field:
    $$ U_h(x,y) = \sum_{i=1}^{N} U_i(x,y) $$
    [S2, unofficial]
4.  **Quantization (Optional)**: If the output device is a phase-only SLM, quantize the complex field $U_h(x,y)$ to phase values in the range $[0, 2\pi]$ [G].
5.  **Masking (Parallax Barrier Variant)**: If implementing a parallax barrier HPO stereogram, apply a vertical grid mask to the display [S3, unofficial]. The mask pitch $b$ and distance $p_b$ are calculated based on the screen pixel pitch $p$, stand-off distance $p_e$, and half eye separation $e$ [S3, unofficial]:
    $$ p_b = \frac{p \cdot p_e}{e + p} $$
    $$ b = \frac{2 \cdot p \cdot (p_e - p_b)}{p_e} $$
    [S3, unofficial]
    The mask ensures that each eye sees only the specific vertical screen columns intended for it, masking out every other column [S3, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def calculate_holographic_stereogram(scene_views, wavelength, hologram_width, hologram_height, pixel_pitch, view_distance):
    """
    Calculates a Holographic Stereogram by superposing wavefields from N perspective views.
    Reference implementation using direct Fresnel summation.
    
    Args:
        scene_views (list of 2D arrays): N pre-rendered perspective views (intensities).
        wavelength (float): Wavelength lambda of reconstruction light in meters.
        hologram_width (int): Width of hologram in pixels.
        hologram_height (int): Height of hologram in pixels.
        pixel_pitch (float): Physical size of one hologram pixel in meters.
        view_distance (float): Distance from view plane to hologram plane in meters.
        
    Returns:
        list of lists: Phase values in [0, 2pi) of shape (hologram_height, hologram_width).
    """
    if not scene_views or hologram_width <= 0 or hologram_height <= 0:
        return []
        
    k = 2.0 * math.pi / wavelength
    # Initialize hologram plane with zero complex amplitude
    hologram = [[0.0 + 0.0j for _ in range(hologram_width)] for _ in range(hologram_height)]
    
    for view in scene_views:
        view_height = len(view)
        view_width = len(view[0])
        view_wavefield = [[0.0 + 0.0j for _ in range(hologram_width)] for _ in range(hologram_height)]
        
        # Compute wave propagation (Direct Fresnel summation)
        for y_h in range(hologram_height):
            y_h_m = y_h * pixel_pitch
            for x_h in range(hologram_width):
                x_h_m = x_h * pixel_pitch
                for v in range(view_height):
                    y_v_m = v * pixel_pitch
                    for u in range(view_width):
                        x_v_m = u * pixel_pitch
                        dx = x_h_m - x_v_m
                        dy = y_h_m - y_v_m
                        r = math.sqrt(view_distance**2 + dx**2 + dy**2)
                        # Phase term dominates; amplitude attenuation 1/r omitted for brevity
                        view_wavefield[y_h][x_h] += view[v][u] * complex(math.cos(k * r), math.sin(k * r))
        
        # Superpose
        for y_h in range(hologram_height):
            for x_h in range(hologram_width):
                hologram[y_h][x_h] += view_wavefield[y_h][x_h]

    # Quantization to phase-only [0, 2pi)
    hologram_phase = []
    for y in range(hologram_height):
        row = []
        for x in range(hologram_width):
            phase = math.atan2(hologram[y][x].imag, hologram[y][x].real)
            if phase < 0:
                phase += 2 * math.pi
            row.append(phase)
        hologram_phase.append(row)
    return hologram_phase
```

### Parameters and Typical Values
*   **Number of Views ($N$)**: 108 views for a 36-degree FOV [S2, unofficial].
*   **Wavelength ($\lambda$)**: Determined by the reconstruction light source (e.g., 532 nm for green laser) [G].
*   **Barrier Pitch ($b$)**: Calculated via $b = 2 p (p_e - p_b) / p_e$ [S3, unofficial].
*   **Mask Distance ($p_b$)**: Calculated via $p_b = (p \cdot p_e) / (e + p)$ [S3, unofficial].

### Edge Cases and Pitfalls
*   **Sampling Artifacts**: A large number of perspective views is required to create a high-quality image free from sampling artifacts; insufficient views limit computation speed and image quality [S1].
*   **Brightness Reduction**: In parallax barrier implementations, only a small amount of light passes through the parallel barriers, significantly reducing display brightness [S3, unofficial].
*   **Resolution Loss**: For a display with $N$ views, the resolution of any individual view is essentially $1/N$ of the original display resolution [S3, unofficial].
*   **Picket Fence Effect**: Each view sees only one pixel column out of $N$ columns associated with one barrier window, creating vertical dark lines in the monocular image [S3, unofficial].
*   **Image Flipping**: If the viewer is not aligned properly, the left eye may see the image intended for the right eye, causing a "flip" artifact and incorrect depth perception [S3, unofficial].
*   **Diffraction Effects**: As resolution increases, the aperture of the parallel barrier becomes smaller, introducing diffraction effects that spread light rays and degrade image quality [S3, unofficial].
*   **Limited Viewing Zones**: Increasing the number of views increases the width of the dark slit while the white slit width remains the same, causing brightness decrease and picket fence effect [S3, unofficial].
*   **Lack of True Color**: Traditional holographic stereograms often lack true color reproduction [S2, unofficial].
*   **Production Time**: Long production times prevent interactive manipulation of computer-generated images [S2, unofficial].

## Subtopics

### [Diffraction-Specific Approach](7015-diffraction-specific-approach.md)
The Diffraction-Specific Approach treats the hologram as a collection of independent, mutually incoherent sub-holograms called hogels. Unlike the Interference-Based Approach, which simulates the physical optical interference of wavefronts from all object points across the entire hologram plane, this method works backwards from a 3D image or light field, approximating the local wavefront at each hogel location with a single plane wave. This approach significantly increases computation speed and achieves bandwidth compression compared to interference-based methods, at the cost of reduced image sharpness and limited depth of field due to the lack of phase coherence between hogels.

### [Overlap-Add Stereogram (OLAS)](19192-overlap-add-stereogram-olas.md)
Overlap-Add Stereogram (OLAS) is a holographic stereogram algorithm that encodes a light field into a hologram by treating the stereogram as an inverse Short-Time Fourier Transform (STFT), allowing hogels to overlap and coherently add in the complex domain. It solves the spatio-angular resolution tradeoff inherent in traditional Holographic Stereogram (HS) methods, where increasing hogel size improves angular resolution but degrades spatial resolution. Unlike its sibling [Phase-Added Stereogram (PAS)](19254-phase-added-stereogram-pas.md), which requires precise phase alignment across non-overlapping or tiled hogels, OLAS allows large hogels to overlap and shift by a single pixel, breaking the spatial-angular resolution tradeoff and producing image quality independent of hogel size.

### [Phase-Added Stereogram (PAS)](19254-phase-added-stereogram-pas.md)
Phase-Added Stereogram (PAS) is a holographic stereogram calculation method that addresses the phase discontinuity between independent hogels found in standard Holographic Stereograms (HS). By incorporating a depth field to compute missing phase information, PAS ensures that individual hogels interfere constructively, significantly improving hologram quality, brightness, and depth of field compared to its sibling [Holographic Stereogram](7067-holographic-stereogram.md). Unlike [Overlap-Add Stereogram (OLAS)](19192-overlap-add-stereogram-olas.md), which avoids the spatial-angular resolution trade-off by overlapping hogels, PAS imposes a hard trade-off where hogel size determines either angular resolution or spatial resolution.

### Multiple Reference Plane (MRP) approach
The Multiple Reference Plane (MRP) approach reduces reconstruction error and blur in holographic stereograms by assigning reference planes to different depth segments of a 3D scene [S4, unofficial]. It divides the 3D scene into several parts along its depth direction and sets a reference plane for each object part [S4, unofficial]. It then resynthesizes all effectively synthetic perspective images referred to their own reference planes, generating the final synthetic perspective image exposed to one holographic elemental by only once exposure [S4, unofficial]. This method reduces the distortion and blur involved for object points located far away from a single reference plane, which is a common issue in traditional Effective Perspective Images' Segmentation and Mosaicking (EPISM) methods [S4, unofficial].

### View Extraction
View Extraction is a post-processing or analysis step where different views are extracted from a computed hologram [S5]. A window with the resolution of the vertical axis of the hologram moves along the horizontal axis to acquire sub-holograms that simulate a pinhole camera view [S5]. The number of views can be chosen densely enough to overlap, as increasing the number of views improves final rendering, but larger Fields of View (FOV) require more views and increased computational complexity [S5].

## Operating characteristics
*   **Time Complexity**: The naive calculation scales with the number of scene elements and hologram pixels, making it extremely expensive [G]. However, the stereogram approach allows for computation at nearly interactive rates when implemented on specialized hardware [S1].
*   **Memory Complexity**: Requires storing $N$ perspective views and the final hologram plane [G].
*   **Performance**: A single 3-D scene requires the generation of 108 perspective views to achieve a 36-degree field-of-view image [S2, unofficial].
*   **Strengths**: Provides realistic depth-of-field, making the resulting image remarkably realistic despite differing in appearance from the real object [S2, unofficial]. Allows for computation at nearly interactive rates on specialized hardware [S1].
*   **Limitations**: Lack of true color [S2, unofficial]. Long production time prevents interactive manipulation [S2, unofficial]. Only 2-3 viewers can view simultaneously; larger audiences are beyond state-of-the-art [S2, unofficial]. Reduced brightness and resolution due to parallax barriers [S3, unofficial].
*   **When to Use**: When realistic depth-of-field is required and interactive manipulation is not critical, or when specialized hardware is available [G].
*   **When Not to Use**: When true color, high brightness, or large audience viewing is required [G].

## Background
The parallax stereogram was first introduced by Ives in 1902 [S3, unofficial]. Foundational works include BENT82, HUAN71, MOUS90, STUA90, HODG87, TRIC87, and UNTE87 [S2, unofficial]. It is used in consumer electronics products such as the Nintendo 3DS [S3, unofficial].

## Sources
[S1] Interactive three-dimensional holographic displays, https://doi.org/10.1145/271283.271312, fetched 2026-11-05
[S2] DTIC ADA258995: A User Interface to a True 3-D Display Device, https://archive.org/details/DTIC_ADA258995, fetched 2026-10-26 (unofficial)
[S3] Three-dimensional display technologies, https://pmc.ncbi.nlm.nih.gov/articles/PMC4269274, fetched 2026-10-29 (unofficial)
[S4] Holographic display method for volume data by volume rendering, https://www.researchgate.net/publication/330223296_Holographic_display_method_for_volume_data_by_volume_rendering, fetched 2026-10-27 (unofficial)
[S5] Three-dimensional rendering of computer-generated holograms acquired from point-clouds on light field displays, https://doi.org/10.1117/12.2237581, fetched 2026-11-04
