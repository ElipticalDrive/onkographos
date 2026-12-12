# Layer-Based Holographic Algorithm

Also called: Layer-Based Hologram Calculation, Layer-based CGH Calculation

## Overview
The Layer-Based Holographic Algorithm calculates Computer-Generated Holograms (CGHs) by slicing a 3D scene into discrete parallel depth layers and numerically propagating the optical field from each layer to the hologram plane [S1, S2]. It solves the computational bottleneck of large-scale FFT processors in hardware accelerators by utilizing 2D Inverse Fast Fourier Transforms (IFFTs) to compute optical field distributions, enabling real-time binocular color holography on embedded platforms [S2]. It sets itself apart from sibling methods like [Point-Cloud Based CGH Calculation](13819-point-cloud-based-cgh-calculation.md) by processing planar slices rather than individual points, and from [Volume Rendering based CGH Calculation](808-volume-rendering-based-cgh-calculation.md) by explicitly managing discrete depth quantization [S1, S2].

## How it works
**Inputs:**
*   A 3D model represented as an 8-bit Computer-Generated Depth Map (CGDM), where depth values range from 0 to 255 [S2].
*   The amplitude distribution $U_l(x,y)$ for each layer $l$ [S2].
*   Wavelength $\lambda$ of the reconstruction light [S2].
*   Distance $z_l$ between the $l$-th layer and the holographic plane [S2].
*   Angles $\alpha$ and $\beta$ between the incident wave and the x/y directions [S2].

**Outputs:**
*   The phase-only distribution $E_p(x,y)$ for the hologram plane, suitable for a phase-only Spatial Light Modulator (SLM) [S2].

**Data Structures:**
*   **Layer Amplitude Map:** A 2D array $U_l(x,y)$ for each layer $l \in [0, 255]$.
*   **Random Phase Map:** A 2D array $r(x,y)$ of the same dimensions as $U_l$, used to simulate surface diffusion [S2].
*   **Hologram Plane:** A 2D complex array $E_{com}(x,y)$ [S2].

**Steps:**
1.  **Layer Slicing:** Slice the 3D model into 256 parallel layers based on the 8-bit CGDM depth range [S2].
2.  **Phase Modulation:** For each layer $l$, superpose a random phase $r(x,y)$ onto the layer's amplitude $U_l(x,y)$ to simulate the diffusive effect of the object surface [S2].
3.  **Frequency Domain Transformation:** Compute the Fourier Transform (FT) of the modulated layer:
    $$ \mathcal{F}_l = \text{FT}\{ U_l(x,y) \exp[i r(x,y)] \} $$
    where $\text{FT}$ denotes the Fourier transform [S2].
4.  **Propagation:** Apply the propagation phase factor to $\mathcal{F}_l$ to account for the distance $z_l$ and incident angles:
    $$ P_l = \mathcal{F}_l \cdot \exp\left[ i \frac{2\pi}{z_l} \left( 1 - \lambda u - \lambda v \right) \right] $$
    where $u = \frac{\cos \alpha}{\lambda}$ and $v = \frac{\cos \beta}{\lambda}$ are spatial frequencies [S2].
5.  **Inverse Transformation:** Compute the Inverse Fourier Transform (IFT) of the propagated field:
    $$ \mathcal{I}_l = \text{IFT}\{ P_l \} $$
6.  **Superposition:** Sum the inverse-transformed fields from all 256 layers to obtain the complex amplitude distribution $E_{com}(x,y)$ on the holographic plane:
    $$ E_{com}(x,y) = \sum_{l=0}^{255} \mathcal{I}_l $$
7.  **Phase Extraction:** Extract the phase-only distribution $E_p(x,y)$ from $E_{com}(x,y)$ for display on a phase-only SLM [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def layer_based_hologram(layers_amplitude, z_distances, wavelength, alpha, beta, random_phase):
    """
    Calculate hologram using layer-based algorithm.
    
    Args:
        layers_amplitude: List of 2D arrays U_l(x,y) for l in 0..255.
        z_distances: List of distances z_l for each layer.
        wavelength: Scalar lambda.
        alpha: Angle between incident wave and x-direction.
        beta: Angle between incident wave and y-direction.
        random_phase: 2D array r(x,y).
        
    Returns:
        phase_hologram: 2D array of phase values.
    """
    num_layers = 255 # Based on 8-bit CGDM (0-255)
    hologram_complex = None
    
    # Precompute spatial frequencies
    u = cos(alpha) / wavelength
    v = cos(beta) / wavelength
    
    for l in range(num_layers + 1):
        # Step 2: Superpose random phase to simulate diffusion
        modulated_layer = layers_amplitude[l] * exp(1j * random_phase)
        
        # Step 3: Fourier Transform
        freq_domain = fft2(modulated_layer)
        
        # Step 4: Propagation phase factor
        # Note: The formula uses (1 - lambda*u - lambda*v). 
        # Ensure dimensions match for broadcasting if necessary.
        prop_phase = exp(1j * (2 * pi / z_distances[l]) * (1 - wavelength * u - wavelength * v))
        propagated = freq_domain * prop_phase
        
        # Step 5: Inverse Fourier Transform
        spatial_domain = ifft2(propagated)
        
        # Step 6: Superposition
        if hologram_complex is None:
            hologram_complex = spatial_domain
        else:
            hologram_complex += spatial_domain
            
    # Step 7: Extract phase for phase-only SLM
    phase_hologram = angle(hologram_complex)
    
    return phase_hologram
```

**Parameters:**
*   **Number of Layers:** 256, derived from the 8-bit CGDM depth range [S2].
*   **Wavelength ($\lambda$):** Specific to the reconstruction light source [S2].
*   **Angles ($\alpha, \beta$):** Incident wave angles relative to x and y axes [S2].

**Edge Cases and Pitfalls:**
*   **Continuous Depth Artifacts:** The layer-based approach creates visible separation artifacts at layer boundaries when the scene spans a continuous depth range, making it unsuitable for VR scenes with continuous depth but suitable for AR with isolated models [S1].
*   **Precision:** The calculation involves multiple FFTs and complex exponentials; floating-point precision must be maintained to avoid phase errors [G].

## Subtopics

### [Layer-based diffraction](14010-layer-based-diffraction.md)
A variant that focuses on the numerical propagation of light waves from compensated depth layers, specifically addressing computational bottlenecks in hardware accelerators using 2D IFFTs for real-time binocular color holography on FPGAs.

## Operating characteristics
*   **Performance:** Capable of computing binocular color holograms at over 35 frames per second on an NVIDIA Jetson AGX Orin embedded platform for a resolution of $2048 \times 1024$ [S1].
*   **Complexity:** The method scales with the number of layers (256) and the hologram resolution, leveraging FFTs for efficiency compared to direct summation of point sources [S2].
*   **Strengths:** Enables real-time holographic rendering on embedded platforms; reduces speckle noise when combined with SLED illumination [S1].
*   **Limitations:** Visible artifacts at layer boundaries for continuous depth scenes; not ideal for VR with continuous depth extent [S1].

## Background
The method was proposed in the context of holographic near-eye displays, aiming to enable standalone usage with real-time binocular color holograms [S1]. It builds on the general principles of CGH calculation by superposing wavefields from scene elements, specifically using layer-based slicing to manage computational load [S2].

## Sources
[S1] Holographic Near-eye Display with Real-time Embedded Rendering, https://doi.org/10.1145/3610548.3618179, fetched 2026-10-28
[S2] Holographic 3D Display Using Depth Maps Generated by 2D-to-3D Rendering Approach, https://doi.org/10.3390/app11219889, fetched 2026-10-26
