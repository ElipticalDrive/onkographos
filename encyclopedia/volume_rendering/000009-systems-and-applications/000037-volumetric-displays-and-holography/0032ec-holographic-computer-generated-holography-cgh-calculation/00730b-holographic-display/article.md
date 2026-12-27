# Holographic display

Also called: CGH Display, Computer-Generated Hologram (CGH) systems, Computer-Generated Holographic Display

## Overview
A holographic display is a three-dimensional imaging technique that reproduces the wavefield of a scene in physical space by modulating coherent light, allowing an observer to see a 3D image even when the original object is absent [S1][S2, unofficial]. It solves the limitation of traditional stereoscopic or parallax-based displays by recording and replaying all characteristics of light waves—including phase, amplitude, and wavelength—thereby providing natural focus cues and continuous parallax [S2, S3, unofficial]. Unlike its siblings, which often compromise on wavefront fidelity for computational or hardware feasibility, a pure holographic display aims for no perceptual difference between the natural object and the hologram [S2, unofficial].

## How it works
The method operates by encoding a scene into a complex amplitude transparency and using a Spatial Light Modulator (SLM) to diffract coherent illumination into the desired 3D wavefront [S1].

**Inputs and Outputs:**
*   **Input:** A target scene (defined by depth, color, and intensity) and the physical parameters of the display system (wavelength $\lambda$, SLM pixel pitch $p$, resolution $N \times M$) [G].
*   **Output:** A modulated wavefield projected into space, forming a perceived 3D image at one or more depths [S3, unofficial].

**Data Structures:**
The core data structure is the **Complex Amplitude Transparency**, a 2D grid representing the hologram plane [S1].
*   **Layout:** A 2D array of size $N \times M$ (where $N, M$ are the number of pixels in width and height) [G].
*   **Fields:** Each element $(x,y)$ stores a complex value $U_h(x,y) = A(x,y) e^{i\phi(x,y)}$, where $A(x,y)$ is the amplitude and $\phi(x,y)$ is the phase [S1].
*   **Quantization:** For phase-only SLMs, the phase is quantized to discrete levels (e.g., $0$ to $2\pi$) [S2, unofficial].

**Steps:**
1.  **Scene Encoding:** Calculate the complex amplitude $U_h(x,y)$ at each pixel of the hologram plane by superposing the wavefields from all scene elements [Parent]. This builds upon the CGH calculation principles [Parent](6884-holographic-computer-generated-holography-cgh-calculation.md).
    $$ U_h(x,y) = \sum_{i=1}^{M} A_i \exp\left(i \phi_i(x,y)\right) $$
    where $A_i$ is the amplitude and $\phi_i(x,y) = k r_i + \phi_{0,i}$ is the phase contribution from element $i$, with $k = 2\pi/\lambda$ and $r_i$ being the distance from the element to the hologram pixel [Parent].
2.  **Modulation Preparation:** Extract the phase $\phi(x,y)$ (and optionally amplitude $A(x,y)$) from the calculated complex field $U_h(x,y)$ [G].
3.  **SLM Loading:** Upload the phase (and amplitude, if supported) pattern to the Spatial Light Modulator [S3, unofficial].
4.  **Illumination:** Illuminate the SLM with a coherent light source, typically a laser or narrowband source, at the design wavelength $\lambda$ [S3, unofficial].
5.  **Reconstruction:** The SLM modulates the incident wavefront [S1][S3, unofficial]. The diffracted light propagates and interferes in space, reconstructing the 3D wavefield of the original scene [S1].

**Parameters:**
*   **Wavelength ($\lambda$):** The wavelength of the reconstruction light. Critical for determining the wavenumber $k$ and diffraction angles [Parent][S3, unofficial].
*   **Pixel Pitch ($p$):** The physical size of an SLM pixel [S2, unofficial]. To achieve high diffractive efficiency and wide viewing angles, $p$ should be close to or below $\lambda$ [S2, unofficial].
*   **SLM Type:** Determines modulation mechanism (electronic, acoustic, optical, magnetic) [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Pixel Size Limit:** Pure holographic displays require pixel sizes smaller than $1 \mu m$, leading to multi-trillion pixels on a reasonable size screen, presenting technical challenges to acquisition, processing, transmission, and display [S2, unofficial].
*   **Speckle:** Coherent illumination causes speckle noise, degrading image quality. Suppression techniques are required but add complexity [S3, unofficial].
*   **Data Volume:** The massive pixel counts required for pure holographic displays create bottlenecks in data acquisition, processing, and transmission [S2, unofficial].

## Subtopics

### [Holographic 3D display system based on sensitized photorefractive polymer](22652-holographic-3d-display-system-based-on-sensitized-photorefra.md)
Uses sensitized photorefractive polymer to enable dynamic refreshment (~2s), bridging static and CGH displays with high brightness visible under ambient light.

### [Encoded Reconstruction](23759-encoded-reconstruction.md)
A conceptual framework treating the hologram as an encoded wavefront record, distinguishing true holography from stereoscopic illusions by requiring coherent wavefront replay via diffraction.

## Operating characteristics
*   **Complexity:** The naive calculation scales with the number of scene elements and hologram pixels, making it extremely expensive for high-resolution holograms and large scenes [Parent].
*   **Hardware Limits:** Performance is constrained by SLM pixel pitch, refresh rate, phase depth, and diffraction efficiency [S3, unofficial].
*   **Viewing Angle:** Limited by pixel pitch; current systems often offer $< 10^\circ$ viewing angles due to $2-4 \mu m$ pixel sizes [S2, unofficial].
*   **Image Quality:** Offers superior focus cues and parallax compared to stereoscopy but suffers from speckle and limited resolution [S3, unofficial].
*   **Use Cases:** Ideal for applications requiring true 3D visualization, such as medical imaging, education, and museology, where 360-degree viewing and spatial accuracy are critical [S1].

## Background
Holography was invented by Dennis Gabor in 1947 and awarded the Nobel Prize in Physics in 1971 [S2, unofficial]. The term derives from the Greek *holos* (whole) and *grafe* (drawing), reflecting its ability to record the entire light wavefront [S2, unofficial]. The field is considered the "holy grail" of 3D displays due to its potential for perfect wavefront reconstruction [S2, unofficial].

## Sources
[S1] Displaying three-dimensional medical visualization studies on volumetric screen, https://doi.org/10.48146/odusobiad.1625654, fetched 2026-10-26
[S2] Three-dimensional display technologies, https://pmc.ncbi.nlm.nih.gov/articles/PMC4269274, fetched 2026-10-29 (unofficial)
[S3] Holography as Encoded Reconstruction, https://archania.org/p/technologies/displays/holography-as-encoded-reconstruction, fetched 2026-10-29 (unofficial)
