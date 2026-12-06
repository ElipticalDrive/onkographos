# Encoded Reconstruction

Also called: Holography as Encoded Reconstruction

## Overview
Encoded reconstruction is a conceptual framework for holography that treats the hologram not as a static three-dimensional image, but as an encoded record capable of reconstructing an optical field [S1, unofficial]. It distinguishes literal holography from marketing terms like Pepper’s ghost or lenticular displays by requiring the mechanism to use holographic recording, computation, or optical elements to reconstruct a coherent wavefront via diffraction [S1, unofficial]. Unlike stereoscopic displays that present separate flat images, this method stores and replays information about the light field itself, allowing the apparent depth to arise from the replay of the original wavefront rather than a painted perspective [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** An optical field carrying amplitude and phase information (object field) and a reference field (in optical recording), or a target scene/wavefront (in computer-generated holography) [S1, unofficial].
*   **Output:** A reconstructed optical field that provides the viewer with directional and focus cues, perceived as depth [S1, unofficial].

**Data Structures**
The central artifact is the hologram, which stores an interference pattern or a computed diffraction pattern [S1, unofficial]. Physical holograms preserve the pattern in a medium such as silver-halide film, photopolymer, embossed foil, liquid crystal, or metasurface [S1, unofficial]. The structure consists of locally varying diffraction grating elements [S1, unofficial]. Digital or computer-generated holography stores the pattern in numerical memory as a complex optical field calculated to diffract light into the intended field [S1, unofficial]. Exact layouts, fields, sizes, and bit packing are Not given in the sources [S1, unofficial].

**Steps**
1.  **Encoding:** In optical recording, light from an object carrying amplitude and phase is mixed with a reference field so phase differences appear as intensity variations in the recording medium [S1, unofficial]. In computer-generated holography, algorithms numerically calculate a hologram pattern that will diffract light into a target field, replacing optical recording with numerical calculation [S1, unofficial].
2.  **Storage:** The resulting pattern is preserved in the chosen medium [S1, unofficial].
3.  **Decoding:** The stored pattern acts as a diffraction grating with locally varying structure [S1, unofficial]. When illuminated by a reconstruction beam, the hologram bends light into a wavefront related to the original object field [S1, unofficial]. If the reconstructed field supplies appropriate directional and focus cues, the viewer perceives depth [S1, unofficial].

**Formulas**
Not given in the sources [S1, unofficial].

**Parameters**
*   **Sensitivity:** Reconstruction depends on wavelength, geometry, coherence, medium shrinkage, and illumination coherence, and changing these parameters changes the reconstruction [S1, unofficial].
*   **CGH Constraints:** Many practical spatial light modulators primarily modulate phase, forcing algorithms to approximate the target field under device limits [S1, unofficial].
Typical values are Not given in the sources [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Wavelength Mismatch:** Because the hologram is a matched optical object, changing the reconstruction wavelength changes the output, which is a constraint for display systems where color and brightness must be controlled [S1, unofficial].
*   **Incomplete Wavefront:** The reconstruction is real, but the encoded field is not the complete wavefront for every direction and wavelength, limited by human perception and practical illumination [S1, unofficial].
*   **Misidentification:** Systems like Pepper’s ghost, transparent screen projections, lenticular postcards, volumetric displays, and light-field panels are often described as holographic in popular speech but do not reconstruct a coherent wavefront by diffraction and are not optical holography [S1, unofficial].

## Subtopics

### Holographic Optical Element (HOE)
A hologram that encodes the function of a lens, mirror, grating, beam combiner, or waveguide coupler rather than necessarily depicting an object [S1, unofficial]. It uses holographic encoding to transform wavefronts compactly [S1, unofficial].
*   **Constraint:** Wavelength and geometry must be matched to the element for proper function [S1, unofficial].
*   **Usage:** Used in augmented-reality and head-up display systems to redirect light from a microdisplay into the user’s eye while remaining transparent to the outside world [S1, unofficial].

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Measured Performance and Scaling:** Not given in the sources [S1, unofficial].
*   **Strengths:** Can in principle reproduce a continuous wavefront with parallax and accommodation cues, offering more natural focus cues than stereoscopic displays [S1, unofficial]. Holographic optical elements can route, focus, disperse, or combine light in compact ways [S1, unofficial].
*   **Limitations:** Practical devices often approximate the ideal continuous wavefront [S1, unofficial]. Computer-generated holographic displays face severe computational limits and are subject to modulator and computation limits [S1, unofficial]. The reconstruction is sensitive to wavelength, geometry, and coherence, which complicates color and brightness control in display systems [S1, unofficial].
*   **When to use:** When the goal is to reconstruct a coherent optical field for depth perception or to compactly transform wavefronts (e.g., in AR/VR optics) [S1, unofficial].
*   **When not to use:** For simple spatial interfaces that do not require coherent wavefront reconstruction (e.g., Pepper’s ghost, lenticular displays) [S1, unofficial].

## Background
The concept originates from the understanding that a hologram is a code whose decoding operation is optical propagation [S1, unofficial]. It distinguishes literal holography from marketing uses and includes a limited conceptual bridge to the "holographic principle" in gravitational theory, treating it only as an analogy of boundary encoding [S1, unofficial]. The family includes silver-halide and photopolymer holograms, off-axis laser holography, computer-generated holography, and holographic optical elements [S1, unofficial].

## Sources
[S1] Holography as Encoded Reconstruction, https://archania.org/p/technologies/displays/holography-as-encoded-reconstruction, fetched 2026-10-29 (unofficial)
