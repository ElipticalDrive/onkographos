# Texture-Mapped Fan-Beam Backprojection

Also called: Divergent beam (fan-beam) backprojection, Fan-Beam Texture Reconstruction, Fan-beam algorithm

## Overview
This method extends parallel beam reconstruction to divergent beam geometry by leveraging hardware-accelerated texture mapping and z-depth cueing to handle the $1/r^2$ attenuation term without additional computational cost [S1]. It differs from [Parallel Beam Backprojection](52-name.md) by using a triangular fan geometry instead of a circular strip, while maintaining similar rendering complexity [S1].

## How it works
**Inputs:** Filtered projection data $p(s, \eta)$, where $s$ is the detector coordinate and $\eta$ is the source angle [S1].
**Outputs:** Reconstructed volume image stored in the framebuffer [S1].
**Data Structures:** A 2D texture map where one axis corresponds to detector channels ($s$) and the other to projection angles ($\eta$) [S1]. Exact field layouts, sizes, and bit packing are not given in the sources.
**Steps:**
1. Let $p$ be the filtered projection [S1].
2. For all angles $\eta_n$: [S1]
3. Rotate the entire projection by $\eta_n$ [S1].
4. Setup the depth cueing for the divergent beam [S1].
5. Render a texture-mapped fan with the texture $p(s_n, \eta_n)$ [S1].
6. Accumulate into the framebuffer [S1].
7. Scale and return the accumulation [S1].
**Formulas:** The attenuation factor follows $1/r^2$, where $r$ is the distance from the source to the voxel [S1]. The variable $p$ represents the filtered projection data [S1]. The variable $s$ represents the detector coordinate [S1]. The variable $\eta_n$ represents the discrete source angles [S1].
**Parameters:** Typical values are not given in the sources.
**Edge cases and pitfalls:** The $1/r^2$ attenuation behavior must be correctly handled by the z-depth cueing setup to avoid incorrect intensity falloff [S1]. The triangular fan geometry must accurately represent the divergent beam spread to avoid geometric distortion [S1].

## Subtopics

### Texture-Mapped Cone-Beam Backprojection
This variant extends the fan-beam approach to 3D cone-beam geometry [S1]. It follows the same algorithmic structure: rotate the projection, setup depth cueing for the divergent cone, render a texture-mapped cone/fan, accumulate, and scale/remap [S1]. The primary difference is the geometry of the primitive (cone vs. fan) and the handling of the third dimension [S1].

## Operating characteristics
The method is significantly faster than previous software-based algorithms, rivaling specialized hardware [S1]. It was tested on Silicon Graphics Onyx with RealityEngine2 graphics systems [S1]. The triangular shape of the fan is no harder to render than the circle used for parallel beam cases [S1]. The $1/r^2$ attenuation handling via z-depth cueing incurs no extra rendering time cost [S1].

## Background
The method originated from research into using texture-mapping hardware for tomographic image reconstruction [S1]. Initial performance studies were conducted on 2D image reconstructions using a four Raster Manager (RM) Reality Engine2 Onyx with a 150 MHz R4400 CPU [S1]. The technique exploits the fact that texture mapping and frame-buffer accumulation are hardware-accelerated on state-of-the-art graphics systems of the time [S1]. It demonstrates around a 600 times speedup of backprojection over a CPU-based implementation (specifically a 100 MHz R4400 CPU) [S1]. The same hardware can be used for both image reconstruction and volumetric rendering [S1].

## Sources
[S1] Tomographic image reconstruction and rendering with texture-mapping hardware, https://doi.org/10.1117/12.179259, fetched 2026-10-26
