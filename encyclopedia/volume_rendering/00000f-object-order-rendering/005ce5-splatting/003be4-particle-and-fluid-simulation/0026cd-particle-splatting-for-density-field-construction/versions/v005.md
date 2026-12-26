# Particle Splatting for Density Field Construction

Also called: 3D Density Field Construction via Splatting, CPU splatting, wax density field

## Overview
This method constructs a volumetric density field on the CPU by projecting discrete simulation particles into a 3D grid, enabling subsequent volume rendering or ray marching [S1, unofficial]. It differs from [Image-Space Particle Splatting for Density Field Construction](10567-image-space-particle-splatting-for-density-field-constructio.md) by operating in object space (CPU grid) rather than image space, which allows for efficient spatial skipping but may introduce geometric smoothing artifacts at low resolutions [S1, unofficial].

## How it works
**Inputs:** A set of interpolated particles $P_i$ with positions $\mathbf{p}_i$, velocities $\mathbf{v}_i$, and attributes such as temperature $T_i$ [S1, unofficial]. A 3D voxel grid aligned with the simulation container [S1, unofficial].
**Outputs:** A 3D texture (density field) stored in GPU memory, containing density and auxiliary channels [S1, unofficial].

**Data Structures:**
*   **Voxel Grid:** A 3D array of voxels with dimensions $48 \times 94 \times 48$ [S1, unofficial].
*   **Voxel Content:** Each voxel stores two channels: density ($\rho$) and temperature-weighted density ($T \cdot \rho$) [S1, unofficial].
*   **GPU Texture Format:** `Data3DTexture` with an RG channel layout. The internal format is `RG32F` (float32), or `RG16F` if the GPU does not support filtering of 32-bit floats [S1, unofficial].
*   **Occupancy Grid:** A grid tracking blocks of $4^3$ voxels to allow the ray marcher to skip empty regions [S1, unofficial].

**Algorithm Steps:**
1.  **Particle Interpolation:** Interpolate particle positions between fixed simulation steps to ensure temporal continuity [S1, unofficial].
2.  **Grid Initialization:** Clear the 3D density grid and the occupancy grid for the current frame [G].
3.  **Splatting:** For each particle $i$:
    *   Determine the bounding box of the particle's influence kernel within the grid [G].
    *   For each voxel $(x, y, z)$ within the bounding box:
        *   Calculate the normalized distance $u$ from the voxel center to the particle center [G].
        *   Compute the kernel weight $w = (1 - u^2)^3$ if $u < 1$, else $0$ [S1, unofficial].
        *   Accumulate the weight into the voxel's density channel: $\rho_{\text{new}} = \rho_{\text{old}} + w$ [G].
        *   Accumulate the temperature-weighted value into the second channel: $(T \cdot \rho)_{\text{new}} = (T \cdot \rho)_{\text{old}} + w \cdot T_i$ [G].
4.  **Normalization:** Normalize the density values so that the density at the core of the wax surface is approximately 1 [S1, unofficial].
5.  **Temporal Smoothing:** Apply in-place temporal smoothing to reduce flickering using the update rule $\text{keep} = \exp(-dt / \tau)$, where $dt$ is the frame time delta and $\tau = 0.04$ seconds [S1, unofficial]. The smoothed value is computed as $\text{Value}_{\text{new}} = \text{Value}_{\text{old}} \cdot \text{keep} + \text{Value}_{\text{current}} \cdot (1 - \text{keep})$ [G].
6.  **Occupancy Update:** Mark blocks in the occupancy grid as active if they contain non-zero density values [G].
7.  **Upload:** Transfer the updated 3D texture to the GPU [S1, unofficial].

**Parameters:**
*   **Kernel:** Separable kernel $(1 - u^2)^3$ [S1, unofficial].
*   **Smoothing Time Constant ($\tau$):** 0.04 seconds [S1, unofficial].
*   **Grid Resolution:** $48 \times 94 \times 48$ voxels [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Use `RG32F` for high precision; fall back to `RG16F` only if hardware constraints exist, noting potential precision loss [S1, unofficial].
*   **Grid Alignment:** The voxel grid must be aligned with the container boundaries [S1, unofficial].
*   **Ray Marching Optimization:** The ray marcher skips empty $4^3$ voxel blocks, reducing texture reads by approximately 3x [S1, unofficial].

## Subtopics

### [Image-Space Particle Splatting for Density Field Construction](10567-image-space-particle-splatting-for-density-field-constructio.md)
Evaluates density directly in the image buffer via multiple render targets, preserving sharp geometric features and reducing memory usage for high-resolution views compared to the CPU grid approach.

## Operating characteristics
*   **Measured Performance:** CPU splatting takes 1.1 to 1.25 ms median, and 1.3 to 1.9 ms p95, measured on a Xeon 2.1 GHz processor [S1, unofficial].
*   **Memory Usage:** The $48 \times 94 \times 48$ grid with two float32 channels requires approximately $48 \times 94 \times 48 \times 8$ bytes $\approx 1.7$ MB per frame [S1, unofficial].
*   **Strengths:** Simple implementation on CPU; allows for efficient spatial skipping during ray marching (reducing texture reads by ~3x) [S1, unofficial].
*   **Limitations:** Resolution is limited by grid size; geometric smoothing artifacts may occur at low resolutions; CPU-bound [S1, unofficial].
*   **When to use:** When a continuous density field is needed for volume ray marching on the GPU, and the simulation particle count is manageable for CPU splatting [S1, unofficial].

## Background
This method was implemented in the "Lava Lamp" project to replace simple sphere rendering with a realistic wax surface [S1, unofficial]. It was developed by Nathan Drll as part of a pull request for the `lava-lamp` repository, utilizing TypeScript for the CPU-side density field construction and GLSL for the subsequent volume rendering [S1, unofficial].

## Sources
[S1] Étape 4 : surface de cire raymarchée et liquide volumique, https://github.com/nathanddrl/lava-lamp/pull/4, fetched 2026-10-27 (unofficial)
