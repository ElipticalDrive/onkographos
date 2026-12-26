# Volumetric Accumulation Rendering Pipeline

## Overview
The Volumetric Accumulation Rendering Pipeline is a real-time approximation for light transport in participating media that uses a low-resolution 3D grid of "froxels" (frustum voxels) to decouple volumetric computation from screen resolution [S1, unofficial]. It solves the prohibitive memory and compute costs of full volumetric ray marching by accumulating in-scattered radiance in a history buffer via temporal anti-aliasing and integrating transmittance depth-wise [S1, unofficial]. It differs from [Froxel Depth Distribution](1922-froxel-depth-distribution.md) by explicitly maintaining a temporal history buffer for stochastic sample averaging, and from [Froxel TAA Reprojection](1920-froxel-taa-reprojection.md) by defining the full pipeline including the depth-wise integration and final fragment sampling stages [S1, unofficial].

## How it works
**Inputs:**
- Camera view/projection matrices and previous frame's camera matrices for reprojection [S1, unofficial].
- Participating media density field stored as a volume texture or procedural function [S1, unofficial].
- Previous frame's history buffer storing radiance per froxel [S1, unofficial].
- Volumetric effect range parameter defining the depth extent of the grid [S1, unofficial].

**Outputs:**
- Final composited image with volumetric fog and lighting blended over geometry [S1, unofficial].

**Data Structures:**
1. **Froxel Grid:** A 3D texture or buffer of size $W \times H \times D$ [S1, unofficial].
   - $W, H$: Screen-space resolution with an aspect ratio of $\approx 16:9$ [S1, unofficial].
   - $D$: Depth resolution [S1, unofficial].
   - Layout: Each cell stores accumulated radiance, density, and transmittance values [S1, unofficial].
2. **History Buffer:** Same dimensions as the Froxel Grid [S1, unofficial]. Stores $f_{t-1}(p)$, the reprojected radiance from the previous frame [S1, unofficial].
3. **Integrated 3D Texture:** Same dimensions as the Froxel Grid [S1, unofficial]. Stores accumulated transmittance and radiance along the camera ray for each froxel column [S1, unofficial].

**Parameters:**
- **Froxel Resolution:** $W \times H \times D$ [S1, unofficial]. Typical values: Wronski uses $160 \times 90 \times 64$ or $160 \times 90 \times 128$ [S1, unofficial]. Red Dead Redemption 2 uses $160 \times 88 \times 64$ [S1, unofficial]. Unity HDRP uses $240 \times 135 \times 64$ [S1, unofficial].
- **Volumetric Effect Range:** Depth extent of the grid in world units [S1, unofficial]. Wronski uses 50–128 meters [S1, unofficial]. Red Dead Redemption 2 uses ~160 meters [S1, unofficial].
- **Blending Factor ($\alpha$):** Exponential moving average weight, $\alpha \in [0, 1]$ [S1, unofficial].
- **Jitter Offset:** Per-frame sub-froxel offset, typically acquired from a Halton sequence [S1, unofficial].

**Steps:**
1. **Grid Initialization:** Create a low-resolution froxel grid covering the camera frustum up to the volumetric effect range [S1, unofficial]. Froxels are often non-linearly distributed, smaller near the camera for higher precision [S1, unofficial].
2. **Compute In-Scattered Radiance:** For each froxel $p$ in the grid, launch a compute shader [S1, unofficial]. Compute local in-scattered radiance and participating media density for each froxel in parallel in a compute shader on the GPU [S1, unofficial]. Acquire and apply a per-frame sub-froxel jitter offset to the sampling point to reduce aliasing [S1, unofficial].
3. **Reprojection:** Calculate the reprojection vector based on the camera's movement and rotation from $t-1$ to $t$ [S1, unofficial]. Reproject the history buffer $f_{t-1}$ into the current frame's froxel grid coordinates [S1, unofficial]. Let $\pi(p)$ be the reprojected coordinate for froxel $p$ [S1, unofficial]. If reprojection fails, discard history and use $s_t(p)$ directly [S1, unofficial].
4. **Temporal Accumulation:** Blend the current sample $s_t(p)$ with the reprojected history $f_{t-1}(\pi(p))$ using an exponential moving average:
   $$ f_t(p) = \alpha s_t(p) + (1 - \alpha) f_{t-1}(\pi(p)) $$
   Store $f_t(p)$ in the history buffer for the next frame [S1, unofficial].
5. **Smoothing (Optional):** Apply a low-pass filter (e.g., Gaussian blur with radius 3) to the accumulated radiance field to smooth sharp changes between nearby froxels [S1, unofficial]. This may remove sharp features like God Rays [S1, unofficial].
6. **Depth-Wise Integration:** In a low-resolution 2D shader corresponding to the $x, y$ dimensions of the froxel grid, integrate volumetric radiance and transmittance through the froxel grid depth-wise ($z$ dimension) from the camera outward [S1, unofficial]. Accumulate transmitted radiance into an output 3D texture where each slice contains the accumulated volumetric transmittance up to that depth [S1, unofficial]. Pseudocode for integration per froxel column $(x, y)$:
   ```python
   import math

   def integrate_froxel_column(in_scattered_radiance: list[float], density: list[float], step_size: float) -> tuple[list[float], list[float]]:
       D = len(in_scattered_radiance)
       acc_radiance = [0.0] * D
       acc_transmittance = [1.0] * D
       current_transmittance = 1.0
       current_radiance = 0.0
       for z in range(D):
           optical_depth = density[z] * step_size
           transmittance_step = math.exp(-optical_depth)
           current_radiance += in_scattered_radiance[z] * current_transmittance * (1.0 - transmittance_step)
           current_transmittance *= transmittance_step
           acc_radiance[z] = current_radiance
           acc_transmittance[z] = current_transmittance
       return acc_radiance, acc_transmittance
   ```
7. **Fragment Rendering:** For each fragment of the participating media geometry, transform the world-space position into froxel space [S1, unofficial]. Sample the integrated 3D texture at the corresponding froxel coordinates to acquire the volumetric contribution [S1, unofficial]. Apply filtering (e.g., quadrilinear filtering) to smooth the result and prevent jagged/pixelated appearance [S1, unofficial].
8. **Compositing:** Blend the filtered volumetric result with the previously rendered geometry using pre-multiplied color/alpha blending [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Reprojection Failure:** If the camera moves too fast or the reprojection vector points outside the history buffer, temporal accumulation must be reset to avoid ghosting [S1, unofficial].
- **Precision and Aliasing:** Fixed froxel resolution decouples performance from screen resolution, but aliasing artifacts become most visible where high precision is needed, requiring careful effect range selection [S1, unofficial].
- **Blurring Artifacts:** Over-aggressive low-pass filtering can remove sharp volumetric features like light shafts [S1, unofficial].

## Subtopics

### [Accumulation Buffer Composite](2368-accumulation-buffer-composite.md)
Post-processing step that averages accumulated color samples and blends with background using a reveal factor. Chosen when temporal noise reduction requires a final compositional pass.

### [Empirical Volume Shading with Indirect Light Approximation](4092-empirical-volume-shading-with-indirect-light-approximation.md)
Real-time shading model approximating global illumination by blurring direct light in a local cone and applying indirect attenuation. Chosen when interactive frame rates are needed without pre-computed global illumination caches.

### [SNeRG Deferred Shading Model](10194-snerg-deferred-shading-model.md)
Decomposes radiance field into densities, diffuse colors, and features, deferring view-dependent decoding to a lightweight MLP. Chosen to reduce computational bottlenecks of traditional NeRFs by limiting MLP evaluations to one per ray.

## Operating characteristics
- **Time Complexity:** $O(W \cdot H \cdot D)$ for the compute shader pass, where $W, H, D$ are froxel grid dimensions [S1, unofficial]. Independent of screen resolution [S1, unofficial].
- **Memory Complexity:** $O(W \cdot H \cdot D)$ for the froxel grid and history buffer [S1, unofficial]. Scales cubically with grid resolution [S1, unofficial].
- **Performance:** Performance is constant for a given froxel resolution regardless of screen resolution [S1, unofficial]. Typical resolutions (e.g., 160x90x64) are chosen to balance detail and performance [S1, unofficial].
- **Strengths:** Real-time performance on modern hardware [S1, unofficial]. Decouples volumetric cost from screen resolution [S1, unofficial]. Temporal accumulation reduces noise [S1, unofficial].
- **Limitations:** Ghosting artifacts if reprojection fails or camera moves too fast [S1, unofficial]. Blurring from low-pass filtering [S1, unofficial]. Fixed grid resolution may not capture fine details at far distances without large effect ranges [S1, unofficial].
- **When to Use:** Real-time applications requiring volumetric fog/lighting with limited computational resources [S1, unofficial].
- **When Not to Use:** Offline rendering requiring high-fidelity global illumination [S1, unofficial]. Scenes with very large volumetric effects requiring high depth resolution without performance cost [S1, unofficial].

## Background
The Volumetric Accumulation Rendering Pipeline is based on froxel-based volumetric rendering techniques introduced in real-time game engines [S1, unofficial]. Key implementations include Wronski's work (160x90x64/128 grids), Red Dead Redemption 2 (160x88x64 grid, ~160m range), and Unity HDRP (240x135x64 grid) [S1, unofficial]. The method leverages temporal anti-aliasing principles to accumulate stochastic samples over time, reducing the need for high sample counts per frame [S1, unofficial].

## Sources
[S1] Temporal Anti-Aliasing for Real-Time Froxel-Based Volumetric Rendering - Advances in volumetric temporal anti-aliasing for real-time rendering of participating media, https://openalex.org/W7218067689, fetched 2026-11-01 (unofficial)
