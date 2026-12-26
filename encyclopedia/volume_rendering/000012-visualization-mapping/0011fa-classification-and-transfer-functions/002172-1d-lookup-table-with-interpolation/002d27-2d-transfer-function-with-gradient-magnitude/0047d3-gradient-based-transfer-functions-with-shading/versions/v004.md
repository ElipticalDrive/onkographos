# Gradient-Based Transfer Functions with Shading

Also called: Gradient-Based Transfer Functions, Ray Caster with Gradient-Based Transfer Functions, Shaded Gradient TF

## Overview
This method enhances volume rendering by incorporating surface normals derived from voxel gradients to apply diffuse shading, thereby improving the perception of 3D structure and material boundaries [S1, unofficial]. It distinguishes itself from its parent, [2D Transfer Function with Gradient Magnitude](5491-2d-transfer-function-with-gradient-magnitude.md), by explicitly computing normal vectors and using them for lighting calculations, rather than relying solely on gradient magnitude for opacity control [S1, unofficial]. It differs from [Multivariate Gradient Magnitude](5652-multivariate-gradient-magnitude.md) by using the gradient direction for shading rather than just magnitude for classification [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar volume dataset $V$ of size $N_x \times N_y \times N_z$ [S1, unofficial].
*   **Input:** Light direction vector $\mathbf{l}$ (normalized) [S1, unofficial].
*   **Output:** A 2D image buffer with intensity values in the integer range $[0, 255]$ [S1, unofficial].

**Data Structures:**
1.  **Original Data ($V$):** The input scalar field [S1, unofficial].
2.  **Gradient Magnitude Array ($G$):** A 3D byte array (8-bit unsigned integers) of the same dimensions as $V$, storing the magnitude of the gradient at each voxel [S1, unofficial].
3.  **Shaded Data ($S$):** A 3D array (same dimensions as $V$) storing the intensity of the voxel after diffuse lighting calculation [S1, unofficial].
4.  **Transfer Functions:** $TF_{1D}(v)$ maps voxel value $v$ to intensity $I$ (implemented as a 1D lookup table) [S1, unofficial]. $TF_{2D}(v, g)$ maps voxel value $v$ and gradient magnitude $g$ to opacity $\alpha$ (implemented as a 2D lookup table) [S1, unofficial].
5.  **Compositing Scratchpad:** A pair of floating-point numbers $(I_{comp}, \alpha_{comp})$ representing accumulated intensity and opacity for front-to-back compositing [S1, unofficial].

**Preprocessing Steps:**
1.  **Gradient and Normal Calculation:** For each voxel at position $\mathbf{p}$, compute the normal vector $\mathbf{n}$ by considering all 26 neighbors, attenuating contributions from 18-neighbors and 26-neighbors (not just 6-neighbor central differences) [S1, unofficial].
2.  **Gradient Magnitude Storage:** Calculate the magnitude $\|\mathbf{n}\|$ and store it in the byte array $G$ at the corresponding voxel location [S1, unofficial].
3.  **Shading Calculation:** Duplicate the original data set to create $S$ [S1, unofficial]. For each voxel, calculate the shaded intensity using diffuse lighting: $I_{shaded} = I_{raw} \cdot \cos(\theta)$, where $I_{raw}$ is the original voxel value, $\mathbf{n}$ is the computed normal, $\mathbf{l}$ is the normalized light direction, and $\theta$ is the angle between $\mathbf{n}$ and $\mathbf{l}$ [S1, unofficial]. The term $\cos(\theta) = \mathbf{n} \cdot \mathbf{l}$ is normalized to the range $[0, 1]$ (clamping negative values to 0) [S1, unofficial]. Light intensity is assumed to be 1 [S1, unofficial].

**Rendering Steps:**
1.  **Ray Casting:** Traverse the image space. For each pixel, shoot a ray through the volume [S1, unofficial]. Sub-sample the ray at user-controlled distances [S1, unofficial].
2.  **Sampling:** At each sample point along the ray, perform trilinear interpolation on the three datasets ($V$, $S$, and $G$) to obtain the sample triple $(v, s, g)$, where $v$ is the raw intensity, $s$ is the shaded intensity, and $g$ is the gradient magnitude [S1, unofficial].
3.  **Transfer Function Evaluation:** Compute the transparency $\alpha$ and intensity $I$ for the sample: $\alpha = TF_{2D}(v, g)$, $I = TF_{1D}(v)$ [S1, unofficial]. The sampled values participate in the illumination calculation to produce the final intensity for that sample point [S1, unofficial].
4.  **Compositing:** Update the compositing scratchpad $(I_{comp}, \alpha_{comp})$ using standard front-to-back compositing equations for each sample $(I, \alpha)$: $\alpha_{new} = \alpha_{comp} + (1 - \alpha_{comp}) \cdot \alpha$, $I_{new} = I_{comp} + (1 - \alpha_{comp}) \cdot \alpha \cdot I$ [S1, unofficial].
5.  **Final Image:** After all samples along a ray are composited, the scratchpad contains the final pixel intensity [S1, unofficial]. Average the sub-samples for each pixel and transform the floating-point intensities to the integer range $[0, 255]$ [S1, unofficial].

**Parameters:**
*   **Resolution:** Examples include $512 \times 341$ for gas rendering [S1, unofficial].
*   **Light Direction:** User-defined, normalized vector [S1, unofficial].
*   **Sub-sampling:** User-controlled distances along the ray [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Memory:** Pre-computing requires two additional memory banks the size of the original data set for $S$ and $G$ [S1, unofficial].
*   **On-the-fly Alternative:** To save memory, gradient and shading can be computed on-the-fly, allowing for view-dependent effects like specular lighting, which are not possible with pre-computed diffuse shading [S1, unofficial].

## Subtopics

### Dual-LUT Transfer Function
A variant that splits shading and color into two sequentially performed 12-bit lookup tables (LUTs) per object, alongside a 4-bit LUT for other attributes [S2, unofficial]. The first 12-bit LUT takes the voxel gradient vector as input to compute shading; its output feeds into the second 12-bit LUT for RGB color lookup [S2, unofficial]. This separation speeds up LUT refresh: if only the viewer position changes, only the shading LUT needs updating, which can be done interactively every frame due to the small LUT size [S2, unofficial]. A pitfall is that 12 bits of the voxel's attribute are reserved for gradient information, leaving only 4 bits for remaining attributes like opacity [S2, unofficial].

### Gradient Filtering
An advanced raycasting technique that performs expensive gradient filtering in addition to transfer function and Phong lighting [S3]. It is considered an "advanced technique" that includes all previous features (TF, Phong lighting) and adds filtering to reduce noise in the gradient field [S3].

## Operating characteristics
*   **Time Complexity:** Preprocessing (shading and gradient) takes approximately 5-10 seconds for typical datasets (e.g., ray caster dataset) on hardware like Core 2 Duo E6300 [S1, unofficial]. Rendering time is approximately 35 seconds for a $512 \times 341$ resolution with one ray per pixel on the same hardware [S1, unofficial]. Gas rendering images at $512 \times 341$ took 83 seconds each [S1, unofficial].
*   **Memory Complexity:** Requires $3 \times N$ memory if pre-computed (Original, Gradient, Shaded), where $N$ is the number of voxels. On-the-fly computation reduces this to $1 \times N$ plus temporary gradient storage [S1, unofficial].
*   **Strengths:** Provides clear 3D structure and material boundaries through shading [S1, unofficial]. Interactive LUT updates are possible with the Dual-LUT variant [S2, unofficial].
*   **Limitations:** Pre-computed shading is view-independent (unless recomputed). High memory usage for pre-computed variants [S1, unofficial].
*   **When to use:** When visual clarity of 3D shapes and boundaries is critical, and interactive performance is not the primary constraint (or on-the-fly computation is used) [S1, unofficial].
*   **When not to use:** When memory is severely constrained and on-the-fly gradient calculation is too slow for the desired frame rate [S1, unofficial].

## Background
The method was developed for Computational Fluid Dynamics (CFD) visualization, specifically for gas visualization and flow field rendering [S1, unofficial]. It was presented by David Ebert et al. in the context of volume rendering methods for CFD [S1, unofficial]. The approach allows for interactive definition of 1D and 2D transfer functions using a simple modeler with boolean operators and primitives [S1, unofficial].

## Sources
[S1] Volume Rendering Methods for Computational Fluid Dynamics Visualization, https://www.researchgate.net/profile/David-Ebert-4/publication/220943451_Volume_Rendering_Methods_for_Computational_Fluid_Dynamics_Visualization/links/00b7d51a73e2892e23000000/Volume-Rendering-Methods-for-Computational-Fluid-Dynamics-Visualization.pdf, fetched 2026-10-27 (unofficial)
[S2] Feature-based Volume Rendering of Simulation Data, https://old.cescg.org/CESCG-2003/MMlejnek/index.html, fetched 2026-10-27 (unofficial)
[S3] AN ADVANCED VOLUME RAYCASTING TECHNIQUE ..., https://pdfs.semanticscholar.org/102e/328f78bd5f5f07b13b172fae5f6cf58c818e.pdf, fetched 2026-10-26
