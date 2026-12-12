# Image-aligned Splatting

Also called: Image-Aligned Sheet-Buffered Splatting, slab-based splatting

## Overview
Image-aligned splatting is a volume rendering method that eliminates popping and color bleeding artifacts by aligning compositing sheets with the image plane at all times, rather than with the volume grid axes [S2, unofficial][S4, book][S6]. It solves the discontinuity issues inherent in axis-aligned sheet-buffer splatting by advancing a slab across the volume and projecting only the kernel slices intersecting that slab [S3, unofficial][S4, book]. Unlike its sibling [Image-Parallel Sheet Buffer Splatting](21326-image-parallel-sheet-buffer-splatting.md), which fixes the sheet orientation to the volume, this method adapts to the view, providing the most accurate reconstruction of the voxel field prior to compositing among splatting methods [S2, unofficial][S4, book].

## How it works
**Inputs:** Volume dataset (scalar field), transfer function (mapping density to color/opacity), viewing parameters (viewpoint, direction, projection matrix) [G].
**Outputs:** Final image (color and opacity buffers) [G].

**Data Structures:**
*   **Slab:** A 3D region of the volume defined by two planes parallel to the image plane, separated by a thickness $\Delta s$ [S2, unofficial][S3, unofficial][S4, book].
*   **Sheet Buffer:** A 2D buffer (color and opacity) aligned with the image plane, storing the accumulated contributions of the current slab [S2, unofficial][S4, book].
*   **Occlusion Map:** A 2D buffer used for early splat elimination, tracking accumulated opacity to cull invisible splats [S3, unofficial].

**Steps:**
1.  **Kernel Preparation:** Compute kernel sections using a kernel base distribution and a scaling factor [S1, unofficial]. Stack sections to form a single kernel [S1, unofficial]. For perspective viewing, stretch the footprints of the voxels as a function of depth to act as lowpass filters [S4, book].
2.  **Slab Initialization:** Define the initial slab position at the back of the volume (relative to the viewer) [G].
3.  **Slab Advancement:** Advance the slab across the volume in the viewing direction [S2, unofficial][S4, book].
4.  **Kernel Slicing and Projection:** Identify all voxel kernels that intersect the current slab [S4, book]. Clip all voxel kernels that overlap the slab to the slab boundaries [S3, unofficial]. Slice and project the intersecting kernels [S2, unofficial][S4, book]. Pre-integrate kernel slices into footprints [S3, unofficial][S4, book]. This allows efficient rasterization.
5.  **Splatting into Sheet Buffer:** Transform voxel centers to screen space [S3, unofficial]. **Early Splat Elimination:** Index the occlusion map to test visibility. Rasterize the voxel footprint into the sheet buffer only if visible [S3, unofficial]. Note: Invisible voxels must still be transformed to determine occlusion [S3, unofficial]. Add all splats within the slab to the sheet buffer. Do **not** composite within the slab; simply sum the contributions [S2, unofficial][S4, book]. Use an alpha-blend operator to compose kernel sections that fall within the same sheet-bucket to provide smoother color transitions [S1, unofficial].
6.  **Sheet Compositing:** Composite the current sheet buffer with the previous sheet buffer (back-to-front) [S2, unofficial][S3, unofficial]. Update the occlusion map by performing a convolution operation after each sheet-buffer composite [S3, unofficial]. This operation can be limited to buffer tiles that received splat contributions in the current slab [S3, unofficial].
7.  **Iteration:** Repeat steps 3-6 until the slab has passed through the entire volume [G].

**Formulas:**
The color, opacity, and density terms are calculated as averages over the slab interval $\Delta s$ [S3, unofficial]:

$$
C_\lambda(s_i) = \frac{\int_{i\Delta s}^{(i+1)\Delta s} C_\lambda(s) ds}{\Delta s}
$$

$$
\alpha(s_i) = \frac{\int_{i\Delta s}^{(i+1)\Delta s} \alpha(s) ds}{\Delta s}
$$

$$
f(s_i) = \frac{\int_{i\Delta s}^{(i+1)\Delta s} f(s) ds}{\Delta s}
$$

**Parameters:**
*   $\Delta s$: Slab width. Must be chosen to balance accuracy and performance [G]. If $\Delta s$ is too large, aliasing increases; if too small, overhead increases [G].

**Edge Cases and Pitfalls:**
*   **Popping Artifacts:** Unlike axis-aligned methods, this method eliminates popping artifacts caused by switching compositing orders when the viewing direction changes [S2, unofficial][S4, book][S6].
*   **Color Bleeding:** By reconstructing the opacity layer accurately within the slab before compositing, it prevents color bleeding from voxels in consecutive sheets [S2, unofficial][S4, book].
*   **Classification Loss:** Splatting introduces low-pass filtering via sample averaging across $\Delta s$. If data values (density) are splatted before classification, the original density is lost, aggravating the partial volume effect and making classification an unsolved problem [S3, unofficial]. Therefore, this method is best suited for post-classified rendering [S4, book].
*   **Performance:** It is more expensive than other splatting methods because each voxel is considered more than once (multiple splatting) [S2, unofficial][S4, book].
*   **Perspective Undersampling:** Divergence of rays under perspective viewing causes undersampling of volume portions further from the viewpoint. Stretched kernels act as lowpass filters to mitigate aliasing in these areas [S4, book].

## Subtopics

### Westover Plane Compositing
A technique to reduce image jumping during rotation by summing color and opacity in lattice planes perpendicular to the viewing direction, then compositing the planes as a whole [S7, unofficial]. It chooses the coordinate plane orientation (i,j,k) most perpendicular to the viewing direction, sums color and opacity in each lattice plane using splats, and composites the resampled planes back-to-front [S7, unofficial]. However, when the viewing direction changes such that a different coordinate plane becomes most perpendicular, a strong image jump can result [S7, unofficial]. This method was not implemented in some hardware pipelines because hardware compositing only uses data from the graphics pipeline; compositing the planes would require slow software compositing or loading into texture memory [S7, unofficial].

## Operating characteristics
*   **Accuracy:** Provides the most accurate reconstruction of the voxel field prior to compositing among splatting methods [S2, unofficial][S4, book]. It eliminates both color bleeding and popping artifacts [S2, unofficial][S4, book].
*   **Quality:** Offers rendering quality similar to raycasting but produces smoother images due to z-averaged kernels and anti-aliasing from larger Gaussian filters [S5]. It is less likely to miss high-frequency detail compared to raycasting [S5].
*   **Performance:** More expensive than other splatting methods due to the multiple splatting of a voxel [S2, unofficial][S4, book]. It is slower than raycasting for datasets with a low number of non-contributing samples, but better for datasets with a small number of relevant voxels and sheet buffers [S5].
*   **Suitability:** Best suited for post-classified rendering because density and gradient fields are reconstructed accurately in each sheet [S4, book]. Rotational angiography visualization benefits from this algorithm, while typical semitransparent scientific data may benefit more from raycasting [S5].
*   **Limitations:** Classification is an unsolved problem if applied before splatting due to smoothing [S3, unofficial].

## Background
Image-aligned splatting was proposed to solve the popping and color bleeding artifacts inherent in axis-aligned sheet-buffered splatting [S2, unofficial][S4, book]. Axis-aligned methods organize grid points into sheets parallel to the volume face most parallel to the image plane, which causes sudden switches in compositing order when the viewing direction changes [S2, unofficial][S4, book]. Image-aligned splatting aligns the compositing sheet with the image plane at all times by advancing a slab across the volume [S2, unofficial][S4, book]. It builds on the sheet-buffer concept but differs by slicing and projecting kernels intersecting the slab, ensuring each voxel is considered more than once [S4, book]. The method is also related to Westover's plane compositing, which attempts to reduce jumping by compositing planes perpendicular to the view, but suffers from jumps when the plane orientation changes [S7, unofficial].

## Sources
[S1] Splatting multiresolution volume data using the feature graph, http://hdl.handle.net/2117/86461, fetched 2026-10-26 (unofficial)
[S2] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S3] Volume Visualization and Volume Rendering Techniques, https://www.cs.unh.edu/~cs880/visualization/Meissner-VolRenderingEGTutorial-rdb.pdf, fetched 2026-10-27 (unofficial)
[S4] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
[S5] A Practical Evaluation of Popular Volume Rendering ..., https://courses.cs.duke.edu/spring03/cps296.8/papers/PracticalEvaluationofVolumeRenderingAlgorithms.pdf, fetched 2026-10-29
[S6] PDF Eliminating Popping Artifacts in Sheet Buffer-Based Splatting, https://www3.cs.stonybrook.edu/~mueller/papers/pop.pdf, fetched 2026-10-29
[S7] Applications of texture mapping to volume and flow visualization, https://digital.library.unt.edu/ark:/67531/metadc626633/?q=volume splatting, fetched 2026-10-28 (unofficial)
