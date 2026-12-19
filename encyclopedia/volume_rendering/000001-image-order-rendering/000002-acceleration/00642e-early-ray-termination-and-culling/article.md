# Early Ray Termination and Culling

Also called: Early Ray Termination, ERT, Culling, Empty Space Skipping

## Overview
Early Ray Termination (ERT) and Culling are acceleration techniques that reduce the computational cost of volume rendering by halting the integration loop or skipping sample evaluations when the accumulated contribution to the final image becomes negligible or when the ray traverses empty space [S2, unofficial]. Unlike [Adaptive Sampling and Resolution](1412-adaptive-sampling-and-resolution.md) which varies step size or resolution, or [Kernel Selection](1647-kernel-selection.md) which changes the interpolation method, these methods focus on reducing the *number* of samples processed per ray by exploiting opacity accumulation and spatial sparsity [S2, unofficial]. They solve the problem of redundant computation in dense or semi-transparent volumes where front-to-back compositing would otherwise process many samples that contribute negligibly to the final color [S2, unofficial].

## Shared principles
Builds on the shared principles of [Acceleration](18-acceleration.md), which covers the core mechanism of reducing work units through culling, termination, and adaptation [G].

## Subtopics

### [Occlusion Clipping with Orthogonal Opacity Map](990-occlusion-clipping-with-orthogonal-opacity-map.md)
An acceleration technique for texture-based volume rendering that skips or reduces the rendering of sub-volumes (bricks) that are hidden behind opaque surfaces. It solves the problem of inefficient per-voxel occlusion testing in object-order rendering by operating at the sub-volume level, projecting the accumulated opacity of the rendered frame onto a 2D map to cull fully occluded bricks and clip partially occluded ones. Unlike [Early Ray Termination via Depth Buffer](4716-early-ray-termination-via-depth-buffer.md) which tests occlusion per-ray or per-voxel, this method tests occlusion at the coarse sub-volume granularity, making it particularly effective for datasets with many non-empty voxels and significant internal occlusion.

### [Inference Ray Marching and Integration](2148-inference-ray-marching-and-integration.md)
A GPU-accelerated algorithm that traces rays through a sparse voxel grid or density field to collect 3D positions, directions, step sizes, and t-values for real-time neural rendering inference. It solves the inefficiency of uniform sampling by skipping empty regions using a density bitfield or occupancy grid, dynamically allocating memory based on actual occupancy rather than fixed worst-case bounds.

### [SDF Scaling and Early Ray Termination for Fast Sphere Tracing](3807-sdf-scaling-and-early-ray-termination-for-fast-sphere-tracin.md)
This method accelerates sphere tracing by decoupling the distance estimation from the final high-resolution rendering into a two-pass pipeline: a low-resolution pre-processing pass and a full-resolution main pass. It solves the performance bottleneck of standard sphere tracing by using a single low-resolution buffer to provide a "head start" for full-resolution rays, positioning them closer to surfaces, while applying SDF scaling to ensure small features are not missed at low resolution. Unlike [Inverse Pyramid Rendering](18004-acceleration-structures-and-traversal.md) which uses a pyramidal render target hierarchy and filtering, this method uses a single low-resolution buffer, reducing memory cost and complexity while offering similar quality.

### [Early Ray Termination via Depth Buffer](4716-early-ray-termination-via-depth-buffer.md)
An acceleration technique for volume rendering that skips fragment shader execution for rays that have already accumulated sufficient opacity to be considered visually saturated. It solves the problem of redundant computation in dense or semi-transparent volumes where front-to-back compositing would otherwise process many samples that contribute negligibly to the final color. Unlike sibling methods that may use precomputed opacity maps or inference, this method leverages the GPU's hardware depth buffer (Z-buffer) to perform occlusion culling directly during the rendering pipeline, effectively killing fragments before they incur the cost of texture sampling and shading.

### [Multi-pass GPU Ray-Casting with Early Ray Termination](7009-multi-pass-gpu-ray-casting-with-early-ray-termination.md)
A stream-based rendering technique that implements direct volume ray casting by splitting the ray traversal loop across multiple rendering passes, using 2D texture render targets to persist intermediate ray state. It solves the limitation of early GPU hardware (specifically Pixel Shader 2.0 era) which lacked dynamic flow control, preventing single-pass ray marchers from terminating rays early. By decoupling ray integration from termination checks, it achieves significant performance gains over unaccelerated ray casting and slice-based volume rendering (SBVR) through early ray termination and empty-space skipping.

### [Early Z-Test Acceleration](8226-early-z-test-acceleration.md)
A hardware-level optimization for image-order volume rendering that leverages the graphics pipeline's depth testing mechanism to skip fragment shader execution. It solves the problem of redundant computation along ray paths where the accumulated opacity is already sufficient to occlude background geometry or where the ray traverses empty space. Unlike software-based early ray termination which requires explicit loop checks, this method offloads the termination decision to the fixed-function depth unit, enabling the fragment processor to immediately process the next incoming fragment. It relies on single-pass hardware depth comparison without pre-computed occlusion maps or multi-pass depth buffer management.

### [Early Ray Termination with Stereo Coherence](18678-early-ray-termination-with-stereo-coherence.md)
An acceleration technique for stereoscopic volume rendering that allows rays to terminate when accumulated opacity reaches 1.0, while ensuring that samples ignored by the left-eye ray do not cause visual errors in the right-eye view. It differs from standard early termination by bounding the right-eye projection of subsequent left-eye rays to prevent the accumulation of data from unknown regions behind the termination point.

### Distribution Model SPH
*   **Step:** Employs an early z-culling technique to cull empty texels, ensuring no computations are wasted on them [S1]. Data dependencies are removed (via Equation 4), allowing density computation to be executed in the same pass as force computation [S1].
*   **Comparison:** Uses a distribution model instead of the gathering model used in [TH07], avoiding neighborhood searching via texture lookups [S1].

### Run-Length Encoding for Empty Space Skipping
*   **Definition:** A technique that compresses sequences of empty (transparent) voxels into compact representations during ray traversal to allow rays to jump directly to the next non-empty segment, minimizing redundant sampling [S2, unofficial].
*   **Step:** Scan the volume to encode runs of transparent voxels into compact representations. During ray casting, use the encoded runs to jump directly to the next non-empty segment along the ray [S2, unofficial].
*   **Number:** Achieves speedups of 2 to 5 times on datasets like CT scans when integrated into shear-warp volume rendering [S2, unofficial].

### Hardware-Based Empty Space Skipping
*   **Definition:** An optimization that determines empty space prior to each traversal pass using a CPU-computed 3D texture map encoding emptiness for blocks of voxels, locking fragments in empty regions via z-buffer writes [S3, unofficial].
*   **Step:** Modify intermediate pass: Before each traversal pass, sample coarse grid at current ray position. Determine visibility by a dependent texture lookup [S3, unofficial]. Lock fragments by writing zfar to z-buffer [S3, unofficial].
*   **Layout:** Data structure: 3D texture map storing minimum and maximum scalar values per block of 3x3x3 cells (8^3 voxels) [S3, unofficial]. Parameterized with minimum/maximum values with respect to the current transfer function [S3, unofficial]. Updated on transfer function modification [S3, unofficial].

### Blinn's Three-Level Culling
*   **Step:** Level 1: Perform culling in the outer loop corresponding to the y-direction when moving from one scan line to the next [S4]. Level 2: Perform culling in the x-direction when moving from one pixel (ray) to another [S4]. Level 3: Perform culling in the inner loop in the z-direction, along the ray [S4].
*   **Pitfall:** Increasing the number of atoms causes the renderer to spend most of its time culling because culling is performed during rendering in the inner loop [S4].

## Background
The concept of early ray termination originated with the realization that in front-to-back compositing, once the accumulated opacity $\alpha_{acc}$ approaches 1.0, subsequent samples contribute negligibly to the final color [G]. Early implementations focused on software-based checks within the ray-marching loop [G]. As GPU hardware evolved, acceleration shifted to hardware-level optimizations, such as leveraging the Z-buffer for early culling (Early Z-Test) [S3, unofficial] and multi-pass techniques to bypass shader limitations regarding dynamic termination [S3, unofficial]. The introduction of sparse data structures like octrees and density bitfields further refined empty space skipping, allowing rays to leap over large volumes of transparent data [S2, unofficial].

## Sources
[S1] Adaptive Sampling and Rendering of Fluids on the GPU, https://doi.org/10.2312/vg/vg-pbg08/137-146, fetched 2026-10-26
[S2] volume rendering, https://grokipedia.com/page/Volume_rendering, fetched 2026-10-26 (unofficial)
[S3] Hardware-Based Volume Ray Casting, https://doi.org/10.2312/egt.20031107, fetched 2026-10-26 (unofficial)
[S4] Arts: Accelerated ray-tracing system, https://ieeexplore.ieee.org/abstract/document/4056861/, fetched 2026-10-25
