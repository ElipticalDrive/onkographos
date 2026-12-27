# Early Ray Termination and Culling

Also called: Early Ray Termination, ERT, Culling, Space Skipping

## Overview
Early Ray Termination (ERT) and Culling are acceleration techniques that reduce computational cost by halting ray integration when accumulated opacity reaches a threshold (typically 1.0) or by skipping regions of the volume known to be empty or occluded [G]. Unlike standard ray casting which samples the entire ray length, these methods modify the front-to-back compositing loop to break early, significantly improving performance for opaque or sparse volumes [G].

## Shared principles
The core mechanism shared by all acceleration methods is the reduction of work units (samples, voxels, or pixels) processed per frame while maintaining acceptable visual fidelity [G]. This is achieved through three primary strategies:
1. **Culling/Skipping:** Identifying regions of the volume or ray path that do not contribute to the final image (e.g., empty space, occluded voxels) and bypassing their evaluation [S2, unofficial].
2. **Termination:** Halting the integration loop when the accumulated contribution becomes negligible (e.g., high opacity, low transmittance) [G].
3. **Adaptation:** Varying the computational effort based on local scene complexity or global performance budgets [G].

Mathematically, these methods modify the standard front-to-back compositing loop:
$$ C_{acc} = C_{acc} + C_{sample} \cdot \alpha_{sample} \cdot (1 - \alpha_{acc}) $$
$$ \alpha_{acc} = \alpha_{acc} + \alpha_{sample} \cdot (1 - \alpha_{acc}) $$
by introducing conditions that break the loop early, skip iterations, or reduce the number of $C_{sample}$ queries [G].

## Subtopics

### [Occlusion Clipping with Orthogonal Opacity Map](990-occlusion-clipping-with-orthogonal-opacity-map.md)
Maintains a low-resolution 2D opacity map orthogonal to a major dataset axis to cull entire sub-volume bounding boxes hidden behind opaque surfaces. Choose when rendering texture-based volumes with large occluded regions.

### [Inference Ray Marching and Integration](2148-inference-ray-marching-and-integration.md)
A GPU-accelerated method for real-time neural volume rendering inference that uses occupancy grids for empty-space skipping and adaptive step sizing. Choose when maximizing inference throughput for neural fields is critical.

### [SDF Scaling and Early Ray Termination for Fast Sphere Tracing](3807-sdf-scaling-and-early-ray-termination-for-fast-sphere-tracin.md)
Accelerates sphere tracing by decoupling distance estimation into a low-resolution pre-processing pass and a full-resolution main pass using scaled SDFs. Choose when rendering implicit surfaces with small features at high resolution.

### [Early Ray Termination via Depth Buffer](4716-early-ray-termination-via-depth-buffer.md)
Skips fragment shader execution for rays that have already reached saturation by testing against a depth buffer before processing volume data. Choose when hardware-level culling before sampling is needed to avoid redundant computation in opaque regions.

### [Multi-pass GPU Ray-Casting with Early Ray Termination](7009-multi-pass-gpu-ray-casting-with-early-ray-termination.md)
Splits the ray traversal loop across multiple rendering passes using 2D texture render targets to persist intermediate ray state. Choose when targeting older GPU hardware lacking dynamic flow control for early termination.

### [Early Z-Test Acceleration](8226-early-z-test-acceleration.md)
Applies a hardware optimization before fragment shader execution to discard occluded fragments, enabling immediate processing of the next fragment. Choose when integrating early ray termination and empty-space skipping directly into the rasterization pipeline.

### [Early Ray Termination with Stereo Coherence](18678-early-ray-termination-with-stereo-coherence.md)
Extends early termination to stereoscopic rendering by bounding the right-eye projection of subsequent left-eye rays to prevent visual errors from terminated rays. Choose when rendering stereoscopic volumes where left-eye termination must not corrupt right-eye views.

### Distribution Model SPH
- [S1] Employs an early z-culling technique to cull empty texels, ensuring no computations are wasted on them.
- [S1] Data dependencies are removed (via Equation 4), allowing density computation to be executed in the same pass as force computation.
- [S1] Uses a distribution model instead of the gathering model used in [TH07], avoiding neighborhood searching via texture lookups.

### Run-Length Encoding for Empty Space Skipping
- [S2, unofficial] A technique that compresses sequences of empty (transparent) voxels into compact representations during ray traversal to allow rays to jump directly to the next non-empty segment, minimizing redundant sampling.
- [S2, unofficial] Scan the volume to encode runs of transparent voxels into compact representations.
- [S2, unofficial] During ray casting, use the encoded runs to jump directly to the next non-empty segment along the ray.
- [S2, unofficial] Achieves speedups of 2 to 5 times on datasets like CT scans when integrated into shear-warp volume rendering.

### Hardware-Based Empty Space Skipping
- [S3, unofficial] An optimization that determines empty space prior to each traversal pass using a CPU-computed 3D texture map encoding emptiness for blocks of voxels, locking fragments in empty regions via z-buffer writes.
- [S3, unofficial] Modify intermediate pass: Before each traversal pass, sample coarse grid at current ray position. Determine visibility by a dependent texture lookup [S3, unofficial]. Lock fragments by writing zfar to z-buffer [S3, unofficial].
- [S3, unofficial] Data structure: 3D texture map storing minimum and maximum scalar values per block of 3x3x3 cells (8^3 voxels). Parameterized with minimum/maximum values with respect to the current transfer function [S3, unofficial]. Updated on transfer function modification [S3, unofficial].

### Blinn's Three-Level Culling
- [S4] Level 1: Perform culling in the outer loop corresponding to the y-direction when moving from one scan line to the next.
- [S4] Level 2: Perform culling in the x-direction when moving from one pixel (ray) to another.
- [S4] Level 3: Perform culling in the inner loop in the z-direction, along the ray.
- [S4] Increasing the number of atoms causes the renderer to spend most of its time culling because culling is performed during rendering in the inner loop.

## Background
Early ray termination was introduced as a fundamental optimization for volume rendering to handle opaque surfaces efficiently [G]. The concept of skipping empty space has evolved from simple run-length encoding (RLE) along rays to more complex hierarchical structures like octrees and KD-trees [S2, unofficial]. Hardware-based optimizations, such as early Z-tests, have further integrated these software concepts into the graphics pipeline, allowing for fragment culling before shader execution [S1]. The technique is widely used in medical imaging (CT scans) and scientific visualization, with modern adaptations for neural radiance fields (NeRFs) where inference speed is critical [S2, unofficial].

## Sources
[S1] Adaptive Sampling and Rendering of Fluids on the GPU, https://doi.org/10.2312/vg/vg-pbg08/137-146, fetched 2026-10-26
[S2] volume rendering, https://grokipedia.com/page/Volume_rendering, fetched 2026-10-26 (unofficial)
[S3] Hardware-Based Volume Ray Casting, https://doi.org/10.2312/egt.20031107, fetched 2026-10-26 (unofficial)
[S4] Arts: Accelerated ray-tracing system, https://ieeexplore.ieee.org/abstract/document/4056861/, fetched 2026-10-25
