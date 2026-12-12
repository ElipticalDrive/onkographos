# Resolution Adaptation
Also called: Adaptive Resolution, Dynamic Resolution, Multiresolution Rendering

## Overview
Resolution Adaptation encompasses techniques that modulate the spatial sampling rate or output resolution of a volume rendering pipeline to balance visual fidelity against computational cost [G]. This family is distinct from sibling methods like [Random Pixel Subsampling](1668-random-pixel-subsampling.md) or [Spatiotemporal Importance Sampling](4696-spatiotemporal-importance-sampling.md) because it primarily targets the *spatial resolution* of the output buffer or the *grid resolution* of the volume representation, rather than just the number of samples per ray or the temporal stability of the image [G].

## Shared principles
The core mechanism shared by all children is the deviation from a fixed, uniform sampling strategy [G]. Instead of casting a constant number of rays or samples per pixel/ray, the method computes a metric (such as gradient magnitude, rendering error, or temporal difference) and uses it to modulate the sampling rate or resolution [G].

Mathematically, this often involves a control loop:
1. **Metric Evaluation:** Compute a scalar value $M$ representing local complexity or error [G].
2. **Adaptation:** Adjust a parameter $P$ (step size $\Delta t$, resolution $R$, or sampling probability $w$) based on $M$ [G].
3. **Rendering/Training:** Execute the volume integral or loss computation with the adjusted parameter [G].

Common adaptation laws include:
* **Step Size Adaptation:** $\Delta t \propto \frac{1}{M}$ or $\Delta t = \min(\Delta t_{max}, \max(\Delta t_{min}, \frac{k}{M}))$ [G].
* **Resolution Control:** $R_{new} = R_{old} + \alpha \cdot (t_{target} - t_{actual})$ or threshold-based switching [G].
* **Probability Weighting:** $w_i \propto M_i$ for importance sampling [G].

All methods in this family aim to maintain visual fidelity while reducing the total number of volume queries [G].

## Subtopics

### [Level-of-detail (LOD) methods](1007-level-of-detail-lod-methods.md)
Level-of-detail (LOD) methods maintain interactive frame rates during viewpoint interaction by dynamically adjusting the resolution or quality of the volume rendering. Unlike static pre-computed LODs, these methods adapt in real-time to user manipulation, trading visual fidelity for speed by rendering lower-quality approximations during interaction and higher-quality results for the final image. They are distinguished from sibling methods like [Dynamic Volume Resolution & Alpha Mask Update](2539-dynamic-volume-resolution-alpha-mask-update.md) by their primary focus on reducing computational load through coarser sampling or simplified geometry rather than updating alpha masks or splitting frames.

### [Dynamic Volume Resolution & Alpha Mask Update](2539-dynamic-volume-resolution-alpha-mask-update.md)
This method dynamically adjusts the voxel grid resolution and the active spatial bounding box (AABB) of a neural volume representation during training. It solves the problem of inefficient memory usage and slow convergence by initially training in a low-resolution, coarse space and progressively refining the grid density and spatial extent as the model learns [G]. It differs from static resolution methods by coupling resolution upscaling with alpha mask updates, ensuring that the volume only occupies the space containing visible geometry, thereby pruning empty background space.

### [Dynamic Resolution Adaptation](2683-dynamic-resolution-adaptation.md)
Dynamic Resolution Adaptation dynamically adjusts the render viewport reduction factor based on the previous frame's render time and an allocated time budget to maintain a target frame rate. It sets itself apart from static resolution schemes by continuously modulating the output resolution based on per-frame timing metrics rather than using fixed blending factors [G].

### [Resolution and Frame Splitting](2871-resolution-and-frame-splitting.md)
Resolution and Frame Splitting is an image-order volume rendering acceleration technique that reduces computational load by lowering spatial resolution and distributing rendering work across multiple frames. It addresses high ray-marching costs in real-time volume rendering for large-scale effects like volumetric clouds. It applies fixed, coarse-grained resolution reductions or temporal splitting strategies rather than fine-grained, metric-driven per-pixel sampling adjustments.

### [Mixed-Resolution Multi-Volume Rendering](3193-mixed-resolution-multi-volume-rendering.md)
Mixed-resolution multi-volume rendering is a technique where different channels of a multi-volume dataset are rendered at different resolution levels to save memory and reduce sample evaluation. It addresses the inefficiency of applying a uniform high resolution to all channels when some possess lower frequency content or lower visual importance. It sets itself apart from sibling methods like [Level-of-detail (LOD) methods](1007-level-of-detail-lod-methods.md) by operating on a per-channel basis within a single ray traversal, rather than switching the entire dataset's resolution or using spatial partitioning for the whole volume [G].

### [Volume Level-of-Detail (LOD) Rendering](4614-volume-level-of-detail-lod-rendering.md)
Volume Level-of-Detail (LOD) Rendering is a method that maximizes image quality within user-specified frame rate and system constraints (RAM, texture memory, bandwidth) by adaptively modifying the set of rendered octree cells. It solves the problem of maintaining interactivity for large datasets by dynamically adjusting the resolution of the volume representation based on viewing parameters and hardware limits. Unlike static LOD methods that precompute fixed levels, this approach maintains an "active cut" of the octree, splitting or merging nodes every frame to balance visual fidelity against rendering cost. It differs from sibling methods like [Dynamic Volume Resolution & Alpha Mask Update](2539-dynamic-volume-resolution-alpha-mask-update.md) by explicitly managing a hierarchical cut of non-leaf nodes rather than just updating alpha masks or global resolution scales.

### [Focus and Context Multiresolution Rendering](8163-focus-and-context-multiresolution-rendering.md)
Focus and Context Multiresolution Rendering balances processing capacity between a high-detail focus region and a lower-detail context region to improve interactivity in time-critical applications. It solves the problem of limited hardware resources by decomposing the rendering task into two passes with distinct parameters, explicitly trading seamless integration for speed.

### [Multiresolution Atlas Buffer (MAB)](8219-multiresolution-atlas-buffer-mab.md)
The Multiresolution Atlas Buffer (MAB) is an acceleration wrapper for Direct Volume Rendering (DVR) in Virtual Reality (VR) that reduces ray density adaptively based on peripheral vision and Head-Mounted Display (HMD) lens distortion, then reconstructs the full-resolution image via compositing. It differs from standard foveated rendering by not requiring high-speed eye-tracking hardware; instead, it leverages the fixed nature of HMD lenses and the non-uniform resolution of the human visual system to create a static, gaze-centered resolution map. Unlike sibling methods that modify the ray traversal itself (e.g., [Level-of-detail (LOD) methods](1007-level-of-detail-lod-methods.md)) or dynamic volume resolution ([Dynamic Volume Resolution & Alpha Mask Update](2539-dynamic-volume-resolution-alpha-mask-update.md)), MAB operates as a "bracket" around existing raycasters, modifying ray construction and post-traversal compositing.

### Mixed Resolution Scene Rendering
Combines full-resolution scene elements with low-resolution high-density volume data by rendering the volume to off-screen targets and projecting them onto a quad [S1]. Setup involves two off-screen cameras (one per eye) updating each frame, two low-resolution render targets (e.g., 200x200), and a quad that moves in front of the user. Each frame, the low-resolution render targets for each eye (containing volume data and expensive shaders) are drawn, followed by the scene normally at full resolution (meshes, UI), and finally the quad is drawn in front of the user to project the low-res renders onto it [S1].

## Background
Not given in the sources.

## Sources
[S1] Volume rendering - Mixed Reality | Microsoft Learn, https://learn.microsoft.com/en-us/windows/mixed-reality/develop/native/volume-rendering, fetched 2026-10-27
