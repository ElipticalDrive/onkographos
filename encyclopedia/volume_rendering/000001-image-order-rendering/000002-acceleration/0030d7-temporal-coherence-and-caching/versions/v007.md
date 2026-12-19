# Temporal Coherence and Caching


## Overview
Temporal Coherence and Caching exploits the similarity between consecutive frames in a rendering sequence to reduce computational cost by reusing data from previous frames rather than recomputing it from scratch [G]. It solves the problem of redundant ray-marching, shading, or data transfer in dynamic scenes or interactive exploration where camera motion or volume changes are small between iterations [G]. Unlike spatial acceleration methods that optimize a single frame, this family operates across time, leveraging the fact that most pixels or volume segments remain unchanged or change predictably [G].

## Shared principles
The core mechanism shared by all temporal coherence methods is the reduction of work units (samples, voxels, or pixels) processed per frame by maintaining a history of previous rendering states and using a validity check to determine if recomputation is necessary [G]. This is achieved through three primary strategies:
1. **Change Detection:** Identifying regions (pixels, tiles, or voxels) that have changed since the last frame using metrics such as hash comparison, depth testing, or dirty-region tracking [G].
2. **Reuse/Reprojection:** Retrieving cached data (colors, positions, or integrals) from previous frames and transforming it into the current frame's coordinate system using motion vectors or camera matrices [G].
3. **Blending/Clamping:** Combining the current frame's computed values with the reused history to reduce noise or artifacts, often constrained by local bounds to prevent bleeding across edges [S1, unofficial].

Mathematically, for a pixel $p$, the final color $C_{final}$ is often derived from the current frame's color $C_{curr}$ and the history buffer's color $C_{hist}$:
$$ C_{final} = C_{curr} \cdot (1 - \alpha) + C_{hist} \cdot \alpha $$
where $\alpha$ is a blending factor determined by temporal stability or reprojection confidence [S1, unofficial]. If the change detection indicates no change, $C_{final} = C_{hist}$ [G].

## Subtopics

### [Inter-Ray Coherency](1030-inter-ray-coherency.md)
Inter-Ray Coherency is an acceleration technique for volume ray casting that reduces redundant ray-surface intersection tests by exploiting spatial correlation between adjacent rays. It solves the problem of high computational cost in first-hit ray casting, where many neighboring rays traverse similar voxel paths and encounter the same iso-surface portions. Unlike standard ray casting which processes each ray independently, or [Marching Caches](10066-marching-caches.md) which maintains an explicit shared cache structure, Inter-Ray Coherency uses a simple buffer to store the traversal state of the "last" ray, allowing subsequent rays to skip intersection tests if they visit the same cells.

### [Image-Based Rendering for Volume Surfaces](1383-image-based-rendering-for-volume-surfaces.md)
Image-Based Rendering (IBR) for Volume Surfaces is an acceleration technique that reduces the computational cost of volume visualization by caching a previously fully volume-rendered view (the "keyview") and generating novel views by reusing this cached image via texture mapping, rather than ray-casting the entire image. It solves the problem of interactive rendering for large volumetric datasets (e.g., $>1024^3$) by exploiting temporal coherence: when the camera moves slightly, most of the previously visible surface remains visible, allowing the renderer to skip ray-casting for those pixels and only compute newly visible regions. This approach achieves an average speedup of an order of magnitude over traditional volume rendering with minimal image quality loss.

### [Temporal Differential Rendering](5499-temporal-differential-rendering.md)
Temporal differential rendering reduces per-frame computational cost by skipping the rendering of screen regions that have not changed since the previous frame. It solves the problem of redundant ray-marching or shading work in dynamic scenes where only small portions of the volume or camera view update between iterations [G]. Unlike [Reprojection with Temporal Accumulation](8337-reprojection-with-temporal-accumulation.md), which blends historical buffers to reduce noise, this method performs a binary check for change and completely bypasses the rendering pipeline for clean regions [G].

### [Reprojection with Temporal Accumulation](8337-reprojection-with-temporal-accumulation.md)
Reprojection with Temporal Accumulation is a technique to stabilize voxel rendering over time by blending the current frame's color with the accumulated color from the previous frame, using camera motion vectors to align pixels. It sets itself apart from sibling methods by operating directly on the final radiance image in screen space, leveraging temporal coherence to reduce noise and aliasing without requiring per-voxel state caching or complex model coefficient tracking.

### [Dynamic Cache Depth Scheduling](13915-dynamic-cache-depth-scheduling.md)
Dynamic Cache Depth Scheduling is a heuristic strategy that adjusts the depth of reuse and cached parameters in subsequent frame renderings based on the intensity of decoding calculations in the current frame. It maintains image rendering quality without significant decrease or fluctuation due to cached results and suppresses rapid appearance changes caused by sudden cache flushing. Unlike static caching, which may cause rendering errors if appearance parameters are maintained too long, this method dynamically balances performance and quality by varying how many previous frames' results are reused.

### [Temporal Reuse of Voxel Contributions](21611-temporal-reuse-of-voxel-contributions.md)
Temporal Reuse of Voxel Contributions is an optimization for animated volume rendering sequences that reduces computational load by caching segment integrals from prior frames and updating only changed regions in the current frame. Unlike sibling methods that rely on image-space reprojection or fixed-resolution voxel grids, this technique operates by reusing accumulated radiative transfer results along ray segments, making it suitable for time-varying data such as fluid simulations.

### [Rendered Feedback Information](22990-rendered-feedback-information.md)
Rendered Feedback Information is a lazy evaluation scheme for managing the GPU-to-CPU feedback of traversed octree nodes in volume rendering. It solves the problem of keeping necessary volume data in the CPU cache pool by collecting node indices only when they are actively accessed or require subdivision, relying on an LRU mechanism to evict unused data automatically. It differs from active tree maintenance methods by eliminating the need to explicitly send collapse or removal information; if a node is no longer traversed, it simply stops appearing in the feedback list, allowing the cache to replace it naturally.

### 4D Volume Caching
- **Definition:** A technique for rendering 4D data where all time steps are cached in graphics memory as an array of 3D textures, allowing fast switching between timesteps without data transfer during rendering [S1, unofficial].
- **Steps:**
    1. Allocate an array of `GLuint` textures for `nTimesteps` [S1, unofficial].
    2. For each timestep `i`, bind the texture, set parameters, and upload data using `glTexImage3D` with format `GL_INTENSITY`/`GL_LUMINANCE` and type `GL_UNSIGNED_BYTE` [S1, unofficial].
    3. Initialize `curTimeStep` to 0 [S1, unofficial].
    4. During draw, increment `curTimeStep` modulo `nTimesteps`, bind the corresponding texture from the array, and draw [S1, unofficial].
- **Parameters:** Texture target: `GL_TEXTURE_3D`; Internal format: `GL_INTENSITY` [S1, unofficial].

### Multi-resolution GPU cache for INR
- **Definition:** Addresses the rendering side with a multi-resolution GPU cache for INR-compressed volumes [S2, unofficial].
- **Performance:** Achieves a 5× rendering speedup, sufficient for interactive exploration of a 0.96 TB DNS dataset at 92 FPS on a consumer GPU [S2, unofficial].

### Temporal Coherence Measurement
- **Definition:** Temporal coherence is defined as the mean of individual voxels' standard deviations over a time span $[t_1, t_2]$, treating each voxel as an independent variable [S3, unofficial].
- **Formulas:**
    - Mean: $\text{Mean} = \frac{1}{A} \sum_{t,i,j} v_{ij}^t$, where $v_{ij}^t$ is the value of voxel $i$ at time step $t$, and $A$ is the total number of voxels in the subvolume across all time steps [S3, unofficial].
    - Standard Deviation: $\text{Standard Deviation} = \sqrt{\frac{1}{A} \sum_{t,i,j} (v_{ij}^t - \text{Mean})^2}$, computed in a one-pass bottom-up octree construction manner, equivalent to standard statistical formula [S3, unofficial].
    - Voxel Standard Deviation: $s(v_x) = \sqrt{\frac{1}{t_2 - t_1 + 1} \sum_{t=t_1}^{t_2} (v_x^t - \bar{v}_x)^2}$, where $s(v_x)$ is voxel $v_x$'s standard deviation in time span $[t_1, t_2]$, and $n$ is the number of voxels within the subvolume [S3, unofficial].
    - Temporal Coherence: $\text{Temporal Coherence} = \frac{1}{n} \sum_{x=1}^{n} s(v_x)$, where $s(v_x)$ is the voxel's standard deviation in the time span, and $n$ is the number of voxels in the subvolume [S3, unofficial].
- **Comparison:** This temporal coherence measure is more effective than overall standard deviation in 4D space because spatial domain variation at an individual time step does not affect the measurement, allowing detection of coherence in subvolumes lacking spatial coherence [S3, unofficial].

### Cache-aware Ray Propagation with Thread Block Synchronization
- **Definition:** A method to maximize texture buffer (TB) size to exploit spatial locality, requiring fewer resident TBs. It synchronizes threads of the same thread block (TB) at regular intervals to realize synchronous ray propagation, specifically for viewpoints with relatively large strides [S4, unofficial].
- **Performance:** Experimental results indicate the cache-aware method doubles the worst rendering performance compared to those provided by the CUDA and OpenCL software development kits [S4, unofficial].

### Cache Coherency Reordering
- **Definition:** Reordering tetrahedra when performing the view sort to eliminate cache stalls during rendering, as tetrahedra are accessed by their view and not memory storage order [S5, unofficial].
- **Pitfall:** There was an overall slowdown because the sorting routine was slowed down by moving more data, so future work is needed to find effective caching strategies [S5, unofficial].

### Temporal Rendering Time Estimation
- **Definition:** Estimates current frame rendering time by averaging the times of the three immediately preceding frames, leveraging temporal coherence [S6, unofficial].
- **Steps:**
    1. Store the rendering times of the three most recently rendered frames [S6, unofficial].
    2. Calculate the arithmetic mean of these three stored times [S6, unofficial].
- **Usage:** Used for ray step size control in interactive exploration scenarios where a temporal sequence of frames is generated [S6, unofficial].

### Task-Based Rendering Time Estimation
- **Definition:** Estimates rendering time by averaging a random subset of previously executed rendering jobs [S6, unofficial].
- **Steps:**
    1. From a task set of rendering jobs, randomly select 15% of the jobs [S6, unofficial].
    2. Compute the arithmetic mean of the rendering times of the selected jobs [S6, unofficial].
- **Comparison:** Assumes homogeneous rendering time behavior; performs well when parameters are stable or for batched tasks, but fails to capture substantial per-frame variability [S6, unofficial].

### Buffer Reuse Technique
- **Definition:** A technique to accelerate interactive scene manipulation by avoiding redundant rendering of unchanged objects [S7].
- **Steps:** The pre-rendered buffers of the frozen objects are reused to decrease computational load [S7].

## Background
Temporal coherence has been a fundamental concept in computer graphics since the early days of animation and interactive visualization [G]. In volume rendering, the high computational cost of ray marching or ray casting makes temporal reuse particularly valuable for interactive applications [G]. Early implementations focused on simple frame buffering and dirty-region tracking for static scenes with moving cameras [G]. As hardware capabilities increased, techniques evolved to include more sophisticated reprojection methods, such as those used in modern real-time ray tracing and neural rendering (e.g., NeRF) [G]. The integration of temporal coherence with compression techniques like INR (Implicit Neural Representations) and multi-resolution caching has further expanded its applicability to massive datasets [S2, unofficial].

## Sources
[S1] PDF Slide 1, https://www.nvidia.com/content/GTC/documents/1102_GTC09.pdf, fetched 2026-10-29 (unofficial)
[S2] PDF Deep Learning Methods and Neural Representations for Scientific Volume ..., https://www.cs.uoregon.edu/Reports/AREA-202603-Mathai.pdf, fetched 2026-10-27 (unofficial)
[S3] NASA Technical Reports Server (NTRS) 20000069008: Fast Time-Varying Volume Rendering Using Time-Space Partition (TSP) Tree, https://archive.org/details/NASA_NTRS_Archive_20000069008, fetched 2026-10-26 (unofficial)
[S4] PDF Volume Rendering Methods for Computational Fluid Dynamics Visualization, https://www.researchgate.net/profile/David-Ebert-4/publication/220943451_Volume_Rendering_Methods_for_Computational_Fluid_Dynamics_Visualization/links/00b7d51a73e2892e23000000/Volume-Rendering-Methods-for-Computational-Fluid-Dynamics-Visualization.pdf, fetched 2026-10-27 (unofficial)
[S5] Volume Visualization and Volume Rendering Techniques, https://www.cs.unh.edu/~cs880/visualization/Meissner-VolRenderingEGTutorial-rdb.pdf, fetched 2026-10-27 (unofficial)
[S6] ENTIRE: Learning-based Volume Rendering Time Prediction, https://doi.org/10.48550/arxiv.2501.12119, fetched 2026-10-26 (unofficial)
[S7] A General Implicit Framework for Fast NeRF Composition and Rendering, https://doi.org/10.1609/aaai.v38i3.27952, fetched 2026-10-29
