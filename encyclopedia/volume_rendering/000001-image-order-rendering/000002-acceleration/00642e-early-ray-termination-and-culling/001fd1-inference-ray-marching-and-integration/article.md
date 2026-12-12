# Inference Ray Marching and Integration

Also called: Inference Ray Marching, Ray Marching for Inference

## Overview
Inference Ray Marching and Integration is a GPU-accelerated algorithm that traces rays through a sparse voxel grid or density field to collect 3D positions, directions, step sizes, and t-values for real-time neural rendering inference [S1, S2, unofficial][S4, unofficial]. It solves the inefficiency of uniform sampling by skipping empty regions using a density bitfield or occupancy grid, dynamically allocating memory based on actual occupancy rather than fixed worst-case bounds [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
The method takes ray origins $\mathbf{o}$ and directions $\mathbf{d}$ (float $[N, 3]$), near/far clipping planes (float $[N]$), and scene data structures (density bitfield, grid resolution, bounding box) [S3, S4, unofficial]. It outputs tensors for sampled 3D coordinates $\mathbf{xyzs}$ (float $[M, 3]$), view directions $\mathbf{dirs}$ (float $[M, 3]$), and deltas $\mathbf{deltas}$ (float $[M, 2]$), where $M$ is the total number of valid samples collected across all active rays [S4, S6, unofficial]. It also maintains state buffers for alive ray indices and current traversal progress (t-values) [S4, unofficial].

**Data Structures:**
1.  **Alive Ray Buffers:**
    *   `rays_alive`: Integer array $[N]$, storing the IDs of rays currently being processed. Only the first `n_alive` entries are valid [S1, S4, unofficial].
    *   `rays_t`: Float array $[N]$, storing the current traversal position (t-value) along each alive ray. This buffer is modified in-place to persist state between marching iterations [S2, S4, unofficial].
2.  **Output Buffers:**
    *   `xyzs`: Float $[M, 3]$, stores the 3D coordinates of sampled points [S4, unofficial].
    *   `dirs`: Float $[M, 3]$, stores the ray directions corresponding to each sampled point [S4, unofficial].
    *   `deltas`: Float $[M, 2]$, stores two delta values per point: one for RGB contribution and one for depth contribution [S4, unofficial].
3.  **Scene Data:**
    *   `density_bitfield`: Uint8 bitfield $[C \cdot H^3 / 8]$, a hashed grid for density acceleration [S3, unofficial].
    *   `density_grid`: Float $[H, H, H]$, pre-computed 3D density grid used for sampling and early termination [S4, unofficial].

**Parameters:**
*   `n_alive`: Integer, number of alive rays currently being processed [S1, S4, unofficial].
*   `n_step`: Integer, number of steps to march per alive ray in this iteration [S1, S6, unofficial].
*   `bound`: Float, spatial boundary limit for the scene/grid [S4, unofficial].
*   `perturb`: Boolean or integer seed, enables jittering of sample positions for anti-aliasing [S3, S4, unofficial].
*   `dt_gamma`: Float, cone angle factor for exponential step size acceleration. Set to 0 to disable [S3, S4, unofficial].
*   `max_steps`: Integer, maximum number of sampled points along each ray (global cap) [S3, S4, unofficial].
*   `align`: Integer, padding factor for output tensor size to optimize memory alignment. Set to -1 to disable [S3, unofficial].
*   `near`/`far`: Float arrays $[N]$, near and far clipping planes for each ray [S4, unofficial].

**Algorithm Steps:**

1.  **Initialization:**
    *   Determine the number of alive rays `n_alive` and the batch size `n_step` per ray. `n_step` is often calculated as $\max(\min(B \cdot N / \text{n\_alive}, 8), 1)$ where $B$ is a target batch size [S4, unofficial].
    *   Calculate total output size $M = \text{n\_alive} \times \text{n\_step}$ [S3, S4, S6, unofficial]. If `align > 0`, pad $M$ to the next multiple of `align`: $M \leftarrow M + (\text{align} - (M \% \text{align})) \% \text{align}$ [S3, S4, unofficial].
    *   Allocate output tensors `xyzs`, `dirs`, `deltas` of shape $[M, 3]$, $[M, 3]$, and $[M, 2]$ respectively, initialized to zeros [S4, unofficial].
    *   Initialize `rays_alive` with indices $0 \dots \text{n\_alive}-1$ and `rays_t` with near-plane distances for the first step [S4, unofficial].

2.  **Marching Loop (Per Iteration):**
    *   Loop while `n_alive > 0` and total steps per ray < `max_steps` [S4, unofficial].
    *   **Compact Rays:** Identify rays that have terminated (e.g., reached far plane or accumulated opacity threshold) and remove them from `rays_alive`, updating `n_alive` [S4, unofficial].
    *   **Perturbation:** If `perturb` is true, generate random noise for the current step to jitter sample positions [S3, unofficial].
    *   **Step Calculation:** For each alive ray $r$:
        *   Get current position $t = \text{rays\_t}[r]$ [S2, unofficial].
        *   Calculate step size $\Delta t$. If `dt_gamma > 0`, use exponential acceleration based on cone angle to accelerate ray marching [S3, S4, unofficial].
        *   Compute 3D position $\mathbf{x} = \mathbf{o}_r + t \cdot \mathbf{d}_r$ [S2, unofficial].
    *   **Occupancy Check:** Query the `density_bitfield` or `density_grid` at $\mathbf{x}$ [S2, S4, unofficial].
        *   **If Occupied:**
            *   Write $\mathbf{x}$ to `xyzs[n][s]`, $\mathbf{d}_r$ to `dirs[n][s]`, and $\Delta t$ to `deltas[n][s]` [S2, S4, unofficial].
            *   Update $t \leftarrow t + \Delta t$ [S2, unofficial].
            *   Update `rays_t[r] = t` to save state [S2, unofficial].
            *   Increment sample counter $s$ [S2, unofficial].
        *   **If Empty:**
            *   Skip to the next occupied voxel. Calculate grid coordinates $(n_x, n_y, n_z)$ and Morton index. Determine target $t$ for the next occupied voxel boundary and advance $t$ accordingly [S2, S4, unofficial].
    *   **State Persistence:** After processing all rays, the `rays_t` buffer contains the updated t-values for the next iteration [S2, unofficial].

3.  **Finalization:**
    *   Store the effective sample count per ray in `N_eff_samples` [S2, unofficial].
    *   The output tensors `xyzs`, `dirs`, `deltas` contain the valid samples for the subsequent integration/compositing stage [S4, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def inference_ray_marching(rays_o, rays_d, near, far, bound, density_bitfield, 
                           n_alive, n_step, perturb=False, dt_gamma=0.0, 
                           max_steps=1024, align=-1):
    # 1. Initialization
    M = n_alive * n_step
    if align > 0:
        M += align - (M % align)
        
    xyzs = [[0.0, 0.0, 0.0] for _ in range(M)]
    dirs = [[0.0, 0.0, 0.0] for _ in range(M)]
    deltas = [[0.0, 0.0] for _ in range(M)]
    
    rays_alive = list(range(n_alive))
    rays_t = [near[i] for i in rays_alive]
    
    n_rendered_rays = 0
    total_rays = len(rays_o)
    
    # 2. Main Loop
    while n_alive > 0 and n_rendered_rays < total_rays:
        # Compact rays: remove terminated rays
        alive_mask = [rays_t[i] < far[rays_alive[i]] for i in range(n_alive)]
        rays_alive = [rays_alive[i] for i, m in enumerate(alive_mask) if m]
        rays_t = [rays_t[i] for i, m in enumerate(alive_mask) if m]
        n_alive = len(rays_alive)
        
        if n_alive == 0:
            break
            
        # Perturbation
        if perturb:
            noise = [random.random() for _ in range(n_alive)]
        else:
            noise = [0.0] * n_alive
            
        # March rays logic
        sample_idx = 0
        for i in range(n_alive):
            r = rays_alive[i]
            t = rays_t[i]
            o = rays_o[r]
            d = rays_d[r]
            
            # Step calculation
            dt_base = (far[r] - t) / n_step
            if dt_gamma > 0:
                dt = dt_base * math.exp(-dt_gamma * t)
            else:
                dt = dt_base
                
            # Occupancy check
            occupied = query_density_bitfield(density_bitfield, o[0] + t * d[0], o[1] + t * d[1], o[2] + t * d[2])
            
            if occupied:
                xyzs[sample_idx] = [o[0] + t * d[0], o[1] + t * d[1], o[2] + t * d[2]]
                dirs[sample_idx] = [d[0], d[1], d[2]]
                deltas[sample_idx] = [dt, dt]
                rays_t[i] = t + dt
                sample_idx += 1
            else:
                # Skip empty region
                rays_t[i] = skip_empty_region(density_bitfield, o, d, t)
                
        n_rendered_rays += n_alive
        
    return xyzs, dirs, deltas, rays_alive, rays_t

def query_density_bitfield(bitfield, x, y, z):
    # Standard bitfield query logic
    return True

def skip_empty_region(bitfield, o, d, t):
    # Standard traversal logic
    return t + 1.0
```

**Edge Cases and Pitfalls:**
*   **Empty Regions:** If the density bitfield is not properly initialized or queried, rays may waste cycles on empty space. The occupancy check must be efficient [S2, S4, unofficial].
*   **Termination:** Rays must be correctly identified as terminated (e.g., reaching `far` or accumulating sufficient opacity) to avoid infinite loops or out-of-bounds memory access [S4, unofficial].

## Subtopics

### [Inference Ray Compositing](3790-inference-ray-compositing.md)
Final stage of the inference pipeline, synthesizing RGB and depth images from density and color samples accumulated during marching. Distinguished by its exclusive focus on the integration step and support for ambient lighting and uncertainty estimation variants. Choose when compositing logic needs to be separated from marching.

### [Sparse Ray Marching (Training)](3890-sparse-ray-marching-training.md)
GPU-accelerated algorithm tracing rays through hierarchical sparse voxel grids to collect samples for training neural radiance fields. Differs by decoupling counting of occupied samples from writing sample data, enabling dynamic memory allocation based on actual occupancy. Choose for training pipelines requiring memory efficiency.

### [Chunked Volume Rendering](4310-chunked-volume-rendering.md)
Memory-efficient inference technique integrating color and density along rays by processing sampled points in fixed-size batches. Differs by explicitly batching the forward pass to constrain VRAM. Choose when rendering large scenes or high-resolution implicit fields to manage memory bottlenecks.

### [BRDF Evaluation Kernel](5324-brdf-evaluation-kernel.md)
Evaluates a Bidirectional Reflectance Distribution Function for a batch of rays during inference. Distinct from compositing operations, focusing solely on local reflection model evaluation. Choose when surface materials require explicit BRDF evaluation alongside volumetric samples.

### [Inference Pipeline](5924-inference-pipeline.md)
Renders images from trained dense point clouds and new camera poses without further optimization. Differs by handling the complete forward evaluation loop from input data structures to final image output. Choose for end-to-end inference deployment.

### [DVGO Volume Rendering Forward](8157-dvgo-volume-rendering-forward.md)
Performs volume rendering for a batch of rays, including sampling, density/alpha computation, transmittance calculation, color estimation, and ray marching. Differs by using a pre-allocated 3D voxel grid for density and color storage, enabling faster training and inference via direct memory access. Choose when direct memory access to voxel grids is preferred over hash grids.

### [Inference Acceleration Strategies](11934-inference-acceleration-strategies.md)
Set of techniques boosting efficiency of real-time volume rendering inference with minimal quality degradation. Distinguishes itself by combining algorithmic optimizations with hardware-specific acceleration. Choose when maximizing throughput on specific hardware architectures.

### [Object Space Ray Tracing for Remote Volume Rendering](12706-object-space-ray-tracing-for-remote-volume-rendering.md)
Replaces 2.5D point rasterization with object space ray tracing to eliminate rendering artifacts in volumetric and transparent regions. Transmits compacted object space samples from server to client for software CUDA ray tracing. Choose for remote rendering scenarios requiring artifact-free transparent regions.

### [Ray Tracing-Based Image Warping for Remote Volume Rendering](12707-ray-tracing-based-image-warping-for-remote-volume-rendering.md)
Decouples volume rendering from display updates by transmitting object-space samples rendered as semi-transparent spheres using first-hit ray tracing. Improves upon rasterization-based warping by varying sphere footprint based on distance. Choose for remote rendering to reduce volumetric artifacts in transparent regions.

### [Sample Streaming](22585-sample-streaming.md)
Rendering execution model decomposing volume rendering into distinct kernels to align with batch inference execution models. Reduces control flow divergence and hides high-latency memory accesses by processing rays in batches. Choose when optimizing for GPU throughput in neural rendering contexts.

### Gradient Magnitude Threshold Acceleration
Acceleration technique discarding voxels or ray samples with gradient magnitude below a threshold, assuming they do not lie on object surfaces [S8, unofficial]. Calculates gradient magnitude for samples and discards those smaller than the threshold [S8, unofficial]. Advantageous because gradient estimation and interpolation are expensive operations [S8, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
*   **Time:** The complexity is proportional to the number of alive rays and the number of steps per ray, but reduced by the occupancy check [S4, unofficial].
*   **Memory:** Memory usage is dominated by the output buffers `xyzs`, `dirs`, `deltas`, which scale with $M = \text{n\_alive} \times \text{n\_step}$ [S3, S4, unofficial].

**Measured Performance:**
*   Performance depends heavily on scene density and the effectiveness of the occupancy grid [S1, S2, unofficial].
*   The `dt_gamma` parameter accelerates rendering but usually with worse quality [S3, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Real-time performance on modern GPUs, efficient handling of sparse scenes, dynamic memory allocation [S1, S2, unofficial].
*   **Limitations:** Quality degradation if `dt_gamma` is too high, potential artifacts if occupancy grid is inaccurate, complexity in managing state across iterations [S3, S4, unofficial].

**When to Use:**
*   Use for real-time neural rendering inference where scene sparsity can be exploited [S1, S2, unofficial].
*   Use when memory bandwidth is a bottleneck and dynamic allocation is beneficial [S3, unofficial].

**When Not to Use:**
*   Avoid for dense, uniform volumes where occupancy checks provide little benefit [S4, unofficial].
*   Avoid if high-quality, artifact-free rendering is required without tuning `dt_gamma` [S3, unofficial].

## Background
Inference Ray Marching and Integration is a key component of modern neural rendering pipelines, particularly those based on Instant Neural Graphics Primitives (NGP) and similar architectures [S1, S2, unofficial]. It builds on the foundational work of volume rendering, where the ray integration integral is approximated with a Riemann sum [S7, unofficial]. The specific use of sparse voxel grids and density bitfields for acceleration was popularized by the Instant-NGP paper [S3, S4, unofficial]. The method has been adapted for various frameworks, including PyTorch and JAX, to support both training and inference phases [S2, S5, unofficial].

## Sources
[S1] ashawkey/stable-dreamfusion, https://github.com/ashawkey/stable-dreamfusion, fetched 2026-10-26 (unofficial)
[S2] kwea123/ngp_pl, https://github.com/kwea123/ngp_pl, fetched 2026-10-26 (unofficial)
[S3] Fictionarry/ER-NeRF, https://github.com/Fictionarry/ER-NeRF, fetched 2026-10-26 (unofficial)
[S4] megvii-research/cv-master-ex, https://github.com/megvii-research/cv-master-ex, fetched 2026-10-27 (unofficial)
[S5] blurgyy/jaxngp, https://github.com/blurgyy/jaxngp, fetched 2026-10-27 (unofficial)
[S6] NeRF-Factory/IDDR-NGP, https://github.com/NeRF-Factory/IDDR-NGP, fetched 2026-10-27 (unofficial)
[S7] GLSL Volumetric Rendering (The Rigorous, Harder Version) · Okdalto, https://okdalto.github.io/en/glsl-volumetric-rendering-rigorous/, fetched 2026-10-30 (unofficial)
[S8] Implementation of Importance-Driven Volume Rendering, https://www.cg.tuwien.ac.at/research/publications/2005/Thurner-2005-IVR/Thurner-2005-IVR-paper.pdf, fetched 2026-10-29 (unofficial)
