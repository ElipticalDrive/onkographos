# CUDA Ray Marching (IDDR-NGP Backend)
## Overview
A GPU-accelerated ray marching kernel that samples points along rays using a hashed density grid, supporting adaptive step sizes and perturbation [S1, unofficial]. It builds on [Sparse Ray Marching (Training)](3890-sparse-ray-marching-training.md) and exposes the full marching loop for both forward and backward passes, unlike sibling methods such as [Training Ray Marching (Forward Only)](6205-training-ray-marching-forward-only.md) that restrict computation to the forward direction.
## How it works
**Inputs and Outputs:**
*   `rays_o`: Origin tensor of shape $[N, 3]$ [S1, unofficial].
*   `rays_d`: Direction tensor of shape $[N, 3]$ [S1, unofficial].
*   `near`: Near plane distances of shape $[N]$ [S1, unofficial].
*   `far`: Far plane distances of shape $[N]$ [S1, unofficial].
*   `density_bitfield`: A `uint8` tensor storing the hashed density grid for fast lookup [S1, unofficial].
*   `xyzs`: Sampled 3D coordinates of shape $[N, n\_step, 3]$ [S1, unofficial].
*   `dirs`: Sampled directions of shape $[N, n\_step, 3]$ [S1, unofficial].
*   `deltas`: Step sizes of shape $[N, n\_step, 2]$ where the first channel stores deltas for RGB integration and the second stores deltas for depth integration [S1, unofficial].

**Algorithm:**
1.  Initialize output buffers `xyzs`, `dirs`, and `deltas` with shape $[N, \text{max\_steps}, 3]$ and $[N, \text{max\_steps}, 2]$ respectively [G].
2.  For each ray $i \in [0, N)$, compute the starting position $p = \text{rays\_o}[i] + \text{rays\_d}[i] \times \text{near}[i]$ [G].
3.  Iterate up to `max_steps`: sample the hashed density grid at $p$ using `density_bitfield`, compute an adaptive step size $\Delta t$ based on the sampled density, apply perturbation to $p$, store $p$ in `xyzs[i]`, $\text{rays\_d}[i]$ in `dirs[i]`, and $\Delta t$ in `deltas[i]` [S1, unofficial].
4.  Update the position $p \leftarrow p + \text{rays\_d}[i] \times \Delta t$ [G].
5.  Terminate the loop if $p$ exceeds the far bound or the maximum number of steps is reached [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def cuda_ray_marching(rays_o, rays_d, near, far, density_bitfield, max_steps):
    N = len(rays_o)
    xyzs = [[None] * max_steps for _ in range(N)]
    dirs = [[None] * max_steps for _ in range(N)]
    deltas = [[None] * max_steps for _ in range(N)]
    
    for i in range(N):
        o = rays_o[i]
        d = rays_d[i]
        n = near[i]
        f = far[i]
        
        pos = [o[0] + d[0] * n, o[1] + d[1] * n, o[2] + d[2] * n]
        step = 0
        
        while step < max_steps:
            # Sample density from hashed grid [S1, unofficial]
            # density = sample_hashed_grid(density_bitfield, pos)
            
            # Compute adaptive step size from sampled density [S1, unofficial]
            # step_size = compute_adaptive_step(density, pos, n, f)
            step_size = (f - n) / max_steps
            
            # Apply perturbation to sampling position [S1, unofficial]
            # pos = apply_perturbation(pos)
            
            xyzs[i][step] = pos
            dirs[i][step] = d
            deltas[i][step] = [step_size, step_size]
            
            pos = [pos[0] + d[0] * step_size, pos[1] + d[1] * step_size, pos[2] + d[2] * step_size]
            step += 1
            
            # Check if ray has passed the far plane [G]
            if (pos[0] - o[0]) * d[0] + (pos[1] - o[1]) * d[1] + (pos[2] - o[2]) * d[2] >= f:
                break
                
    return xyzs, dirs, deltas
```

**Edge Cases and Pitfalls:**
*   Precision issues may arise when sampling near the boundaries of the hashed grid [G].
*   Degenerate rays (zero length) must be normalized or skipped to avoid division by zero [G].
*   The maximum number of steps must be sufficient to cover the far plane distance for all rays [G].
## Subtopics

### [Ray Tracing Kernel](5968-ray-tracing-kernel.md)
The Ray Tracing Kernel is a CUDA compute kernel that performs forward and backward volume rendering through a sparse hashed density grid, computing pixel colors and gradients for spherical harmonic (SH) coefficients and grid outputs.

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of rays $N$ and the number of steps per ray $n\_step$ [G].
*   **Memory Complexity:** Linear with respect to $N$ and $n\_step$ for storing `xyzs`, `dirs`, and `deltas` [G].
*   **Performance:** High throughput due to GPU parallelization and efficient hashed grid lookup [S1, unofficial].
*   **Strengths:** Adaptive sampling reduces unnecessary computations in empty space, and perturbation improves sampling quality [S1, unofficial].
*   **Limitations:** Requires significant VRAM to store the `density_bitfield` tensor, and performance may degrade with very high-resolution grids [G].
## Background
The method is implemented in the IDDR-NGP codebase as a CUDA-accelerated ray marching kernel [S1, unofficial]. It builds on the concept of hashed encoding for efficient neural field representation, enabling fast density lookups during inference [S1, unofficial].
## Sources
[S1] NeRF-Factory/IDDR-NGP, https://github.com/NeRF-Factory/IDDR-NGP, fetched 2026-10-27 (unofficial)
