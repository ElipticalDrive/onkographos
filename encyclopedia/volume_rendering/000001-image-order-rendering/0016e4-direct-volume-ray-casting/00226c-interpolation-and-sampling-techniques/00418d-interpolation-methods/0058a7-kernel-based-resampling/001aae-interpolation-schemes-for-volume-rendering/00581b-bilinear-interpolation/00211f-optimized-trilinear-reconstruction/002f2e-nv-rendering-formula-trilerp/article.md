# NV Rendering Formula (Trilerp)
Also called: Trilerp, Volume Ray Tracing with Trilinear Interpolation
## Overview
The NV rendering formula is a direct volume ray casting method that resamples volume data at evenly spaced locations along rays and composites the results using trilinear interpolation [S1]. It is implemented in modern frameworks as `volume_render_nvol` and its variants, providing forward, backward, and fused execution modes [S2, unofficial].
## How it works
### Inputs and Outputs
The forward pass takes a sparse voxel grid specification, ray origins and directions, and rendering parameters, and returns a rendered image tensor [S2, unofficial]. The backward and fused variants additionally accept upstream gradient tensors and scalar parameters, returning gradient structures for the grid [S2, unofficial]. Exact internal layouts of the sparse grid and ray specifications are implementation-specific [S2, unofficial].
### Data Structures
*   **SparseGridSpec**: Metadata for the sparse voxel grid. Exact internal layout is implementation-specific, but logically represents a 3D field $V(x,y,z)$ [S2, unofficial].
*   **RaysSpec**: Contains arrays of ray origins $\mathbf{o}_i$ and direction vectors $\mathbf{d}_i$ for each pixel $i$ [S2, unofficial].
*   **RenderOptions**: Configuration parameters for the ray march. Specific fields are not detailed in the sources [S2, unofficial].
### Algorithm Steps
1.  **Ray Marching (Forward):** For each ray $i$, generate sample positions $\mathbf{p}_k = \mathbf{o}_i + t_k \mathbf{d}_i$ for $k = 0 \dots N-1$, where $t_k$ are evenly spaced depths [S1].
2.  **Trilinear Sampling:** For each sample position $\mathbf{p}_k$, perform trilinear interpolation on the volume grid $V$ to obtain color $C_k$ and opacity $\alpha_k$ [S1].
3.  **Compositing:** Composite the samples using standard front-to-back volume integration:
    $$C_{out} = \sum_{k=0}^{N-1} C_k \alpha_k \prod_{j=0}^{k-1} (1 - \alpha_j)$$
    $$\alpha_{out} = 1 - \prod_{k=0}^{N-1} (1 - \alpha_k)$$
4.  **Backward Pass:** Given the output gradient $\frac{\partial L}{\partial C_{out}}$ and $\frac{\partial L}{\partial \alpha_{out}}$, compute gradients for each sample $k$ using the chain rule through the compositing equation, propagate gradients through the trilinear interpolation kernel to compute gradients with respect to the voxel values, and accumulate gradients into `GridOutputGrads` [S2, unofficial].
5.  **Fused Pass:** Combines forward and backward operations in a single kernel launch to reduce memory bandwidth overhead, typically used during training [S2, unofficial].
### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def volume_render_nvol_forward(grid, rays, options):
    """Forward pass: Renders image from sparse grid using trilinear interpolation."""
    image = {}
    for ray in rays:
        origin, direction = ray.origin, ray.direction
        # Normalize direction so step represents world distance
        length = (direction[0]**2 + direction[1]**2 + direction[2]**2)**0.5
        ux, uy, uz = direction[0]/length, direction[1]/length, direction[2]/length
        t_min = options.t_min if hasattr(options, 't_min') else 0.0
        step = options.step
        num_samples = options.num_samples
        acc_color = [0.0, 0.0, 0.0]
        transmittance = 1.0
        samples = []
        for k in range(num_samples):
            t = t_min + k * step
            pos = (origin[0] + t*ux, origin[1] + t*uy, origin[2] + t*uz)
            color, alpha = trilerp(grid, pos[0], pos[1], pos[2])
            weight = alpha * transmittance
            acc_color[0] += color[0] * weight
            acc_color[1] += color[1] * weight
            acc_color[2] += color[2] * weight
            transmittance *= (1.0 - alpha)
            samples.append((pos, color, alpha, weight, transmittance))
            if transmittance < 1e-4:
                break
        image[ray.pixel_index] = (acc_color, 1.0 - transmittance)
    return image

def volume_render_nvol_backward(grid, rays, options, grad_output, grid_grads):
    """Backward pass: Computes gradients w.r.t. grid values."""
    for ray in rays:
        origin, direction = ray.origin, ray.direction
        length = (direction[0]**2 + direction[1]**2 + direction[2]**2)**0.5
        ux, uy, uz = direction[0]/length, direction[1]/length, direction[2]/length
        t_min = options.t_min if hasattr(options, 't_min') else 0.0
        step = options.step
        num_samples = options.num_samples
        samples = []
        transmittance = 1.0
        for k in range(num_samples):
            t = t_min + k * step
            pos = (origin[0] + t*ux, origin[1] + t*uy, origin[2] + t*uz)
            color, alpha = trilerp(grid, pos[0], pos[1], pos[2])
            weight = alpha * transmittance
            transmittance *= (1.0 - alpha)
            samples.append((pos, color, alpha, weight, transmittance))
            if transmittance < 1e-4:
                break
        grad_c = grad_output[ray.pixel_index]
        grad_T = [0.0, 0.0, 0.0]
        for k in range(len(samples) - 1, -1, -1):
            pos, c_k, a_k, w_k, t_k = samples[k]
            t_next = t_k * (1.0 - a_k)
            grad_c_k = [grad_c[i] * a_k * t_k for i in range(3)]
            grad_alpha_k = sum((c_k[i] * t_k - t_next) * grad_c[i] for i in range(3))
            accumulate_grid_gradient(grid_grads, pos, grad_c_k, grad_alpha_k)
            grad_T = [grad_c[i] * c_k[i] * a_k + grad_T[i] * (1.0 - a_k) for i in range(3)]
    return grid_grads

def trilerp(grid, x, y, z):
    """Standard trilinear interpolation on a sparse grid, returning color and opacity [G]."""
    ix, iy, iz = int(x), int(y), int(z)
    fx, fy, fz = x - ix, y - iy, z - iz
    def get_voxel(i, j, k):
        v = grid.get((i, j, k))
        return (v.color, v.alpha) if v else ([0.0, 0.0, 0.0], 0.0)
    c000, a000 = get_voxel(ix, iy, iz)
    c100, a100 = get_voxel(ix+1, iy, iz)
    c010, a010 = get_voxel(ix, iy+1, iz)
    c110, a110 = get_voxel(ix+1, iy+1, iz)
    c001, a001 = get_voxel(ix, iy, iz+1)
    c101, a101 = get_voxel(ix+1, iy, iz+1)
    c011, a011 = get_voxel(ix, iy+1, iz+1)
    c111, a111 = get_voxel(ix+1, iy+1, iz+1)
    c00 = [c000[i]*(1-fx) + c100[i]*fx for i in range(3)]
    c01 = [c010[i]*(1-fx) + c110[i]*fx for i in range(3)]
    c10 = [c001[i]*(1-fx) + c101[i]*fx for i in range(3)]
    c11 = [c011[i]*(1-fx) + c111[i]*fx for i in range(3)]
    c0 = [c00[i]*(1-fy) + c01[i]*fy for i in range(3)]
    c1 = [c10[i]*(1-fy) + c11[i]*fy for i in range(3)]
    color = [c0[i]*(1-fz) + c1[i]*fz for i in range(3)]
    a00 = a000*(1-fx) + a100*fx
    a01 = a010*(1-fx) + a110*fx
    a10 = a001*(1-fx) + a101*fx
    a11 = a011*(1-fx) + a111*fx
    a0 = a00*(1-fy) + a01*fy
    a1 = a10*(1-fy) + a11*fy
    alpha = a0*(1-fz) + a1*fz
    return color, alpha

def accumulate_grid_gradient(grid_grads, pos, grad_color, grad_alpha):
    """Accumulate interpolated gradients into sparse grid storage [G]."""
    x, y, z = pos
    ix, iy, iz = int(x), int(y), int(z)
    fx, fy, fz = x - ix, y - iy, z - iz
    w = [
        (1-fx)*(1-fy)*(1-fz), fx*(1-fy)*(1-fz),
        (1-fx)*fy*(1-fz), fx*fy*(1-fz),
        (1-fx)*(1-fy)*fz, fx*(1-fy)*fz,
        (1-fx)*fy*fz, fx*fy*fz
    ]
    offsets = [(0,0,0), (1,0,0), (0,1,0), (1,1,0), (0,0,1), (1,0,1), (0,1,1), (1,1,1)]
    for i in range(8):
        dx, dy, dz = offsets[i]
        grad_c = [grad_color[j] * w[i] for j in range(3)]
        grad_a = grad_alpha * w[i]
        grid_grads[ix+dx, iy+dy, iz+dz].color_grad += grad_c
        grid_grads[ix+dx, iy+dy, iz+dz].alpha_grad += grad_a
```
### Parameters
*   `num_samples`: Number of steps per ray. Not specified in the sources.
*   `step`: Distance between samples. Not specified in the sources.
*   `t_min`: Near clipping distance. Not specified in the sources.
### Edge Cases and Pitfalls
Not specified in the sources.
## Subtopics

### Optimized Trilinear Reconstruction
Uses SIMD extensions (MMX, SSE, 3DNow!) to accelerate memory copying and interpolation [G]. Choose when hardware supports these extensions and performance is critical [G].

### Bilinear Interpolation
2D interpolation [G]. Choose for texture maps or 2D slices, not 3D volumes [G].

## Operating characteristics
*   **Time Complexity**: Not specified in the sources.
*   **Memory Complexity**: Not specified in the sources.
*   **Performance**: Measured performance metrics not specified in the sources.
*   **Strengths**: Trilinear interpolation is simple and differentiable [G].
*   **Limitations**: Trilinear interpolation causes blurring compared to higher-order schemes [G]. Sparse grid lookup overhead depends on the storage implementation [G].
*   **When to Use**: Not specified in the sources.
## Background
The base algorithm of ray casting with trilinear interpolation was described in early volume rendering literature by Nieh and Levoy [S1]. The specific "NV" naming and fused differentiable implementations appear in modern deep learning frameworks like svox2 [S2, unofficial].
## Sources
[S1] Volume rendering on scalable shared-memory MIMD architectures, https://doi.org/10.1145/147130.147141, fetched 2026-10-25
[S2] sxyu/svox2, https://github.com/sxyu/svox2, fetched 2026-10-27 (unofficial)
