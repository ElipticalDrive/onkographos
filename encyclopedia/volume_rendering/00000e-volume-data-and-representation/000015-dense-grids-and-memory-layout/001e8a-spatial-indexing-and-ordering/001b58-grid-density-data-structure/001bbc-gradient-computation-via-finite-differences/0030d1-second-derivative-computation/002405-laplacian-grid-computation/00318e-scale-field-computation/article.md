# Scale Field Computation

Also called: Discrete Scale Field, Size-based Transfer Function Scale Field

## Overview
Scale Field Computation estimates a 3D scalar field $S$ that encodes the local size of features within a volume, mapping each point $\mathbf{x}$ to a scale $t$ representing the feature containing it [S1, S2]. It solves the problem of size-based classification in volume rendering by providing a continuous size abstraction, which avoids the poor granularity and localization inherent in pyramid representations that rely on subsampling [S1, S2]. It sets itself apart from its siblings by using non-linear diffusion for scale-space construction and scattered data interpolation for backprojection, rather than linear convolution or hierarchical subsampling [S1, S2].

## How it works
The method decomposes into three sequential steps: Scale-space computation, Scale detection, and Backprojection [S1, S2].

**Inputs:** Original scalar volume $L(\mathbf{x}; 0)$ defined on a regular grid [S1, S2].
**Outputs:** Discrete scale field $S(\mathbf{x})$ defined on the same grid [S1, S2].

**Data Structures:**
*   **Volume Grid:** 3D array of floats storing intensity values $L(\mathbf{x}; t)$ [S1, S2].
*   **Scale Abstraction:** List of tuples $(\mathbf{x}_i, t_i)$, where $\mathbf{x}_i$ is the voxel index and $t_i$ is the detected scale [S1, S2].
*   **Scale Field:** 3D array of floats, initialized to zero [S1, S2].

**Parameters:**
*   $\Delta t$: Scale sampling distance. Controls minimum detectable size. $\Delta t = 1$ corresponds to voxel size; $\Delta t < 1$ allows sub-voxel detection [S1, S2].
*   $n$: Number of iterations. Controls maximum detectable size. Often automated as $n = \text{Dim} / \Delta t$, where $\text{Dim}$ is the volume dimension [S1, S2].
*   $\lambda$: Sensitivity parameter for the conductivity function. Small values ($0.01 \le \lambda \le 0.1$) localize maxima for convoluted structures; large values ($\lambda > 1$) result in linear diffusion and noise robustness [S1, S2].
*   $h$: Support parameter for the basis function. Controls smoothness. Typically $h = k \langle t_i \rangle$ with $k \approx 1$ [S1, S2].
*   $\tau$: Visibility threshold parameter. Used to modulate weights during backprojection to prevent "bleeding" [S2].
*   Stencil: 6-, 18-, or 26-point neighborhood $N$ [S1, S2].

**Step 1: Scale-space Computation**
Compute the multi-scale representation $L(\mathbf{x}; t)$ iteratively using forward Euler integration of the non-linear diffusion equation [S1, S2]. The update rule for scale $t + \Delta t$ is:

$$ L(\mathbf{x}; t + \Delta t) = L(\mathbf{x}; t) + \Delta t \sum_{ijk \in N} \alpha_{ijk} \Phi(L(\mathbf{x}_{ijk}; t) - L(\mathbf{x}; t)) $$

where $N$ is the set of neighbor indices, $\alpha_{ijk}$ are normalizing coefficients, and $\Phi$ is the flow function [S1, S2]:

$$ \Phi(u) = u \cdot C(u) $$

The conductivity function $C(u)$ uses signed forward differences to control diffusion direction towards the medial axis, preventing edge crossing in the wrong direction [S1, S2]:

$$ C(u) = \begin{cases} \frac{\lambda^2}{\lambda^2 + u^2} & \text{if } u > 0 \\ 1 & \text{otherwise} \end{cases} $$

where $u = L(\mathbf{x}_{ijk}; t) - L(\mathbf{x}; t)$ [S1, S2]. This discretization acts as a regularizer, ensuring stability for $\Delta t \le 1$ [S1, S2].

**Step 2: Scale Detection**
Detect blobs by finding local maxima of the normalized Laplacian in both space and scale [S1, S2]. The normalized Laplacian is:

$$ t \nabla^2 L = t (L_{xx} + L_{yy} + L_{zz}) = t \text{Tr}(H(\mathbf{x})) $$

where $H(\mathbf{x})$ is the Hessian matrix [S1, S2]. Points $\mathbf{x}_i$ that are local maxima in space and scale, along with their scale $t_i$, form the scale abstraction $\{(\mathbf{x}_i, t_i)\}$ [S1, S2].

**Step 3: Backprojection**
Fit a continuous scale field $S(\mathbf{x})$ to the scale abstraction using scattered data interpolation [S1, S2]. The primary method is Shepard's interpolation with a fourth-degree Wendland polynomial basis function $\Theta(d)$ [S1, S2]:

$$ S(\mathbf{x}) = \sum_{\mathbf{x}_i \in N} w_i(\mathbf{x}) t_i $$

The basis function is:

$$ \Theta(d) = \left( \max\left(0, \min\left(1, 1 - \frac{d}{h}\right)\right) \right)^4 \left( 4\frac{d}{h} + 1 \right) $$

where $d = \|\mathbf{x} - \mathbf{x}_i\|$ and $[\cdot]_0^1$ denotes clamping between 0 and 1 [S1, S2]. The weight $w_i(\mathbf{x})$ is $\Theta(\|\mathbf{x} - \mathbf{x}_i\|)$ modulated by a visibility test [S2].

**Visibility Test:**
To prevent "bleeding" (where a small feature embedded in a large feature's blob receives the large scale), the weight is set to 0 if the sample point is not "visible" from the LoG extrema [S2]. A voxel is not visible if the ray connecting $\mathbf{x}$ and $\mathbf{x}_i$ contains a point where the intensity is below a threshold $\tau$ (or gradient magnitude exceeds a threshold) [S2].

**Alternative Blending:**
Instead of summation, a maximum operator can be used to prioritize larger features:

$$ S(\mathbf{x}) = \max_{\mathbf{x}_i \in N} \{ \Theta(\|\mathbf{x} - \mathbf{x}_i\|) t_i \} $$

This avoids smoothing away scale variation [S1, S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def scale_field_computation(volume, dim, dt, lambda_val, h_factor, tau=None):
    """
    Computes the scale field for a 3D volume.
    
    Args:
        volume: 3D list/array of floats, L(x; 0).
        dim: Integer, dimension of the volume (assumes cubic for simplicity).
        dt: Float, scale sampling distance.
        lambda_val: Float, sensitivity parameter for conductivity.
        h_factor: Float, k in h = k * t_i.
        tau: Float, optional visibility threshold.
        
    Returns:
        scale_field: 3D list/array of floats, S(x).
    """
    # Step 1: Scale-space Computation
    n = int(dim / dt)
    L = [row[:] for row in volume]
    neighbors = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if not (dx == 0 and dy == 0 and dz == 0)]
    
    for step in range(n):
        t = (step + 1) * dt
        L_new = [[0.0] * dim for _ in range(dim)]
        for x in range(dim):
            for y in range(dim):
                for z in range(dim):
                    sum_diffusion = 0.0
                    for dx, dy, dz in neighbors:
                        nx, ny, nz = x + dx, y + dy, z + dz
                        if 0 <= nx < dim and 0 <= ny < dim and 0 <= nz < dim:
                            u = L[nx][ny][nz] - L[x][y][z]
                            c = (lambda_val ** 2) / (lambda_val ** 2 + u ** 2) if u > 0 else 1.0
                            phi = u * c
                            # Sources do not specify exact values for alpha_ijk; they are normalizing coefficients for the chosen stencil [G].
                            alpha = 1.0 / len(neighbors)
                            sum_diffusion += alpha * phi
                    L_new[x][y][z] = L[x][y][z] + dt * sum_diffusion
        L = L_new

    # Step 2: Scale Detection
    scale_abstraction = []
    
    def compute_laplacian(grid, x, y, z):
        lap = 0.0
        for dx, dy, dz in neighbors:
            nx, ny, nz = x + dx, y + dy, z + dz
            if 0 <= nx < dim and 0 <= ny < dim and 0 <= nz < dim:
                lap += grid[nx][ny][nz]
        lap -= 6 * grid[x][y][z]
        return lap

    def is_local_max(grid, x, y, z, val):
        for dx, dy, dz in neighbors:
            nx, ny, nz = x + dx, y + dy, z + dz
            if 0 <= nx < dim and 0 <= ny < dim and 0 <= nz < dim:
                if grid[nx][ny][nz] > val:
                    return False
        return True

    for step in range(n):
        t = (step + 1) * dt
        for x in range(dim):
            for y in range(dim):
                for z in range(dim):
                    lap = compute_laplacian(L, x, y, z)
                    norm_lap = t * lap
                    in_space = is_local_max(L, x, y, z, norm_lap)
                    in_scale = True
                    if step > 0:
                        prev_t = step * dt
                        prev_lap = prev_t * compute_laplacian(L, x, y, z) # Approximation for continuity check
                        if prev_lap > norm_lap: in_scale = False
                    if step < n - 1:
                        next_t = (step + 2) * dt
                        next_lap = next_t * compute_laplacian(L, x, y, z)
                        if next_lap > norm_lap: in_scale = False
                    if in_space and in_scale:
                        scale_abstraction.append(((x, y, z), t))

    # Step 3: Backprojection
    scale_field = [[0.0] * dim for _ in range(dim)]
    
    def ray_visible(x1, y1, z1, x2, y2, z2, grid, threshold):
        steps = max(abs(x2-x1), abs(y2-y1), abs(z2-z1))
        if steps == 0: return True
        dx, dy, dz = (x2-x1)/steps, (y2-y1)/steps, (z2-z1)/steps
        cx, cy, cz = x1, y1, z1
        for _ in range(int(steps)):
            cx, cy, cz = cx + dx, cy + dy, cz + dz
            ix, iy, iz = int(round(cx)), int(round(cy)), int(round(cz))
            if 0 <= ix < dim and 0 <= iy < dim and 0 <= iz < dim:
                if grid[ix][iy][iz] < threshold:
                    return False
        return True

    for x in range(dim):
        for y in range(dim):
            for z in range(dim):
                max_val = 0.0
                for (xi, yi, zi), ti in scale_abstraction:
                    d = math.sqrt((x-xi)**2 + (y-yi)**2 + (z-zi)**2)
                    h = h_factor * ti
                    if h == 0: continue
                    ratio = d / h
                    clamped = max(0.0, min(1.0, 1.0 - ratio))
                    theta = (clamped ** 4) * (4 * ratio + 1)
                    weight = theta
                    if tau is not None:
                        if not ray_visible(x, y, z, xi, yi, zi, L, tau):
                            weight = 0.0
                    candidate = weight * ti
                    if candidate > max_val:
                        max_val = candidate
                scale_field[x][y][z] = max_val

    return scale_field
```

## Subtopics

### [Progressive Scale-Space Construction](6869-progressive-scale-space-construction.md)
Computes the scale field $S$ by leveraging the semigroup property of diffusion-based scale-space operators. It allows the scale field at a target scale to be computed from an already smoothed version of the data, rather than the original volume, ensuring that intermediate results are valid approximations. This property distinguishes it from non-progressive methods by enabling multi-resolution analysis, which is critical for interactive exploration of large datasets ($> 512^3$) where full-resolution computation is infeasible due to memory constraints.

## Operating characteristics
*   **Time Complexity:** $O(n \cdot V)$, where $n$ is the number of iterations and $V$ is the number of voxels. Each iteration involves a stencil operation over the volume [S1, S2].
*   **Memory Complexity:** $O(V)$ for storing the volume at each scale step (or two buffers for iterative update) and $O(E)$ for the scale abstraction, where $E$ is the number of extrema [S1, S2].
*   **Performance:** The method is faster than convolution-based approaches due to the iterative Euler integration [S1, S2]. It can be implemented on the GPU using hardware-supported blending methods [S2].
*   **Strengths:** Continuous representation of scale with better localization than pyramid representations; handles sub-voxel sizes; non-linear diffusion preserves edges and prevents merging of nearby objects [S1, S2].
*   **Limitations:** "Bleeding" of scale into small features embedded in large features; requires careful tuning of $\lambda$ and $h$; visibility test adds computational overhead [S1, S2].
*   **When to use:** When size-based classification is required for volume exploration, especially for features with varying sizes and complex structures [S1, S2].

## Background
The method was introduced by Correa and Ma in 2008 in the paper "Size-based Transfer Functions: A New Volume Exploration Technique" [S1, S2]. It was developed to address the limitations of pyramid representations, which suffer from poor granularity and localization [S1, S2]. The approach is based on continuous scale-space theory and non-linear diffusion equations [S1, S2]. It is used in volume rendering for size-based transfer functions to classify and visualize unsegmented data sets [S1, S2].

## Sources
[S1] Size-based Transfer Functions: A New Volume Exploration Technique, http://vis.cs.ucdavis.edu/papers/correa_ma_stf_2008.pdf, fetched 2026-10-29
[S2] Size-based Transfer Functions: A New Volume Exploration Technique, http://carloscorrea.com/docs/vis08.pdf, fetched 2026-10-29
