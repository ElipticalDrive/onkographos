# Two-Stage Sampling with Occupancy Grid and Nonlinear Function

Also called: Hybrid Sampling Strategy, Two-Phase Sampling

## Overview
This method is a sampling strategy for neural implicit surface reconstruction that combines an Occupancy Grid to skip empty regions (coarse stage) and a nonlinear piecewise exponential function to guide sampling points closer to the object surface within occupied regions (fine stage) [S1]. It reduces training time and sample count while maintaining reconstruction quality compared to uniform sampling or standard inverse transform sampling [S1]. Unlike NeuS, which uses uniform sampling followed by inverse transform sampling leading to random scatter near the surface, this method uses a nonlinear function to bias samples towards the surface [S1]. Unlike Instant-NGP, which uses uniform sampling within occupied grid cells, this method uses a nonlinear function to guide sampling within those cells [S1].

## How it works

### Inputs and Outputs
**Inputs:**
*   Camera parameters (position, direction).
*   Occupancy Grid: A binary array where each cell indicates whether an object surface intersects that spatial region [S1].
*   Geometry Network $F_\theta$: Predicts Signed Distance Field (SDF) and geometry features [S1].
*   Appearance Network $F_\beta$: Predicts color [S1].
*   Hash Encoding $\gamma$: Multi-resolution hash encoding for spatial features [S1].

**Outputs:**
*   Rendered color $\hat{C}(\mathbf{x})$ for each pixel.
*   Accumulated opacity $\hat{O}_k$ for mask loss computation [S1].

### Data Structures

**Occupancy Grid:**
*   A binary array (1D or 3D flattened) where each element corresponds to a voxel in the spatial domain.
*   Value `1` indicates the voxel intersects the object surface; `0` indicates empty space [S1].
*   Used to skip sampling in empty cells during the coarse stage [S1].

**Hash Encoding:**
*   16 levels, ranging from resolution $2^5$ to $2^{16}$ [S1].
*   Hash feature size: 2 per level [S1].
*   Used to encode position $\mathbf{x}$ for the geometry network [S1].

**Network Architectures:**
*   **Geometry Network ($F_\theta$):** 1-layer MLP, hidden size 64. Input: Hash encoded position $\gamma(\mathbf{x})$. Output: SDF value $f_{sdf}(\mathbf{x})$ and geometry feature vector $\mathbf{enc}$ [S1].
*   **Appearance Network ($F_\beta$):** 2-layer MLP, hidden size 64. Input: Position $\mathbf{x}$, normal $\mathbf{n}$, geometry feature $\mathbf{enc}$, and direction $\mathbf{d}$ encoded by Spherical Harmonics (SH) [S1].

### Numbered Steps

1.  **Coarse Stage (Occupancy Grid Filtering):**
    *   Cast a ray from the camera.
    *   Traverse the ray through the spatial domain.
    *   Query the Occupancy Grid for each voxel along the ray.
    *   Skip sampling in voxels marked as empty (value `0`) [S1].
    *   Identify occupied intervals $[t_i, t_{i+1}]$ where the grid value is `1` [S1].

2.  **Weight Calculation (Coarse):**
    *   For sample points $\mathbf{x}_i$ within occupied intervals, query the Geometry Network $F_\theta$ to get the SDF value $f_{sdf}(\mathbf{x}_i)$ [S1].
    *   Compute the weight $w_i$ for each sample point using the standard NeuS formulation: $w_i = T_i \alpha_i$, where $T_i$ is the accumulated transmittance and $\alpha_i$ is the opacity derived from the SDF [S1].
    *   Note: $a = w(t_i)$ and $b = w(t_{i+1})$ are the weights at the interval boundaries [S1].

3.  **Fine Stage (Nonlinear Function Guidance):**
    *   Within each occupied interval $[t_i, t_{i+1}]$, use a nonlinear piecewise exponential function $\hat{w}(s)$ to guide the placement of fine samples [S1].
    *   The function is defined as:
        $$ \hat{w}(s) = a \left( \frac{b}{a} \right)^s $$
        where $s \in [0, 1]$ is the normalized position within the interval $[t_i, t_{i+1}]$, $a = w(t_i)$, and $b = w(t_{i+1})$ [S1].
    *   This function interpolates weights within the interval rather than using constant weights, pushing samples closer to the surface where weight is high [S1].
    *   The integral constraint ensures probability conservation:
        $$ \int_{t_i}^{t_{i+1}} w(t) dt = \int_{0}^{1} \hat{w}(s) ds = \ln b - \ln a $$
        (Note: The source provides this equality as a property of the transformation, implying the normalization of the sampling distribution) [S1].
    *   Perform Inverse Transform Sampling using $\hat{w}(s)$ to generate sample positions $s$ within $[0, 1]$, then map back to world coordinates $t$ in $[t_i, t_{i+1}]$ [S1].

4.  **Normal Computation:**
    *   Compute the normal $\mathbf{n}$ at each fine sample point $\mathbf{x}$ using finite differences of the SDF, rather than analytic gradients, to provide smoother normals [S1].
    *   Formula:
        $$ \nabla f_{sdf}(\mathbf{x}) \approx \frac{f_{sdf}(\mathbf{x} + \epsilon) - f_{sdf}(\mathbf{x} - \epsilon)}{2\epsilon} $$
        where $\epsilon$ is the hash grid size [S1].
    *   Normalize the gradient to get $\mathbf{n}$ [S1].

5.  **Color Rendering:**
    *   Encode the viewing direction $\mathbf{d}$ using Spherical Harmonics [S1].
    *   Input $\mathbf{x}, \mathbf{n}, \mathbf{enc}, \mathbf{d}$ into the Appearance Network $F_\beta$ to predict color $\hat{C}(\mathbf{x})$ [S1].

6.  **Accumulation:**
    *   Compute accumulated opacity $\hat{O}_k$ for the ray $k$:
        $$ \hat{O}_k = \sum_{i=1}^{n} T_{k,i} \alpha_{k,i} $$
        where $n$ is the number of fine samples [S1].

### Formulas

**Rendering Loss ($\mathcal{L}_{color}$):**
Sum of L2 loss between rendered color $\hat{C}(\mathbf{x})$ and ground truth $C(\mathbf{x})$ over all sample points $\mathbf{x}$ [S1]:
$$ \mathcal{L}_{color} = \sum_{\mathbf{x}} \| \hat{C}(\mathbf{x}) - C(\mathbf{x}) \|^2 $$

**Eikonal Loss ($\mathcal{L}_{eik}$):**
Sum of squared difference between SDF gradient magnitude and 1 [S1]:
$$ \mathcal{L}_{eik} = \sum_{\mathbf{x}} ( \| \nabla f_{sdf}(\mathbf{x}) \| - 1 )^2 $$

**Mask Loss ($\mathcal{L}_{mask}$):**
Binary Cross-Entropy (BCE) between mask $M_k$ and accumulated opacity $\hat{O}_k$ [S1]:
$$ \mathcal{L}_{mask} = \text{BCE}(M_k, \hat{O}_k) $$

**Total Loss:**
$$ \mathcal{L} = \mathcal{L}_{color} + \lambda_1 \mathcal{L}_{eik} + \lambda_2 \mathcal{L}_{mask} $$

### Parameters

*   **Hash Encoding Levels:** 16 levels, ranging from $2^5$ to $2^{16}$ [S1].
*   **Hash Feature Size:** 2 per level [S1].
*   **Geometry MLP Layers:** 1 layer [S1].
*   **Geometry MLP Hidden Size:** 64 [S1].
*   **Appearance MLP Layers:** 2 layers [S1].
*   **Learning Rate:** 0.001 for both Geometry Network $F_\theta$ and Appearance Network $F_\beta$ [S1].
*   **Optimizer Betas:** 0.9 and 0.99 (AdamW) [S1].
*   **Regularization Weights:** $\lambda_1$ (Eikonal) = 0.1, $\lambda_2$ (Mask) = 0.1 [S1].
*   **Progressive Training Update Step:** 1000 iterations. The hash encoding levels are updated every 1000 iterations to activate finer resolutions [S1].
*   **Finite Difference Step $\epsilon$:** Hash grid size [S1].

### Edge Cases and Pitfalls

*   **Normal Noise:** Using analytic gradients for normals in NeuS can be noisy; this method uses finite differences for smoother normals [S1].
*   **Empty Regions:** Failure to properly query the Occupancy Grid may lead to sampling in empty regions, wasting computation [S1].
*   **Degenerate Weights:** If $a=0$ or $b=0$ in the nonlinear function $\hat{w}(s)$, the logarithmic term $\ln b - \ln a$ becomes undefined. Implementation should handle cases where weights are zero by falling back to uniform sampling or skipping the interval [G].
*   **Resolution Mismatch:** If the Occupancy Grid resolution is too low, many invalid samples may still be introduced within occupied cells, reducing efficiency [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def sample_ray(ray_origin, ray_direction, occupancy_grid, geometry_net, appearance_net, hash_encoding, 
               num_coarse_samples=64, num_fine_samples=48, epsilon=1e-4):
    """
    Performs two-stage sampling for a single ray.
    
    Args:
        ray_origin: (3,) array, camera origin.
        ray_direction: (3,) array, normalized ray direction.
        occupancy_grid: 3D binary array, 1 if occupied, 0 if empty.
        geometry_net: Function taking (x, hash_enc) -> (sdf, enc).
        appearance_net: Function taking (x, n, enc, d_sh) -> color.
        hash_encoding: Function taking (x) -> hash features.
        num_coarse_samples: Number of initial uniform samples.
        num_fine_samples: Number of fine samples per occupied interval.
        epsilon: Step size for finite difference normal computation.
        
    Returns:
        color: Rendered color for the ray.
        opacity: Accumulated opacity for mask loss.
    """
    
    # 1. Coarse Stage: Uniform sampling along the ray
    # Assume ray is bounded in [t_near, t_far]
    t_coarse = np.linspace(t_near, t_far, num_coarse_samples)
    x_coarse = ray_origin + t_coarse[:, None] * ray_direction
    
    # 2. Filter by Occupancy Grid
    # Map x_coarse to grid indices
    grid_indices = world_to_grid(x_coarse)
    is_occupied = occupancy_grid[grid_indices]
    
    # Identify occupied intervals
    occupied_indices = np.where(is_occupied)[0]
    if len(occupied_indices) == 0:
        return np.zeros(3), 0.0  # Empty ray
    
    # Group consecutive occupied indices into intervals
    intervals = find_consecutive_intervals(occupied_indices)
    
    # 3. Compute Coarse Weights
    weights = []
    sdf_values = []
    enc_features = []
    
    for idx in occupied_indices:
        x = x_coarse[idx]
        h = hash_encoding(x)
        sdf, enc = geometry_net(x, h)
        sdf_values.append(sdf)
        enc_features.append(enc)
        
        # Compute opacity alpha from sdf (standard NeuS formulation)
        alpha = compute_alpha(sdf)
        
        # Compute transmittance T
        # T_i = exp(-sum_{j<i} alpha_j * delta_t_j)
        # For simplicity, assume uniform delta_t for coarse stage
        if idx == 0:
            T = 1.0
        else:
            # Calculate T based on previous samples
            T = np.exp(-np.sum(alpha_values[:idx] * delta_t))
            
        w = T * alpha
        weights.append(w)
        
    # 4. Fine Stage: Nonlinear Sampling within Intervals
    fine_samples = []
    fine_normals = []
    fine_colors = []
    fine_opacities = []
    fine_transmittances = []
    
    current_T = 1.0 # Transmittance entering the first occupied interval
    
    for interval in intervals:
        t_start = t_coarse[interval[0]]
        t_end = t_coarse[interval[-1]]
        
        # Get weights at boundaries
        w_start = weights[interval[0]]
        w_end = weights[interval[-1]]
        
        a = w_start
        b = w_end
        
        # Handle degenerate cases
        if a == 0 and b == 0:
            # Uniform sampling if both weights are zero
            t_fine = np.linspace(t_start, t_end, num_fine_samples)
        elif a == 0:
            # Exponential growth from 0 to b
            # Integral of a*(b/a)^s is undefined if a=0. 
            # Fallback to linear or uniform if a=0
            t_fine = np.linspace(t_start, t_end, num_fine_samples)
        elif b == 0:
            # Exponential decay from a to 0
            # Integral of a*(b/a)^s is undefined if b=0.
            # Fallback to linear or uniform if b=0
            t_fine = np.linspace(t_start, t_end, num_fine_samples)
        else:
            # Nonlinear sampling using inverse transform
            # Integral from 0 to s: int_0^s a*(b/a)^u du = a * [(b/a)^s - 1] / ln(b/a)
            # We want to sample s such that the cumulative probability matches uniform random u in [0, 1]
            # u = ( (b/a)^s - 1 ) / ( (b/a)^1 - 1 )
            # (b/a)^s = 1 + u * ((b/a) - 1)
            # s = ln(1 + u * ((b/a) - 1)) / ln(b/a)
            
            u = np.random.uniform(0, 1, num_fine_samples)
            ratio = b / a
            s = np.log(1 + u * (ratio - 1)) / np.log(ratio)
            t_fine = t_start + s * (t_end - t_start)
            
        # 5. Compute Fine Samples
        x_fine = ray_origin + t_fine[:, None] * ray_direction
        
        # Compute Normals using Finite Differences
        normals = []
        for x in x_fine:
            h = hash_encoding(x)
            sdf = geometry_net(x, h)[0]
            # Perturb x in each axis
            x_p = np.zeros_like(x)
            x_m = np.zeros_like(x)
            for axis in range(3):
                x_p[axis] = x[axis] + epsilon
                x_m[axis] = x[axis] - epsilon
                h_p = hash_encoding(x_p)
                h_m = hash_encoding(x_m)
                sdf_p = geometry_net(x_p, h_p)[0]
                sdf_m = geometry_net(x_m, h_m)[0]
                grad_axis = (sdf_p - sdf_m) / (2 * epsilon)
                x_p[axis] = x[axis]
                x_m[axis] = x[axis]
            grad = np.array([grad_axis for grad_axis in [
                (geometry_net(x + np.array([epsilon, 0, 0]), hash_encoding(x + np.array([epsilon, 0, 0])))[0] - 
                 geometry_net(x - np.array([epsilon, 0, 0]), hash_encoding(x - np.array([epsilon, 0, 0])))[0]) / (2*epsilon),
                (geometry_net(x + np.array([0, epsilon, 0]), hash_encoding(x + np.array([0, epsilon, 0])))[0] - 
                 geometry_net(x - np.array([0, epsilon, 0]), hash_encoding(x - np.array([0, epsilon, 0])))[0]) / (2*epsilon),
                (geometry_net(x + np.array([0, 0, epsilon]), hash_encoding(x + np.array([0, 0, epsilon])))[0] - 
                 geometry_net(x - np.array([0, 0, epsilon]), hash_encoding(x - np.array([0, 0, epsilon])))[0]) / (2*epsilon)
            ]])
            n = grad / (np.linalg.norm(grad) + 1e-8)
            normals.append(n)
            
        normals = np.array(normals)
        
        # Compute Opacity and Transmittance for Fine Samples
        alpha_fine = []
        for i, x in enumerate(x_fine):
            h = hash_encoding(x)
            sdf, enc = geometry_net(x, h)
            alpha_fine.append(compute_alpha(sdf))
        alpha_fine = np.array(alpha_fine)
        
        # Update Transmittance
        # T_i = T_{i-1} * exp(-alpha_{i-1} * delta_t)
        # For the first sample in the interval, T is current_T
        # For subsequent samples, update T
        delta_t = t_fine[1] - t_fine[0] # Assume uniform within interval for simplicity
        T_fine = np.zeros(num_fine_samples)
        T_fine[0] = current_T
        for i in range(1, num_fine_samples):
            T_fine[i] = T_fine[i-1] * np.exp(-alpha_fine[i-1] * delta_t)
            
        # Compute Weights for Accumulation
        w_fine = T_fine * alpha_fine
        
        # 6. Compute Colors
        d_sh = encode_direction(ray_direction) # Spherical Harmonics encoding
        colors = []
        for i, x in enumerate(x_fine):
            h = hash_encoding(x)
            _, enc = geometry_net(x, h)
            color = appearance_net(x, normals[i], enc, d_sh)
            colors.append(color)
        colors = np.array(colors)
        
        # 7. Accumulate
        # Color contribution: w_i * color_i
        # Opacity contribution: w_i
        fine_colors.append(colors)
        fine_opacities.append(w_fine)
        fine_transmittances.append(T_fine)
        
        # Update current_T for next interval
        current_T = T_fine[-1] * np.exp(-alpha_fine[-1] * delta_t)
        
    # 8. Final Accumulation
    all_colors = np.concatenate(fine_colors)
    all_opacities = np.concatenate(fine_opacities)
    all_transmittances = np.concatenate(fine_transmittances)
    
    color = np.sum(all_colors * all_opacities[:, None], axis=0)
    opacity = np.sum(all_opacities)
    
    return color, opacity

def compute_alpha(sdf):
    # Standard NeuS alpha computation
    # alpha = 1 - exp(-sigma * delta_t)
    # sigma = max(0, -sdf / delta_t) * beta
    # Simplified: alpha = sigmoid(sdf * beta) * delta_t approximation or similar
    # Source does not specify exact alpha formula, but mentions T_i * alpha_i
    # Assuming standard NeRF/NeuS alpha from SDF
    beta = 100.0 # Typical beta value
    sigma = np.maximum(0, -sdf / 0.01) * beta # delta_t approx 0.01 for coarse
    alpha = 1 - np.exp(-sigma * 0.01)
    return alpha

def encode_direction(d):
    # Spherical Harmonics encoding
    # Placeholder for actual SH encoding
    return d
```

## Operating characteristics

*   **Time Complexity:** Reduces training time compared to NeuS by skipping empty regions and focusing samples near the surface [S1]. The use of hash encoding and shallow MLPs (1 layer for geometry) makes SDF computation faster than deeper networks like NeuS (8 layers) [S1].
*   **Memory Complexity:** Uses an Occupancy Grid (binary array) and Hash Encoding (16 levels, 2 features per level) [S1]. Memory usage is proportional to the grid size and hash table size.
*   **Measured Performance:** Tested on DTU and NeRF Synthetic datasets. Achieves better Chamfer Distance (CD) and Peak Signal-to-Noise Ratio (PSNR) compared to NeuS, Neus-acc, and Neus-facto [S1].
*   **Scaling:** Progressive training updates every 1000 iterations allow the model to learn from coarse to fine resolutions, improving robustness [S1].
*   **Strengths:** Avoids invalid sampling in empty regions; biases samples towards the surface, reducing the number of samples needed for high-quality reconstruction; smoother normals via finite differences [S1].
*   **Limitations:** Requires an Occupancy Grid, which may need to be pre-computed or learned; performance depends on the resolution of the grid and hash encoding [S1].
*   **When to Use:** When efficient surface reconstruction from RGB images is required, and computational resources are limited [S1].
*   **When Not to Use:** When high-frequency details are present and the Occupancy Grid resolution is insufficient to capture them, leading to invalid samples [S1].

## Background

*   **Origin:** Proposed by Siyuan He and Xinglin Liu from Wuyi University, published in March 2024 [S1].
*   **History:** Builds on NeRF [1] and NeuS [2]. Inspired by Instant-NGP [5] for occupancy grid usage and DoNeRF [15] for nonlinear sampling analysis [S1].
*   **Usage:** Used for neural implicit surface reconstruction, surface recovery, and novel view synthesis [S1].

## Sources

[S1] Research on Efficient Sampling of Neural Implicit Surface Reconstruction, https://doi.org/10.12677/csa.2024.143065, fetched 2026-10-29
