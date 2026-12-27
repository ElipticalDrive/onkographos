# D-NeuS Core Rendering

Also called: NeuS Renderer, NeuS SDF Volume Rendering

## Overview
D-NeuS Core Rendering is the primary volume rendering method for dynamic scenes in the D-NeuS framework, building on [NeuS Volume Rendering with SDF](24768-neus-volume-rendering-with-sdf.md) [S1, unofficial]. It renders the interior of a unit sphere by combining a Signed Distance Field (SDF) network with a color network, using a learned sharpness parameter (`inv_s`) to adaptively control the surface opacity [S1, unofficial]. It differs from standard NeRF by using SDF-based alpha estimation rather than density integration, and from static NeuS by supporting time-dependent inputs [S1, unofficial]. The method handles the transition to the background via a separate rendering pass [S1, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
- Ray origins `rays_o` and directions `rays_d` (shape: `[batch_size, 3]`) [S1, unofficial].
- Time steps `t` for dynamic deformation (shape: `[batch_size]` or broadcastable) [S1, unofficial].
- Sampling depths `z_vals` (shape: `[batch_size, n_samples]`), typically stratified or uniform along the ray [S1, unofficial].
- Background color `background_rgb` (optional, shape: `[batch_size, 3]`) [S1, unofficial].
- Background alpha `background_alpha` (optional, shape: `[batch_size, n_samples]`) [S1, unofficial].

**Outputs:**
- Rendered color `color` (shape: `[batch_size, 3]`) [S1, unofficial].
- Accumulated alpha `accumulated_alpha` (shape: `[batch_size]`) [S1, unofficial].
- Intermediate weights and features for loss computation [S1, unofficial].

### Data Structures
The method relies on four neural networks [S1, unofficial]:
1. **SDF Network**: Input `[batch_size, n_samples, 3]` (points) + time [S1, unofficial]. Output: SDF values `sdf` (`[batch_size, n_samples, 1]`) and feature vectors `feature_vector` (`[batch_size, n_samples, D_feat]`) [S1, unofficial].
2. **Color Network**: Input points, gradients, directions, and features [S1, unofficial]. Output: RGB color `sampled_color` (`[batch_size, n_samples, 3]`) [S1, unofficial].
3. **Deviation Network**: Input zeros (or latent code) [S1, unofficial]. Output: Sharpness parameter `inv_s` (`[batch_size, 1]`) [S1, unofficial].
4. **NeRF Outside Network**: Used for background rendering (see Subtopics) [S1, unofficial].

### Steps

1. **Ray Sampling and Geometry**: Compute section lengths `dists` and midpoints `mid_z_vals` from `z_vals` [S1, unofficial].
   $$ \text{dists} = z_{i+1} - z_i $$
   $$ \text{mid\_z\_vals} = \frac{z_i + z_{i+1}}{2} $$
   Compute 3D points `pts` along the ray:
   $$ \text{pts} = \text{rays\_o} + \text{mid\_z\_vals} \times \text{rays\_d} $$
   Determine the `inside_sphere` mask based on point norm < 1.0 [S1, unofficial].
   $$ \text{inside\_sphere} = (\|\text{pts}\| < 1.0) $$

2. **SDF Query**: Query the SDF network at `pts` to get SDF values and feature vectors [S1, unofficial].
   $$ \text{sdf\_nn\_output} = \text{sdf\_network}(\text{pts}, t) $$
   $$ \text{sdf} = \text{sdf\_nn\_output.sdf} $$
   $$ \text{feature\_vector} = \text{sdf\_nn\_output.features} $$

3. **Gradient Estimation**: Compute gradients of the SDF with respect to the spatial coordinates [S1, unofficial].
   $$ \text{gradients} = \nabla_{\text{pts}} \text{sdf} $$
   In practice, this is done via automatic differentiation [S1, unofficial].

4. **Sharpness Parameter**: Query the deviation network to get the inverse sharpness `inv_s` [S1, unofficial].
   $$ \text{inv\_s} = \text{deviation\_network}(\mathbf{0}) $$
   Clip `inv_s` to a stable range, e.g., $[10^{-6}, 10^6]$ [S1, unofficial].

5. **Cosine Annealing**: Compute the true cosine between the ray direction and the SDF gradient [S1, unofficial].
   $$ \text{true\_cos} = \sum (\text{dirs} \times \text{gradients}) $$
   Apply cosine annealing to ensure non-positive values for stable gradient estimation [S1, unofficial]. Let `cos_anneal_ratio` be a training schedule parameter (0 to 1).
   $$ \text{iter\_cos} = -\left( \text{ReLU}(-\text{true\_cos} \cdot 0.5 + 0.5) \cdot (1.0 - \text{cos\_anneal\_ratio}) + \text{ReLU}(-\text{true\_cos}) \cdot \text{cos\_anneal\_ratio} \right) $$

6. **SDF Estimation at Boundaries**: Estimate the SDF at the previous and next points along the ray segment to improve alpha accuracy [S1, unofficial].
   $$ \text{estimated\_next\_sdf} = \text{sdf} + \text{iter\_cos} \times \text{dists} \times 0.5 $$
   $$ \text{estimated\_prev\_sdf} = \text{sdf} - \text{iter\_cos} \times \text{dists} \times 0.5 $$

7. **Alpha Computation**: Compute the Cumulative Distribution Function (CDF) using the sigmoid function scaled by `inv_s` [S1, unofficial].
   $$ \text{prev\_cdf} = \sigma(\text{estimated\_prev\_sdf} \times \text{inv\_s}) $$
   $$ \text{curr\_cdf} = \sigma(\text{sdf} \times \text{inv\_s}) $$
   $$ \text{next\_cdf} = \sigma(\text{estimated\_next\_sdf} \times \text{inv\_s}) $$
   Compute alpha [S1, unofficial]:
   $$ \alpha = \frac{\text{curr\_cdf} - \text{prev\_cdf} + \epsilon}{\text{next\_cdf} - \text{prev\_cdf} + \epsilon} $$
   Clip $\alpha$ to $[0, 1]$ [S1, unofficial].

8. **Background Handling**: If `background_alpha` is provided, blend the alpha with the background contribution outside the sphere [S1, unofficial].
   $$ \alpha = \alpha \times \text{inside\_sphere} + \text{background\_alpha} \times (1.0 - \text{inside\_sphere}) $$

9. **Color Query**: Query the color network with points, gradients, directions, and features [S1, unofficial].
   $$ \text{sampled\_color} = \text{color\_network}(\text{pts}, \text{gradients}, \text{rays\_d}, \text{feature\_vector}) $$

10. **Compositing**: Compute transmittance $T$ and weights $w$ using the cumulative product of transmittance [S1, unofficial].
    $$ T_i = \prod_{j=1}^{i-1} (1 - \alpha_j) $$
    $$ w_i = \alpha_i \times T_i $$
    Accumulate color:
    $$ \text{color} = \sum_{i=1}^{n} w_i \times \text{sampled\_color}_i $$
    Accumulate alpha:
    $$ \text{accumulated\_alpha} = \sum_{i=1}^{n} w_i $$

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))

def relu(x):
    return max(0.0, x)

def d_neus_core_rendering(rays_o, rays_d, z_vals, t, sdf_network, color_network, deviation_network, background_alpha=None, cos_anneal_ratio=1.0):
    """
    Renders a batch of rays using D-NeuS core SDF-based volume rendering.
    
    Args:
        rays_o: [batch_size, 3]
        rays_d: [batch_size, 3]
        z_vals: [batch_size, n_samples]
        t: [batch_size] or scalar, time steps
        sdf_network: Function returning (sdf, features)
        color_network: Function returning color
        deviation_network: Function returning inv_s
        background_alpha: [batch_size, n_samples] or None
        cos_anneal_ratio: float, 0.0 to 1.0
        
    Returns:
        color: [batch_size, 3]
        accumulated_alpha: [batch_size]
    """
    batch_size, n_samples = len(z_vals), len(z_vals[0])
    
    # 1. Compute midpoints and distances
    mid_z_vals = [(z_vals[i][j] + z_vals[i][j+1]) / 2.0 for i in range(batch_size) for j in range(n_samples-1)]
    mid_z_vals = [mid_z_vals[i*(n_samples-1):(i+1)*(n_samples-1)] for i in range(batch_size)]
    dists = [[z_vals[i][j+1] - z_vals[i][j] for j in range(n_samples-1)] for i in range(batch_size)]
    
    # 2. Compute 3D points
    pts = [[[rays_o[i][k] + mid_z_vals[i][j] * rays_d[i][k] for k in range(3)] for j in range(n_samples-1)] for i in range(batch_size)]
    
    # 3. Inside sphere mask
    inside_sphere = [[1.0 if math.sqrt(sum(p[k]**2 for k in range(3))) < 1.0 else 0.0 for p in pts[i]] for i in range(batch_size)]
    
    # 4. Query SDF network
    sdf_output = sdf_network(pts, t)
    sdf = sdf_output.sdf
    feature_vector = sdf_output.features
    
    # 5. Compute gradients
    gradients = sdf_network.gradient(pts).squeeze()
    
    # 6. Query deviation network for inv_s
    inv_s_raw = deviation_network([[0.0, 0.0, 0.0]])[:, :1]
    inv_s = [[max(1e-6, min(1e6, v[0]))] for v in inv_s_raw]
    
    # 7. Cosine annealing
    true_cos = [[sum(rays_d[i][k] * gradients[i][j][k] for k in range(3)) for j in range(n_samples-1)] for i in range(batch_size)]
    iter_cos = [[- (relu(-true_cos[i][j] * 0.5 + 0.5) * (1.0 - cos_anneal_ratio) + relu(-true_cos[i][j]) * cos_anneal_ratio) for j in range(n_samples-1)] for i in range(batch_size)]
    
    # 8. Estimate SDF at boundaries
    estimated_next_sdf = [[[sdf[i][j][0] + iter_cos[i][j] * dists[i][j] * 0.5] for j in range(n_samples-1)] for i in range(batch_size)]
    estimated_prev_sdf = [[[sdf[i][j][0] - iter_cos[i][j] * dists[i][j] * 0.5] for j in range(n_samples-1)] for i in range(batch_size)]
    
    # 9. Compute CDFs and Alpha
    prev_cdf = [[[sigmoid(estimated_prev_sdf[i][j][0] * inv_s[i][0][0])] for j in range(n_samples-1)] for i in range(batch_size)]
    curr_cdf = [[[sigmoid(sdf[i][j][0] * inv_s[i][0][0])] for j in range(n_samples-1)] for i in range(batch_size)]
    next_cdf = [[[sigmoid(estimated_next_sdf[i][j][0] * inv_s[i][0][0])] for j in range(n_samples-1)] for i in range(batch_size)]
    
    p = [[[curr_cdf[i][j][0] - prev_cdf[i][j][0]] for j in range(n_samples-1)] for i in range(batch_size)]
    c = [[[next_cdf[i][j][0] - prev_cdf[i][j][0]] for j in range(n_samples-1)] for i in range(batch_size)]
    
    alpha = [[max(0.0, min(1.0, (p[i][j][0] + 1e-5) / (c[i][j][0] + 1e-5))) for j in range(n_samples-1)] for i in range(batch_size)]
    
    # 10. Background handling
    if background_alpha is not None:
        alpha = [[alpha[i][j] * inside_sphere[i][j] + background_alpha[i][j] * (1.0 - inside_sphere[i][j]) for j in range(n_samples-1)] for i in range(batch_size)]
    else:
        alpha = [[alpha[i][j] * inside_sphere[i][j] for j in range(n_samples-1)] for i in range(batch_size)]
        
    # 11. Query Color Network
    sampled_color = color_network(pts, gradients, rays_d, feature_vector)
    
    # 12. Compositing
    transmittance = [[[1.0] + [transmittance[i][j-1][0] * (1.0 - alpha[i][j-1] + 1e-7) for j in range(1, n_samples-1)]] for i in range(batch_size)]
    transmittance = [[[t[0]] for t in transmittance[i][1:]] for i in range(batch_size)]
    
    weights = [[alpha[i][j] * transmittance[i][j][0] for j in range(n_samples-1)] for i in range(batch_size)]
    
    color = [[sum(weights[i][j][0] * sampled_color[i][j][k] for j in range(n_samples-1)) for k in range(3)] for i in range(batch_size)]
    accumulated_alpha = [sum(weights[i][j][0] for j in range(n_samples-1)) for i in range(batch_size)]
    
    return color, accumulated_alpha
```

## Subtopics

### D-NeuS Outside Rendering
Renders the background (outside the unit sphere) using a standard NeRF-like volume rendering approach with density and color networks [S1, unofficial]. Points are normalized by their distance to the center to handle the infinite background [S1, unofficial]. Alpha is computed using softplus density [S1, unofficial]. This method is chosen when the scene contains objects outside the primary unit sphere of interest or when a full background is required [S1, unofficial]. It does not use SDFs or gradients for alpha estimation [S1, unofficial].

## Operating characteristics

**Time Complexity:** $O(N \cdot B)$, where $N$ is the number of samples per ray and $B$ is the batch size [S1, unofficial]. The dominant cost is the forward pass through the SDF and Color networks for each sample [S1, unofficial].

**Memory Complexity:** $O(N \cdot B \cdot D)$, where $D$ is the feature dimension [S1, unofficial]. Gradients require storing intermediate activations for backpropagation [S1, unofficial].

**Performance:** Performance depends heavily on the network size and the number of samples [S1, unofficial]. Dynamic scenes require time-dependent network inputs, which may increase computation slightly compared to static NeuS [S1, unofficial]. The use of `inv_s` adaptation can reduce the required number of samples near surfaces compared to fixed-threshold methods [S1, unofficial].

**Strengths:**
- High-quality surface reconstruction due to SDF guidance [S1, unofficial].
- Adaptive sharpness parameter allows for fine details [S1, unofficial].
- Handles dynamic scenes via time inputs [S1, unofficial].

**Limitations:**
- Requires careful tuning of `inv_s` and `cos_anneal_ratio` [S1, unofficial].
- SDF gradient computation can be unstable if the SDF is not smooth [S1, unofficial].
- Background rendering is separate and may have aliasing issues if not sampled sufficiently [S1, unofficial].

**When to use:**
- When high-fidelity surface reconstruction is needed for dynamic scenes [S1, unofficial].
- When the scene is contained within a unit sphere or can be normalized [S1, unofficial].

**When not to use:**
- For scenes with large, unbounded backgrounds where NeRF-style density is more appropriate [S1, unofficial].
- When computational resources are extremely limited and SDF evaluation is too costly [S1, unofficial].

## Background

D-NeuS (Dynamic NeuS) was introduced by the Fraunhofer HHI group [S1, unofficial]. It extends the NeuS (Neural Implicit Surfaces) method to handle dynamic scenes by incorporating time as an input to the neural networks [S1, unofficial]. The core rendering method relies on the SDF-based volume rendering technique proposed in NeuS, adapted for dynamic inputs [S1, unofficial]. The deviation network for sharpness parameter learning is a key component inherited from NeuS [S1, unofficial]. The method is implemented in the D-Neus repository [S1, unofficial].

## Sources

[S1] fraunhoferhhi/D-NeuS, https://github.com/fraunhoferhhi/D-NeuS, fetched 2026-11-08 (unofficial)
