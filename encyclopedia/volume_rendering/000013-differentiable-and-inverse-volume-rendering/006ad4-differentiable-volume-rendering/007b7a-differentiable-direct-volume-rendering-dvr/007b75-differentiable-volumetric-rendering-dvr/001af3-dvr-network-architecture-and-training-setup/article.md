# DVR Network Architecture and Training Setup

Also called: DVR Implementation Details, DepthFunction, DepthModule, Differentiable Volumetric Rendering (Depth Estimation via Implicit Surface), Network Architecture and Training Configuration, Volume Rendering Integration

## Overview
This method defines the neural network architecture, sampling schedules, and optimization configuration required to train a Differentiable Direct Volume Rendering (DVR) system [S1, S4, unofficial]. It estimates depth and renders images from implicit 3D representations by marching along rays and finding the surface intersection where the occupancy logit equals a threshold, with gradients computed analytically for backpropagation [S1, unofficial]. It integrates color and density along rays using alpha compositing equations, computing the final pixel color as a weighted sum of sampled features [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Camera rays defined by origin $\mathbf{r}_0$ and direction $\mathbf{d}$; a decoder network $f_\theta$; training iteration count $it$; configuration parameters ($\tau, n_{steps}, n_{secant\_steps}, depth\_range, method, check\_cube\_intersection, max\_points, schedule\_ray\_sampling, schedule\_milestones, init\_resolution, chunk\_size, white\_background, \epsilon, s_0, \Delta s$) [S1, S2, S4, unofficial].
*   **Outputs:** Rendered color image $C$, depth map $D$, and transmittance/weight tensors for gradient computation [S2, unofficial].

**Data Structures:**
*   **DepthModule:** A PyTorch module holding the configuration parameters [S1, unofficial]. It manages the ray sampling schedule and delegates the core differentiable rendering logic to `DepthFunction` [S1, unofficial].
*   **DepthFunction:** A `torch.autograd.Function` subclass that implements the forward and backward passes for surface intersection and volume rendering [S1, unofficial].
*   **Ray Sampling:** A list of depth values along the ray [S2, unofficial]. The first segment's transmittance is initialized to 1.0 [S2, unofficial].

**Parameters:**
*   $\tau$ (float): Threshold for occupancy logits to determine surface intersection. Default: 0.5 [S1, unofficial].
*   $n_{steps}$ (tuple): Number of evaluation steps for initial ray sampling. Default: $[128, 129]$ [S1, unofficial].
*   $n_{secant\_steps}$ (int): Number of refinement steps for the root-finding algorithm. Default: 8 [S1, unofficial].
*   $depth\_range$ (tuple): Range of possible depth values. Default: $[0., 2.4]$ [S1, unofficial].
*   $method$ (string): Refinement method. Options: 'secant' (default) [S1, unofficial].
*   $check\_cube\_intersection$ (bool): Whether to intersect rays with the unit cube. Default: True [S1, unofficial].
*   $max\_points$ (int): Maximum number of points loaded to GPU memory. Default: 3,700,000 [S1, unofficial].
*   $schedule\_ray\_sampling$ (bool): Whether to schedule ray sampling accuracy. Default: True [S1, unofficial].
*   $schedule\_milestones$ (list): Training iterations after which sampling accuracy doubles. Default: $[50000, 100000, 250000]$ [S1, unofficial].
*   $init\_resolution$ (int): Initial resolution for ray sampling. Default: 16 [S1, unofficial].
*   $chunk\_size$ (int): Number of rays processed in a single forward pass [S2, unofficial].
*   $white\_background$ (bool): Composite against white background. Default: False [S2, unofficial].
*   $\epsilon$ (float): Small constant added to density/delta products to prevent numerical instability [S2, unofficial].
*   $s_0$ (float): Start of ray sampling interval (closest possible surface point) [S4, unofficial].
*   $\Delta s$ (float): Step size for equally-spaced samples [S4, unofficial].

**Algorithm Steps:**

1.  **Initialization:** Initialize `DepthModule` with parameters $\tau$, $n_{steps}$, $n_{secant\_steps}$, $depth\_range$, $method$, $check\_cube\_intersection$, $max\_points$, $schedule\_ray\_sampling$, $schedule\_milestones$, and $init\_resolution$ [S1, unofficial]. Initialize transmittance tensor $T$ with shape $(N, 1)$ filled with ones for the first segment [S2, unofficial].
2.  **Ray Sampling Schedule:** Determine the number of steps $n_{steps}$ for the current iteration $it$ [S1, unofficial]. If `schedule_ray_sampling` is True and $it$ is provided, call `get_sampling_accuracy(it)` [S1, unofficial]. `get_sampling_accuracy(it)` returns $[res, res + 1]$ based on milestones, starting at `init_resolution` and doubling $res$ after each milestone is passed [S1, unofficial]. Sample $n$ uniformly from the range $[n_{steps}[0], n_{steps}[1]]$ [S1, unofficial].
3.  **Chunk Processing:** To manage memory, iterate over rays in batches of `chunk_size` [S2, unofficial].
4.  **Surface Intersection (DepthFunction.apply):** If $n_{steps}[1] > 1$, call `DepthFunction.apply` with inputs: $\mathbf{r}_0$, $\mathbf{d}$, decoder, context $c$, $n$, $n_{secant\_steps}$, $\tau$, $depth\_range$, $method$, $check\_cube\_intersection$, $max\_points$, and decoder parameters [S1, unofficial]. Otherwise, return a tensor of infinity [S1, unofficial]. Inside `DepthFunction`:
    *   **Coarse Sampling:** Evaluate the decoder $f_\theta$ at $n$ equally-spaced points along the ray. The coordinates are $\mathbf{p}_j^{\text{ray}} = \mathbf{r}(j\Delta s + s_0)$ for $j=1 \dots n$ [S4, unofficial].
    *   **Root Finding:** Find the interval where the occupancy logit crosses $\tau$. Apply the secant method (bisection) for $n_{secant\_steps}$ iterations to refine the depth $\hat{d}$ [S4, unofficial]. Initialize $d_{pred} = (d_{low} + d_{high}) / 2$ [S1, unofficial]. Loop $i$ in range $n_{secant\_steps}$: compute midpoint point $\mathbf{p}_{mid} = \mathbf{r}_{0,masked} + d_{pred} \mathbf{d}_{masked}$ [S1, unofficial]. Compute $f_{mid} = f_\theta(\mathbf{p}_{mid}, c, \text{only\_occupancy=True}) - \logit_\tau$ [S1, unofficial]. Update intervals: if $f_{mid} < 0$, set $d_{low} = d_{pred}$; else $d_{high} = d_{pred}$ [S1, unofficial]. Update $d_{pred} = 0.5 (d_{low} + d_{high})$ [S1, unofficial]. Return $d_{pred}$ [S1, unofficial].
5.  **Volume Rendering (Alpha Compositing):** Compute segment lengths (deltas) $\delta_i$ by subtracting adjacent depth values. Append a large value ($10^{10}$) for the last segment to handle ray termination [S2, unofficial]. Iterate through segments $i$ from 1 to $D-1$: compute transmittance $T_i = T_{i-1} \cdot \exp(-\sigma_{i-1} \cdot \delta_{i-1} + \epsilon)$ [S2, unofficial]. Compute weights $w_i = T_i \cdot (1 - \exp(-\sigma_i \cdot \delta_i + \epsilon))$ [S2, unofficial]. Aggregate features: color $C = \sum w_i \cdot c_i$ and depth $D = \sum w_i \cdot z_i$ [S2, unofficial]. If `white_background` is True, composite against white background [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

class DepthFunction(torch.autograd.Function):
    @staticmethod
    def run_bisection_method(d_low, d_high, n_secant_steps, ray0_masked, ray_direction_masked, decoder, c, logit_tau):
        d_pred = (d_low + d_high) / 2.0
        for _ in range(n_secant_steps):
            p_mid = ray0_masked + d_pred.unsqueeze(-1) * ray_direction_masked
            with torch.no_grad():
                f_mid = decoder(p_mid, c, batchwise=False, only_occupancy=True) - logit_tau
            ind_low = f_mid < 0
            d_low[ind_low] = d_pred[ind_low]
            d_high[~ind_low] = d_pred[~ind_low]
            d_pred = 0.5 * (d_low + d_high)
        return d_pred

    @staticmethod
    def forward(ctx, ray0, ray_direction, decoder, c, n_steps, n_secant_steps, tau, depth_range, method, 
                check_cube_intersection, max_points, white_background, eps, chunk_size, *decoder_params):
        # 1. Determine number of steps
        n = n_steps[0]
        s0 = depth_range[0]
        
        all_colors = []
        all_depths = []
        
        for start in range(0, ray0.shape[0], chunk_size):
            end = min(start + chunk_size, ray0.shape[0])
            r0_chunk = ray0[start:end]
            rd_chunk = ray_direction[start:end]
            
            # 2. Coarse Sampling
            t_values = torch.linspace(s0, depth_range[1], n)
            points = r0_chunk.unsqueeze(1) + t_values.unsqueeze(0).unsqueeze(0) * rd_chunk.unsqueeze(1)
            occupancy_logits = decoder(points, c, *decoder_params)[:, :, 0]
            
            # 3. Find root interval
            crossed = occupancy_logits >= tau
            if not torch.any(crossed):
                all_colors.append(torch.zeros_like(r0_chunk[:, :1].expand(-1, -1, 3)))
                all_depths.append(torch.zeros_like(r0_chunk[:, :1]))
                continue
                
            indices = torch.argmax(crossed.float(), dim=1)
            d_low = t_values[indices]
            d_high = t_values[indices + 1]
            
            # 4. Refine depth using bisection
            d_pred = DepthFunction.run_bisection_method(
                d_low, d_high, n_secant_steps, 
                r0_chunk, rd_chunk, decoder, c, tau
            )
            
            # 5. Fine Sampling around d_pred
            n_fine = 32
            fine_offsets = torch.linspace(-0.1, 0.1, n_fine)
            fine_t = d_pred.unsqueeze(1) + fine_offsets.unsqueeze(0)
            fine_t = torch.clamp(fine_t, min=depth_range[0], max=depth_range[1])
            fine_points = r0_chunk.unsqueeze(1) + fine_t.unsqueeze(2) * rd_chunk.unsqueeze(1)
            
            fine_output = decoder(fine_points, c, *decoder_params)
            sigma = fine_output[:, :, 0]
            color = fine_output[:, :, 1:]
            
            # 6. Volume Rendering
            sorted_indices = torch.argsort(fine_t, dim=1)
            fine_t_sorted = torch.gather(fine_t, 1, sorted_indices)
            sigma_sorted = torch.gather(sigma, 1, sorted_indices)
            color_sorted = torch.gather(color, 2, sorted_indices.unsqueeze(2).expand(-1, -1, 3))
            
            deltas = torch.diff(fine_t_sorted, dim=1)
            deltas = torch.cat([deltas, torch.full((deltas.shape[0], 1), 1e10, device=deltas.device)], dim=1)
            
            T = torch.ones(deltas.shape[0], 1, device=deltas.device)
            color_acc = torch.zeros(deltas.shape[0], 1, 3, device=deltas.device)
            depth_acc = torch.zeros(deltas.shape[0], 1, device=deltas.device)
            
            for i in range(deltas.shape[1]):
                w_i = T * (1 - torch.exp(-sigma_sorted[:, i] * deltas[:, i] + eps))
                color_acc = color_acc + w_i.unsqueeze(2) * color_sorted[:, i]
                depth_acc = depth_acc + w_i * fine_t_sorted[:, i].unsqueeze(1)
                T = T * torch.exp(-sigma_sorted[:, i] * deltas[:, i] + eps)
                
            if white_background:
                total_alpha = 1 - T
                color_acc = color_acc + total_alpha.unsqueeze(2) * 1.0
                
            all_colors.append(color_acc)
            all_depths.append(depth_acc)
            
        return torch.cat(all_colors, dim=0), torch.cat(all_depths, dim=0)

    @staticmethod
    def backward(ctx, grad_color, grad_depth):
        # The sources do not provide the backward pass implementation.
        return None, None, None, None, None, None, None, None, None, None, None, None, None, *([None] * len(ctx.saved_tensors[13:]))
```

**Edge Cases and Pitfalls:**
*   **Precision:** The bisection method relies on the occupancy logit crossing $\tau$ [S4, unofficial]. If the network output is flat or noisy, the root finding may fail [G]. Use `check_cube_intersection` to ensure rays are within the valid domain [S1, unofficial].
*   **Numerical Stability:** Add $\epsilon$ to the exponent in transmittance and weight calculations to prevent `exp(0)` or `exp(-inf)` issues [S2, unofficial].
*   **Memory:** Use `chunk_size` to process rays in batches to avoid OOM errors on large scenes [S2, unofficial].
*   **Boundary Conditions:** Append a large delta ($10^{10}$) to the last segment to ensure the ray terminates correctly [S2, unofficial].

## Subtopics

### [NeRF Model Initialization](1868-nerf-model-initialization.md)
Establishes the neural network architecture, positional encoding schemes, and sampling parameters required to train a Neural Radiance Field (NeRF). It sets itself apart by using a coordinate-based MLP rather than a voxel grid.

### [Direct Voxel Grid Optimization (DVGO)](2184-direct-voxel-grid-optimization-dvgo.md)
Replaces the MLP with direct voxel grids for density and color features, enabling significantly faster training and inference. It sets itself apart by using a dense voxel grid representation rather than a coordinate-based MLP.

### [Training Loss Functions for Implicit 3D Representation](23504-training-loss-functions-for-implicit-3d-representation.md)
Defines the multi-task loss function used to train implicit 3D representation networks using 2D image supervision. It sets itself apart by explicitly decoupling the optimization of surface presence from surface appearance.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Proportional to the number of rays and samples [S2, unofficial]. Chunking reduces peak memory usage [S2, unofficial].
*   **Measured Performance:** Trained on a single NVIDIA V100 GPU with a batch size of 64 images with 1024 random pixels each [S3][S4, unofficial].
*   **Strengths:** Differentiable end-to-end training; accurate surface reconstruction via root finding [S4, unofficial].
*   **Limitations:** Slow inference due to ray marching and root finding; sensitive to hyperparameters like $\tau$ and sampling schedule [S1, S4, unofficial].

## Background
The method originates from the DVR project and associated codebases [S1, S2, unofficial]. It builds on the concept of Occupancy Networks by Mescheder et al. (CVPR 2019) [S1, unofficial]. The implementation details provided are based on the official repository [S1, unofficial] and associated codebases [S2, unofficial].

## Sources
[S1] autonomousvision/differentiable_volumetric_rendering, https://github.com/autonomousvision/differentiable_volumetric_rendering, fetched 2026-10-26 (unofficial)
[S2] omkarchittar/Neural_Radiance_Fields, https://github.com/omkarchittar/Neural_Radiance_Fields, fetched 2026-10-26 (unofficial)
[S3] Differentiable Volumetric Rendering: Learning Implicit 3D Representations without 3D Supervision, https://www.youtube.com/watch?v=lcub1KH-mmk, fetched 2026-10-27
[S4] Differentiable Volumetric Rendering - CVF Open Access, https://openaccess.thecvf.com/content_CVPR_2020/html/Niemeyer_Differentiable_Volumetric_Rendering_Learning_Implicit_3D_Representations_Without_3D_Supervision_CVPR_2020_paper.html, fetched 2026-10-30 (unofficial)
