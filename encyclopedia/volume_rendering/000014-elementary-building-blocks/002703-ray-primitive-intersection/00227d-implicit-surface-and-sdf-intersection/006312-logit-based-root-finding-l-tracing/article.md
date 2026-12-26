# Logit-based Root Finding (L-Tracing)

Also called: L-Tracing, Root Finding Surface Points, secant method for implicit surfaces

## Overview
L-Tracing is a wrapper function that prepares ray data and calls the secant method to find surface intersections for a batch of rays, handling near/far plane clipping and tensor reshaping [S1, unofficial]. It finds the intersection distance $d$ of a ray with an implicit surface defined by a neural network outputting logits [S1, unofficial]. It solves the problem of locating the zero-crossing of a signed distance-like function in a differentiable rendering pipeline by combining a coarse sampling grid to locate sign changes with a secant method refinement [S1, unofficial]. It is distinguished from standard Signed Distance Function (SDF) intersection methods by its specific handling of neural network logits, where the convention is positive outside the surface and negative inside (opposite to standard DVR), and by its use of a cost-matrix-based sign-change detection to efficiently identify the first entry point along the ray [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs:**
    *   `rays_o`: Tensor of ray origins, shape `[B, N_rays, 3]` or `[N_rays, 3]` [S1, unofficial].
    *   `rays_d`: Tensor of ray directions, shape `[B, N_rays, 3]` or `[N_rays, 3]` [S1, unofficial].
    *   `near`: Scalar or tensor specifying the near plane distance [S1, unofficial].
    *   `far`: Scalar or tensor specifying the far plane distance [S1, unofficial].
    *   `surface_query_fn`: A callable neural network that takes 3D points and returns logits [S1, unofficial].
    *   `logit_tau`: Scalar bias subtracted from network output to center logits [S1, unofficial].
    *   `N_steps`: Integer, number of coarse samples along the ray (default 256) [S1, unofficial].
    *   `N_secant_steps`: Integer, number of secant iterations (passed to refinement) [S1, unofficial].
    *   `fill_inf`: Boolean, how to handle rays with no intersection [S1, unofficial].
*   **Outputs:**
    *   `pt_pred`: Tensor of 3D intersection points, shape `[B, N_rays, 3]` [S1, unofficial].
    *   `d_pred`: Tensor of intersection distances, shape `[B, N_rays]` [S1, unofficial].

**Data Structures**
*   `t`: Linear space tensor of shape `[B, N_rays, N_steps, 1]` with values in $[0, 1]$ [S1, unofficial].
*   `d_proposal`: Tensor of proposed distances, shape `[B, N_rays, N_steps, 1]` [S1, unofficial].
*   `p_proposal`: Tensor of query points, shape `[B, N_rays, N_steps, 3]` [S1, unofficial].
*   `val`: Tensor of logits, shape `[B, N_rays, N_steps]` [S1, unofficial].
*   `sign`: Sign matrix, shape `[B, N_rays, N_steps]` [S1, unofficial].
*   `cost_matrix`: Matrix for finding the first sign change, shape `[B, N_rays, N_steps]` [S1, unofficial].

**Parameters**
*   `N_steps`: Default 256. Controls coarse grid resolution [S1, unofficial].
*   `logit_tau`: Bias term. Not given in the sources.
*   `N_secant_steps`: Not given in the sources.
*   `fill_inf`: Boolean flag to handle infinite distances. Not given in the sources.

**Algorithm Steps**
1.  **Batching:** If `batched` is False, unsqueeze `rays_o` and `rays_d` at dimension 0 to ensure shape `[1, N_rays, 3]` [S1, unofficial].
2.  **Tensor Conversion:** Convert scalar `near` and `far` to tensors matching the shape of `rays_o` if they are not already tensors [S1, unofficial].
3.  **Coarse Sampling Grid:** Create `t` as a linear space from 0.0 to 1.0 with `N_steps` elements [S1, unofficial]. Reshape `t` to `[B, N_rays, N_steps, 1]` [S1, unofficial].
4.  **Propose Distances:** Compute proposal distances:
    $$d_{proposal} = near \times (1 - t) + far \times t$$
    Compute query points:
    $$p_{proposal} = rays_o + d_{proposal} \times rays_d$$
    [S1, unofficial]
5.  **Network Query:** Query the surface network at $p_{proposal}$ to get logits [S1, unofficial]. Center the values:
    $$val = surface\_query\_fn(p_{proposal}) - logit\_tau$$
    Shape of `val` is `[B, N_rays, N_steps]` [S1, unofficial].
6.  **Initial Occupancy Check:** Check if the first sample point (index 0) is inside the surface [S1, unofficial]. The convention is positive outside, negative inside [S1, unofficial]. If $val[..., 0] > 0$, the first point is outside (not occupied) [S1, unofficial]. Let $mask_{0\_not\_occupied}$ be the boolean mask where $val[..., 0] > 0$ [S1, unofficial].
7.  **Sign Change Detection:**
    *   Construct a sign matrix for adjacent pairs [S1, unofficial]. For $i < N_{steps}-1$:
        $$sign[i] = \text{sign}(val[i] \times val[i+1])$$
        For the last element, set $sign[N_{steps}-1] = 1$ [S1, unofficial].
    *   Create a cost matrix by multiplying the sign matrix by descending indices $[N_{steps}, N_{steps}-1, \dots, 1]$ [S1, unofficial].
    *   Find the minimum cost and its index for each ray [S1, unofficial]. A negative minimum cost indicates a sign change occurred [S1, unofficial].
8.  **Masking Valid Rays:**
    *   Identify rays with at least one sign change: $mask_{sign\_change} = (values < 0)$ [S1, unofficial].
    *   Verify the sign change is from positive (outside) to negative (inside) [S1, unofficial]. Check if the value at the identified index is positive: $mask_{pos\_to\_neg} = val[..., indices] > 0$ [S1, unofficial].
    *   Combine masks: $mask = mask_{sign\_change} \text{ AND } mask_{pos\_to\_neg} \text{ AND } mask_{0\_not\_occupied}$ [S1, unofficial].
9.  **Secant Method Refinement:**
    *   Extract bounds for masked rays:
        *   $d_{high}, f_{high}$: Distance and value at the index where sign change was detected [S1, unofficial].
        *   $d_{low}, f_{low}$: Distance and value at the next index (clamped to $N_{steps}-1$) [S1, unofficial].
    *   Run the secant method using $f_{low}, f_{high}, d_{low}, d_{high}$, ray origins/directions, and the network function to find refined depth $d_{pred}$ for masked rays [S1, unofficial].
10. **Compute Points:**
    *   For masked rays: $pt_{pred} = rays_o + d_{pred} \times rays_d$ [S1, unofficial].
    *   For unmasked rays: Initialize $pt_{pred}$ to ones [S1, unofficial].
11. **Handle No Intersection:**
    *   If `fill_inf` is false, set depth to `far` [S1, unofficial].
    *   If `fill_inf` is true, set depth to `np.inf` [S1, unofficial].
    *   If the first point was occupied ($mask_{0\_not\_occupied} == 0$), set depth to 0 [S1, unofficial].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import numpy as np

def l_tracing(rays_o, rays_d, near, far, surface_query_fn, logit_tau, 
              N_steps=256, N_secant_steps=10, fill_inf=False, batched=False):
    """
    L-Tracing: Logit-based Root Finding for implicit surfaces.
    
    Args:
        rays_o: Ray origins [B, N_rays, 3] or [N_rays, 3]
        rays_d: Ray directions [B, N_rays, 3] or [N_rays, 3]
        near: Near plane distance (scalar or tensor)
        far: Far plane distance (scalar or tensor)
        surface_query_fn: Neural network returning logits for 3D points
        logit_tau: Bias to subtract from logits
        N_steps: Number of coarse samples
        N_secant_steps: Number of secant iterations
        fill_inf: If True, set no-intersection depth to inf, else far
        batched: If False, assume single batch dimension
        
    Returns:
        pt_pred: Intersection points [B, N_rays, 3]
        d_pred: Intersection distances [B, N_rays]
    """
    # 1. Batching
    if not batched:
        rays_o = torch.as_tensor(rays_o).unsqueeze(0)
        rays_d = torch.as_tensor(rays_d).unsqueeze(0)
    B, N_rays, _ = rays_o.shape
    
    # 2. Tensor Conversion
    if not isinstance(near, torch.Tensor):
        near = torch.full((B, N_rays), near, device=rays_o.device)
    if not isinstance(far, torch.Tensor):
        far = torch.full((B, N_rays), far, device=rays_o.device)
        
    # 3. Coarse Sampling Grid
    t = torch.linspace(0.0, 1.0, N_steps, device=rays_o.device).view(1, 1, N_steps, 1)
    t = t.expand(B, N_rays, N_steps, 1)
    
    # 4. Propose Distances
    d_proposal = near * (1 - t) + far * t  # [B, N_rays, N_steps, 1]
    d_proposal = d_proposal.squeeze(-1)    # [B, N_rays, N_steps]
    
    rays_o_exp = rays_o.unsqueeze(2).expand(B, N_rays, N_steps, 3)
    rays_d_exp = rays_d.unsqueeze(2).expand(B, N_rays, N_steps, 3)
    p_proposal = rays_o_exp + d_proposal.unsqueeze(-1) * rays_d_exp
    
    # 5. Network Query
    val = surface_query_fn(p_proposal) - logit_tau  # [B, N_rays, N_steps]
    
    # 6. Initial Occupancy Check
    mask_0_not_occupied = val[:, :, 0] > 0
    
    # 7. Sign Change Detection
    sign_matrix = torch.sign(val[:, :, :-1] * val[:, :, 1:])  # [B, N_rays, N_steps-1]
    last_sign = torch.ones(B, N_rays, 1, device=rays_o.device)
    sign_matrix = torch.cat([sign_matrix, last_sign], dim=-1)  # [B, N_rays, N_steps]
    
    indices = torch.arange(N_steps, 0, -1, device=rays_o.device).view(1, 1, N_steps)
    cost_matrix = sign_matrix * indices
    min_cost, idx = torch.min(cost_matrix, dim=-1)  # idx: [B, N_rays]
    
    # 8. Masking Valid Rays
    mask_sign_change = min_cost < 0
    val_at_idx = torch.gather(val, 2, idx.unsqueeze(1)).squeeze(1)  # [B, N_rays]
    mask_pos_to_neg = val_at_idx > 0
    mask = mask_sign_change & mask_pos_to_neg & mask_0_not_occupied
    
    # 9. Secant Method Refinement
    d_pred = torch.full((B, N_rays), float('inf'), device=rays_o.device)
    if mask.any():
        d_high = torch.gather(d_proposal, 2, idx.unsqueeze(1)).squeeze(1)
        f_high = val_at_idx
        next_idx = torch.clamp(idx + 1, max=N_steps - 1)
        d_low = torch.gather(d_proposal, 2, next_idx.unsqueeze(1)).squeeze(1)
        f_low = torch.gather(val, 2, next_idx.unsqueeze(1)).squeeze(1)
        
        d_curr, f_curr = d_low.clone(), f_low.clone()
        d_prev, f_prev = d_high.clone(), f_high.clone()
        
        for _ in range(N_secant_steps):
            denom = f_prev - f_curr
            denom = torch.where(denom == 0, torch.ones_like(denom) * 1e-8, denom)
            d_next = d_curr - f_curr * (d_prev - d_curr) / denom
            p_next = rays_o + d_next.unsqueeze(-1) * rays_d
            f_next = surface_query_fn(p_next) - logit_tau
            d_prev, f_prev = d_curr.clone(), f_curr.clone()
            d_curr, f_curr = d_next.clone(), f_next.clone()
        d_pred[mask] = d_curr[mask]
        
    # 10. Compute Points
    pt_pred = torch.ones(B, N_rays, 3, device=rays_o.device)
    if mask.any():
        pt_pred[mask] = rays_o[mask] + d_pred[mask].unsqueeze(-1) * rays_d[mask]
        
    # 11. Handle No Intersection
    if not fill_inf:
        d_pred[~mask] = far[~mask]
    else:
        d_pred[~mask] = float('inf')
    d_pred[~mask_0_not_occupied] = 0
    
    return pt_pred, d_pred
```

**Pitfalls**
*   The method assumes the ray starts outside the surface [S1, unofficial]. If the first sample point is inside ($val[..., 0] \le 0$), the ray is ignored for intersection finding, and depth is set to 0 [S1, unofficial].
*   The sign change detection relies on adjacent samples [S1, unofficial]. If the surface is very thin and sampled sparsely, sign changes might be missed [S1, unofficial]. The cost matrix approach finds the *first* sign change by weighting indices [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:** Handles implicit surfaces defined by neural networks outputting logits [S1, unofficial]. The cost-matrix approach allows vectorized sign-change detection and finds the first sign change by weighting indices [S1, unofficial].
*   **Limitations:** Relies on the coarse grid to find the initial bracket [S1, unofficial]. If the surface is very thin or the grid is too sparse, sign changes may be missed [S1, unofficial]. Assumes the ray starts outside the surface [S1, unofficial].
*   **When to use:** When rendering neural implicit surfaces where the output is logits rather than signed distances, and the surface is expected to be entered from outside [S1, unofficial].
*   **When not to use:** When the ray origin is inside the surface, or when the surface is extremely thin relative to the coarse step size [S1, unofficial].

## Background
L-Tracing was introduced in the context of neural implicit surface rendering, specifically for methods that use neural networks to represent surfaces via logits [S1, unofficial]. The method is part of the L-Tracing framework, which aims to efficiently trace rays through these implicit representations [S1, unofficial]. The approach leverages the properties of neural network outputs (logits) and uses a combination of coarse sampling and secant refinement to locate intersections [S1, unofficial].

## Sources
[S1] ziyc/L-Tracing, https://github.com/ziyc/L-Tracing, fetched 2026-10-26 (unofficial)
