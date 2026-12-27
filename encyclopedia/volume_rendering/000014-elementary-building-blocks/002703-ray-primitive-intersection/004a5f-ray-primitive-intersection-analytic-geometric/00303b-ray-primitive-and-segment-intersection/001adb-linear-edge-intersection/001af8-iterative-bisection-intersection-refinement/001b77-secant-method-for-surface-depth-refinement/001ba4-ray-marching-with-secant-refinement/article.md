# Ray Marching with Secant Refinement


## Overview
A procedural method for detecting surface intersections along camera rays by evaluating a neural occupancy decoder at discrete proposal depths, identifying sign changes in the occupancy logits, and refining the intersection depth using the secant method [S1, unofficial]. It differs from its parent [Secant Method for Surface Depth Refinement](996-secant-method-for-surface-depth-refinement.md) by providing the complete sampling, masking, and bracketing logic required to locate the root, rather than just the refinement step itself [G]. It is distinct from [Parabolic Root-Finding with Gradients](8906-parabolic-root-finding-with-gradients.md) by relying on discrete sign-change detection rather than gradient-based curvature estimation, and from [Joint Root-Finding](19730-joint-root-finding.md) by processing rays independently without coupling constraints [G].

## How it works
**Inputs:**
- `ray0`: Origin points, shape $(B, N, 1, 3)$.
- `ray_direction`: Direction vectors, shape $(B, N, 1, 3)$.
- `decoder`: Neural network function $D(p, c)$ returning occupancy logits, where $p$ is position and $c$ is latent code.
- `c`: Latent codes, shape $(B, N, 1, L)$.
- `depth_range`: Tuple $(d_{min}, d_{max})$ defining the search interval.
- `tau`: Probability threshold for occupancy.
- `n_steps_range`: Tuple $(n_{min}, n_{max})$ for sampling the number of proposal points.
- `max_points`: Integer limit for GPU memory management during decoder evaluation.
- `check_cube_intersection`: Boolean flag for unit cube intersection optimization.

**Outputs:**
- `d_pred`: Refined depth values, shape $(B, N, 1, 1)$.
- `pt_pred`: 3D surface points, shape $(B, N, 1, 3)$.
- `mask`: Boolean mask indicating valid detections, shape $(B, N, 1, 1)$.

**Data Structures:**
- `d_proposal`: Linearly spaced depth proposals, shape $(B, N, n_{steps}, 1)$.
- `val`: Occupancy logits minus threshold, shape $(B, N, n_{steps}, 1)$.
- `sign_matrix`: Sign change indicators, shape $(B, N, n_{steps}, 1)$.
- `cost_matrix`: Weighted sign change costs, shape $(B, N, n_{steps}, 1)$.

**Steps:**

1.  **Threshold Conversion:** Convert the probability threshold $\tau$ to a logit threshold $logit\_tau$ using the inverse sigmoid function:
    $$logit\_tau = \log\left(\frac{\tau}{1 - \tau}\right)$$

2.  **Step Sampling:** Sample the number of proposal steps $n_{steps}$ uniformly from the integer range $[n_{steps\_range}[0], n_{steps\_range}[1]]$ [S1, unofficial].

3.  **Proposal Generation:** Create linearly spaced depth proposals $d_{proposal}$ from $depth\_range[0]$ to $depth\_range[1]$ with $n_{steps}$ points, shaped $(B, N, n_{steps}, 1)$ [S1, unofficial].

4.  **Cube Intersection (Optional):** If `check_cube_intersection` is true, compute the intersection of each ray with the unit cube and replace $d_{proposal}$ values that fall inside the cube with the calculated cube-intersection depths [S1, unofficial].

5.  **Point Evaluation:** Compute 3D proposal points:
    $$p_{proposal} = ray0 + ray\_direction \cdot d_{proposal}$$
    Evaluate the decoder at all proposal points in parallel [S1, unofficial]. To manage GPU memory, split the evaluation into chunks of size `max_points` / `batch_size` [S1, unofficial]. Compute the value:
    $$val = decoder(p_{proposal}, c, only\_occupancy=True) - logit\_tau$$
    The result $val$ has shape $(B, N, n_{steps}, 1)$ [S1, unofficial].

6.  **Initial Occupancy Mask:** Create a mask for rays where the first proposal point is not occupied:
    $$mask\_0\_not\_occupied = val[:, :, 0] < 0$$
    This ensures we only look for surfaces entered from empty space [S1, unofficial].

7.  **Sign Change Detection:** Compute the sign change matrix. First, determine the sign of the product of adjacent values:
    $$sign\_matrix[:, :, :-1] = \text{sign}(val[:, :, :-1] \cdot val[:, :, 1:])$$
    Append a column of $1$s to $sign\_matrix$ to maintain shape $(B, N, n_{steps}, 1)$ [S1, unofficial].

8.  **Cost Matrix Calculation:** Compute the cost matrix to prioritize earlier sign changes. Let $w$ be a vector $[n_{steps}, n_{steps}-1, \dots, 1]$ [S1, unofficial].
    $$cost\_matrix = sign\_matrix \cdot w$$
    Here, $\cdot$ denotes element-wise multiplication, and the result is summed or compared to identify the first occurrence [S1, unofficial].

9.  **Index Identification:** Find the first sign change index for each ray:
    $$(values, indices) = \text{argmin}(cost\_matrix)$$
    Identify valid sign changes where the cost is negative (indicating a sign flip):
    $$mask\_sign\_change = values < 0$$
    [S1, unofficial].

10. **Transition Verification:** Identify negative-to-positive transitions to ensure the surface is entered (not exited):
    $$mask\_neg\_to\_pos = val[batch\_indices, point\_indices, indices] < 0$$
    [S1, unofficial].

11. **Final Masking:** Combine all conditions for valid depth detection:
    $$mask = mask\_sign\_change \land mask\_neg\_to\_pos \land mask\_0\_not\_occupied$$
    [S1, unofficial].

12. **Bracket Extraction:** For rays where `mask` is true, extract the bracketing depths and function values:
    - Lower bound: $d_{low} = d_{proposal}[mask]$, $f_{low} = val[indices][mask]$
    - Upper bound: $d_{high} = d_{proposal}[indices + 1][mask]$, $f_{high} = val[indices + 1][mask]$
    Clamp indices to $n_{steps}-1$ if necessary [S1, unofficial].

13. **Refinement:** Apply the [Secant Method for Surface Depth Refinement](996-secant-method-for-surface-depth-refinement.md) on the masked rays using $(d_{low}, f_{low})$ and $(d_{high}, f_{high})$ to obtain $d_{pred}$ [S1, unofficial].

14. **Point Reconstruction:** Compute final 3D points for valid rays:
    $$pt_{pred}[mask] = ray0_{masked} + d_{pred} \cdot ray\_direction_{masked}$$
    [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import math

def ray_marching_secant_refinement(ray0, ray_direction, decoder, c, depth_range, tau, n_steps_range, max_points, check_cube_intersection=False):
    """
    ray0: (B, N, 1, 3)
    ray_direction: (B, N, 1, 3)
    c: (B, N, 1, L)
    depth_range: (d_min, d_max)
    n_steps_range: (n_min, n_max)
    """
    device = ray0.device if isinstance(ray0, torch.Tensor) else torch.device('cpu')
    ray0 = torch.as_tensor(ray0, device=device)
    ray_direction = torch.as_tensor(ray_direction, device=device)
    c = torch.as_tensor(c, device=device)
    
    B, N, _, _ = ray0.shape
    
    # 1. Threshold Conversion
    logit_tau = torch.log(torch.tensor(tau / (1 - tau), device=device))
    
    # 2. Step Sampling
    n_steps = torch.randint(n_steps_range[0], n_steps_range[1] + 1, (1,), device=device).item()
    
    # 3. Proposal Generation
    depths = torch.linspace(depth_range[0], depth_range[1], n_steps, device=device)
    d_proposal = depths.view(1, 1, n_steps, 1).expand(B, N, n_steps, 1)
    
    # 4. Cube Intersection (Optional)
    if check_cube_intersection:
        # Standard ray-AABB intersection for unit cube [0,1]^3 [G]
        t_min = ((torch.tensor([0.0, 0.0, 0.0], device=device) - ray0) / ray_direction).clamp(min=0)
        t_max = ((torch.tensor([1.0, 1.0, 1.0], device=device) - ray0) / ray_direction).clamp(min=0)
        t_enter = torch.max(torch.min(t_min[:, :, 0], t_min[:, :, 1]), t_min[:, :, 2])
        t_exit = torch.min(torch.max(t_max[:, :, 0], t_max[:, :, 1]), t_max[:, :, 2])
        t_cube = torch.where(t_enter < t_exit, t_enter, t_exit)
        d_proposal = torch.where(d_proposal < t_cube.unsqueeze(3), t_cube.unsqueeze(3), d_proposal)
        
    # 5. Point Evaluation
    p_proposal = ray0 + ray_direction * d_proposal
    val = evaluate_decoder_chunks(p_proposal, c, decoder, logit_tau, max_points, B, N, n_steps, device)
    
    # 6. Initial Occupancy Mask
    mask_0_not_occupied = val[:, :, 0, 0] < 0
    
    # 7. Sign Change Detection
    signs = torch.sign(val[:, :, :-1, 0] * val[:, :, 1:, 0])
    ones = torch.ones(B, N, 1, device=device)
    sign_matrix = torch.cat([signs, ones], dim=2)
    
    # 8. Cost Matrix Calculation
    weights = torch.arange(n_steps, 0, -1, device=device).float().view(1, 1, n_steps, 1)
    cost_matrix = sign_matrix * weights
    
    # 9. Index Identification
    values, indices = torch.min(cost_matrix, dim=2, keepdim=True)
    mask_sign_change = values < 0
    
    # 10. Transition Verification
    val_at_idx = torch.gather(val, 2, indices.expand_as(val)).squeeze(2)
    mask_neg_to_pos = val_at_idx < 0
    
    # 11. Final Masking
    mask = mask_sign_change & mask_neg_to_pos & mask_0_not_occupied.unsqueeze(2).unsqueeze(3)
    
    # 12. Bracket Extraction
    d_low = torch.gather(d_proposal, 2, indices.expand_as(d_proposal)).squeeze(2)
    d_high_idx = (indices + 1).clamp(max=n_steps - 1)
    d_high = torch.gather(d_proposal, 2, d_high_idx.expand_as(d_proposal)).squeeze(2)
    f_low = torch.gather(val, 2, indices.expand_as(val)).squeeze(2)
    f_high = torch.gather(val, 2, d_high_idx.expand_as(val)).squeeze(2)
    
    # 13. Refinement
    d_pred = secant_refine(d_low, f_low, d_high, f_high, mask)
    
    # 14. Point Reconstruction
    pt_pred = torch.zeros_like(ray0)
    mask_broadcast = mask.expand_as(ray0)
    d_pred_broadcast = d_pred.unsqueeze(3)
    pt_pred[mask_broadcast] = ray0[mask_broadcast] + ray_direction[mask_broadcast] * d_pred_broadcast[mask_broadcast]
    
    return d_pred, pt_pred, mask

def evaluate_decoder_chunks(p_proposal, c, decoder, logit_tau, max_points, B, N, n_steps, device):
    total = B * N * n_steps
    val = torch.zeros((B, N, n_steps, 1), device=device)
    chunk_size = max_points // B
    if chunk_size <= 0: chunk_size = 1
    
    p_flat = p_proposal.view(-1, 3)
    c_flat = c.view(-1, c.shape[-1])
    
    for i in range(0, total, chunk_size):
        end = min(i + chunk_size, total)
        p_chunk = p_flat[i:end]
        idx = torch.arange(i, end, device=device)
        b_idx = (idx // (N * n_steps)) % B
        p_idx = (idx // n_steps) % N
        c_chunk = c_flat[b_idx * N + p_idx]
        logits = decoder(p_chunk, c_chunk)
        val.view(-1, 1)[i:end] = logits - logit_tau
    return val

def secant_refine(d_low, f_low, d_high, f_high, mask, max_iter=5):
    d = d_high.clone()
    for _ in range(max_iter):
        denom = f_high - f_low
        denom = torch.where(torch.abs(denom) < 1e-8, torch.ones_like(denom) * 1e-8, denom)
        d_new = d_high - f_high * (d_high - d_low) / denom
        d = torch.where(mask.squeeze(2), d_new, d)
    return d.unsqueeze(2)
```

**Parameters:**
- `max_points`: Integer, maximum number of points loaded to GPU memory per batch to prevent OOM. Typical value: 3,500,000 [S1, unofficial].
- `n_steps`: Tuple of integers defining the range for sampling the number of evaluation steps. Typical value: [128, 129] [S1, unofficial].
- `depth_range`: Tuple of floats defining the range of possible depth values. Typical value: [0.0, 2.4] [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Precision:** Floating point errors in `val` calculation may cause false sign changes. Clamping or epsilon checks may be needed [G].
- **Boundaries:** If no sign change is detected, the ray is marked invalid. Rays starting inside the surface (`mask_0_not_occupied` false) are ignored [S1, unofficial].
- **Degenerate Input:** If $f_{high} \approx f_{low}$, the secant method denominator becomes zero. A fallback to bisection or a small epsilon should be implemented [G].

## Subtopics

### [Differentiable Depth Function Forward/Backward Pass](1047-differentiable-depth-function-forward-backward-pass.md)
Implements a custom PyTorch `Autograd.Function` to enable gradient flow from predicted depth values back to neural decoder parameters and latent codes. It differs from standard automatic differentiation by explicitly handling the non-differentiable nature of discrete ray marching steps and secant refinement through an implicit function theorem approach, allowing gradients to bypass the root-finding logic [G].

## Operating characteristics
- **Time Complexity:** $O(B \cdot N \cdot n_{steps})$ for proposal generation and decoder evaluation. Refinement is $O(1)$ per ray after bracketing [G].
- **Memory Complexity:** $O(B \cdot N \cdot n_{steps})$ for storing proposals and values. Managed via `max_points` chunking [S1, unofficial].
- **Measured Performance:** Typical values use $n_{steps} \approx 128$ and `max_points` = 3,500,000 [S1, unofficial].

## Background
Originated in the context of differentiable volumetric rendering for 3D reconstruction, specifically within the `autonomousvision/differentiable_volumetric_rendering` repository [S1, unofficial]. It is part of a pipeline for extracting meshes from occupancy processes using neural decoders [S1, unofficial].

## Sources
[S1] autonomousvision/differentiable_volumetric_rendering, https://github.com/autonomousvision/differentiable_volumetric_rendering, fetched 2026-10-26 (unofficial)
