# Differentiable Ray Casting with Secant Method

Also called: RayCasting module

## Overview
This method finds the intersection depth $d$ where a neural Signed Distance Field (SDF) decoder outputs zero for a given ray, returning the depth $\hat{d}$, position $\hat{p}$, and a validity mask [S1, unofficial]. It differs from standard DVR by decoupling surface intersection from volume accumulation, using a coarse grid search followed by a secant root-finding iteration to locate the zero-crossing [S1, unofficial]. It builds on [Logit-based Root Finding (L-Tracing)](18793-logit-based-root-finding-l-tracing.md) by replacing the logit-based refinement with direct SDF evaluation and secant iteration [S1, unofficial].

## How it works
**Inputs:** Camera origin $cam\_o$ (shape: $(batch\_size, 3)$), ray direction $dir$ (shape: $(batch\_size, num\_pixels, 3)$), neural SDF decoder, number of sampling steps $N$, number of secant iterations $n_{sec}$, depth range for invalid pixels $[d_{min}, d_{max}]$, and max decoder batch size $B_{chunk}$ [S1, unofficial].
**Outputs:** Predicted depth $\hat{d}$ (shape: $(batch\_size, num\_pixels)$), predicted position $\hat{p}$ (shape: $(batch\_size, num\_pixels, 3)$), and validity mask (shape: $(batch\_size, num\_pixels)$) [S1, unofficial].

**Data Structures:**
*   $\hat{d}$: Tensor initialized to zeros [S1, unofficial].
*   $\hat{p}$: Tensor initialized to zeros [S1, unofficial].
*   $d\_steps$: Tensor of shape $(batch\_size, num\_pixels, N)$ storing sampled depths [S1, unofficial].
*   $out$: Tensor of shape $(batch\_size, num\_pixels, N)$ storing SDF values [S1, unofficial].
*   $mask$: Boolean tensor of shape $(batch\_size, num\_pixels)$ indicating valid intersections [S1, unofficial].

**Steps:**
1.  **Initialize:** Set $\hat{d} = \mathbf{0}$ and $\hat{p} = \mathbf{0}$ on the target device [S1, unofficial].
2.  **Ray-Cube Intersection:** Compute intersection of rays with the viewing frustum/cube to get start/end depths $d\_intersects$ (shape: $(batch\_size, num\_pixels, 2)$) and validity mask $mask\_p\_valid$ (shape: $(batch\_size, num\_pixels)$) [S1, unofficial].
3.  **Construct Depth Samples (Valid Pixels):**
    *   Calculate step size: $ds = d\_intersects[:, :, 1] - d\_intersects[:, :, 0]$ [S1, unofficial].
    *   Calculate start: $s0 = d\_intersects[:, :, 0]$ [S1, unofficial].
    *   Generate linearly spaced indices $j \in [0, 1]$ of length $N$ [S1, unofficial].
    *   Compute valid depths: $d\_cube = j \cdot ds + s0$ [S1, unofficial].
4.  **Construct Depth Samples (Invalid Pixels):**
    *   Generate $d\_steps_{invalid}$ linearly spaced from $d_{min}$ to $d_{max}$ of length $N$ [S1, unofficial].
    *   Initialize $d\_steps$ with $d\_steps_{invalid}$ [S1, unofficial].
    *   Update $d\_steps$ with $d\_cube$ where $mask\_p\_valid$ is true [S1, unofficial].
5.  **Compute 3D Points:**
    *   $points = cam\_o + d\_steps \cdot dir$ (broadcasted) [S1, unofficial].
    *   Reshape $points$ to $(batch\_size \cdot num\_pixels, N, 3)$ for batched decoding [S1, unofficial].
6.  **Decode SDF Values:**
    *   Split points into chunks of size $B_{chunk}$ [S1, unofficial].
    *   Pass through decoder to get logits/values [S1, unofficial].
    *   Concatenate and reshape to $out$ (shape: $(batch\_size, num\_pixels, N)$) [S1, unofficial].
7.  **Detect Sign Changes:**
    *   Compute sign changes: $diff = \text{torch.cat}([\text{torch.diff}(\text{torch.sign}(out), \text{dim}=-1), \text{torch.full}((..., 1), 2)], \text{dim}=-1)$ [S1, unofficial].
    *   Find index of first sign change: $idx = \text{argmax}(diff, \text{dim}=-1)$ [S1, unofficial].
    *   Check if first point is outside: $first\_outside = out[:, :, 0] < 0$ [S1, unofficial].
    *   Set $mask = (idx < N - 1) \land first\_outside$ [S1, unofficial].
8.  **Handle No Intersections:** If $\sum mask == 0$, set $\hat{d} = \infty$ and return [S1, unofficial].
9.  **Extract Bracketing Points:**
    *   $x1 = d\_steps[mask]$, $f1 = out[mask]$ at index $idx$ [S1, unofficial].
    *   $x2 = d\_steps[mask]$, $f2 = out[mask]$ at index $idx + 1$ (clamped to $N-1$) [S1, unofficial].
10. **Secant Refinement:** Call `secant(x1, f1, x2, f2, n_sec, cam_o[mask], dir[mask], decoder)` to find refined depth $\hat{d}_{mask}$ [S1, unofficial].
11. **Compute Final Output:**
    *   $\hat{p}[mask] = cam\_o[mask] + \hat{d}_{mask}.unsqueeze(-1) \cdot dir[mask]$ [S1, unofficial].
    *   $\hat{d}[mask] = \hat{d}_{mask}$ [S1, unofficial].
    *   Set invalid $\hat{d}$ to $\infty$ [S1, unofficial].

**Secant Iteration Details:**
Given brackets $(x1, f1)$ and $(x2, f2)$:
1.  Initialize $x\_n = \frac{x1 \cdot f2 - x2 \cdot f1}{f2 - f1}$ [S1, unofficial].
2.  For $k = 1$ to $n_{sec}$:
    *   $p\_n = cam\_o + x\_n \cdot dir$ [S1, unofficial].
    *   $f\_n = \text{decoder}(p\_n)$ [S1, unofficial].
    *   If $f\_n < 0$: $x1 = x\_n, f1 = f\_n$ [S1, unofficial].
    *   Else: $x2 = x\_n, f2 = f\_n$ [S1, unofficial].
    *   Update $x\_n = \frac{x1 \cdot f2 - x2 \cdot f1}{f2 - f1}$ [S1, unofficial].
3.  Return final $x\_n$ as $\hat{d}_{mask}$ [S1, unofficial].

**Backward Pass:**
1.  Retrieve saved tensors $\hat{p}$, weights $w$ (from forward pass), and $mask$ [S1, unofficial].
2.  If $\sum mask == 0$, return `None` gradients [S1, unofficial].
3.  Enable grad on $\hat{p}$. Compute $f\_p = \text{decoder}(\hat{p})$ [S1, unofficial].
4.  Compute gradient w.r.t position: $df\_dp = \text{autograd.grad}(f\_p.sum(), \hat{p})$ [S1, unofficial].
5.  Compute dot product with weights: $df\_dp\_dot\_w = (df\_dp \cdot w).sum(-1)$ [S1, unofficial].
6.  Clamp zero gradients to prevent division by zero: if $|df\_dp\_dot\_w| < 1e-3$, set $df\_dp\_dot\_w = \text{sign}(df\_dp\_dot\_w) \cdot 1e-3$ [S1, unofficial].
7.  Compute gradient w.r.t depth: $\mu = - \frac{grad\_output}{df\_dp\_dot\_w}$ [S1, unofficial].
8.  Zero out $\mu$ where $mask$ is 0 [S1, unofficial].
9.  Compute gradients w.r.t decoder parameters: $mu\_df\_d\_theta = \text{autograd.grad}(f\_p, \text{decoder.parameters()}, grad\_outputs=\mu)$ [S1, unofficial].
10. Return tuple of `None` for ray inputs and $mu\_df\_d\_theta$ for decoder parameters [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
from torch import autograd

def intersect_with_cube(cam_o, dir):
    """Compute ray-cube intersection. Returns start/end depths and valid mask."""
    # Standard slab method for ray-aabb intersection.
    # Assumes cube centered at origin with extent 1.0 along each axis.
    # Returns d_intersects (B, P, 2) and mask_p_valid (B, P)
    tmin = (torch.tensor(-0.5, device=cam_o.device) - cam_o.unsqueeze(1)) / dir.unsqueeze(1)
    tmax = (torch.tensor(0.5, device=cam_o.device) - cam_o.unsqueeze(1)) / dir.unsqueeze(1)
    t1 = torch.min(tmin, tmax)
    t2 = torch.max(tmin, tmax)
    tn = torch.max(t1, dim=-1).values
    tf = torch.min(t2, dim=-1).values
    mask_p_valid = tn < tf
    d_intersects = torch.stack([tn, tf], dim=-1)
    d_intersects[~mask_p_valid] = 0.0
    return d_intersects, mask_p_valid

def secant_refinement(x1, f1, x2, f2, n_sec, cam_o, dir, decoder):
    """Secant method refinement for SDF zero-crossing."""
    x_n = (x1 * f2 - x2 * f1) / (f2 - f1)
    for _ in range(n_sec):
        p_n = cam_o + x_n.unsqueeze(-1) * dir
        f_n = decoder(p_n)
        if f_n.dim() > 1:
            f_n = f_n.squeeze(-1)
        mask_inside = f_n < 0
        mask_outside = ~mask_inside
        x1[mask_inside] = x_n[mask_inside]
        f1[mask_inside] = f_n[mask_inside]
        x2[mask_outside] = x_n[mask_outside]
        f2[mask_outside] = f_n[mask_outside]
        denom = f2 - f1
        # Guard against division by zero
        denom = torch.where(denom.abs() < 1e-8, torch.sign(denom) * 1e-8, denom)
        x_n = (x1 * f2 - x2 * f1) / denom
    return x_n

def diff_ray_casting(cam_o, dir, decoder, N=128, n_sec=8, d_min=0.0, d_max=1400.0, B_chunk=5700000):
    """Differentiable ray casting using secant method for SDF zero-crossing."""
    batch_size, num_pixels, _ = dir.shape
    device = cam_o.device
    
    # 1. Initialize outputs
    d_hat = torch.zeros(batch_size, num_pixels, device=device)
    p_hat = torch.zeros(batch_size, num_pixels, 3, device=device)
    
    # 2. Ray-Cube Intersection
    d_intersects, mask_p_valid = intersect_with_cube(cam_o, dir)
    
    # 3. Construct depth samples for valid pixels
    ds = d_intersects[:, :, 1] - d_intersects[:, :, 0]
    s0 = d_intersects[:, :, 0]
    j = torch.linspace(0, 1, N, device=device).unsqueeze(0).unsqueeze(0)
    d_cube = j * ds.unsqueeze(-1) + s0.unsqueeze(-1)
    
    # 4. Construct depth samples for invalid pixels
    d_steps_invalid = torch.linspace(d_min, d_max, N, device=device).unsqueeze(0).unsqueeze(0)
    d_steps = d_steps_invalid.expand(batch_size, num_pixels, N).clone()
    d_steps[mask_p_valid] = d_cube[mask_p_valid]
    
    # 5. Compute 3D points
    points = cam_o.unsqueeze(1).unsqueeze(2) + d_steps.unsqueeze(-1) * dir.unsqueeze(2)
    points_flat = points.reshape(-1, 3)
    
    # 6. Decode SDF values
    out_list = []
    for i in range(0, points_flat.shape[0], B_chunk):
        chunk = points_flat[i:i+B_chunk]
        val = decoder(chunk)
        if val.dim() == 2:
            val = val.squeeze(-1)
        out_list.append(val)
    out_flat = torch.cat(out_list, dim=0)
    out = out_flat.reshape(batch_size, num_pixels, N)
    
    # 7. Detect sign changes
    signs = torch.sign(out)
    diff = torch.cat([torch.diff(signs, dim=-1), torch.full((batch_size, num_pixels, 1), 2.0, device=device)], dim=-1)
    idx = torch.argmax(diff, dim=-1)
    first_outside = out[:, :, 0] < 0
    mask = (idx < N - 1) & first_outside
    
    # 8. Handle no intersections
    if mask.sum() == 0:
        d_hat = torch.full_like(d_hat, float('inf'))
        return d_hat, p_hat, mask
    
    # 9. Extract bracketing points
    mask_flat = mask.reshape(-1)
    cam_o_valid = cam_o[mask_flat]
    dir_valid = dir.reshape(-1, 3)[mask_flat]
    
    d_steps_2d = d_steps.reshape(batch_size * num_pixels, N)
    out_2d = out.reshape(batch_size * num_pixels, N)
    idx_1d = idx.reshape(-1)
    
    x1 = torch.gather(d_steps_2d, 1, idx_1d.unsqueeze(1)).squeeze(1)
    x2 = torch.gather(d_steps_2d, 1, (idx_1d + 1).clamp(max=N-1).unsqueeze(1)).squeeze(1)
    f1 = torch.gather(out_2d, 1, idx_1d.unsqueeze(1)).squeeze(1)
    f2 = torch.gather(out_2d, 1, (idx_1d + 1).clamp(max=N-1).unsqueeze(1)).squeeze(1)
    
    # 10. Secant Refinement
    d_hat_mask = secant_refinement(x1[mask_flat], f1[mask_flat], x2[mask_flat], f2[mask_flat], 
                                   n_sec, cam_o_valid, dir_valid, decoder)
    
    # 11. Compute final output
    p_hat_flat = p_hat.reshape(-1, 3)
    p_hat_flat[mask_flat] = cam_o_valid + d_hat_mask.unsqueeze(-1) * dir_valid
    d_hat_flat = d_hat.reshape(-1)
    d_hat_flat[mask_flat] = d_hat_mask
    
    d_hat = d_hat_flat.reshape(batch_size, num_pixels)
    p_hat = p_hat_flat.reshape(batch_size, num_pixels, 3)
    
    return d_hat, p_hat, mask

class DiffRayCastingFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, cam_o, dir, decoder, N, n_sec, d_min, d_max, B_chunk, w):
        d_hat, p_hat, mask = diff_ray_casting(cam_o, dir, decoder, N, n_sec, d_min, d_max, B_chunk)
        ctx.save_for_backward(p_hat, w, mask)
        return d_hat, p_hat, mask

    @staticmethod
    def backward(ctx, grad_output):
        p_hat, w, mask = ctx.saved_tensors
        
        if mask.sum() == 0:
            return None, None, None, None, None, None, None, None, None
        
        p_hat.requires_grad_(True)
        f_p = decoder(p_hat)
        if f_p.dim() > 1:
            f_p = f_p.squeeze(-1)
            
        df_dp = autograd.grad(f_p.sum(), p_hat, create_graph=True)[0]
        df_dp_dot_w = (df_dp * w).sum(-1)
        
        # Clamp zero gradients to prevent division by zero
        sign = torch.sign(df_dp_dot_w)
        df_dp_dot_w = torch.where(df_dp_dot_w.abs() < 1e-3, sign * 1e-3, df_dp_dot_w)
        
        mu = -(grad_output / df_dp_dot_w)
        mu = mu * mask.float()
        
        mu_df_d_theta = autograd.grad(f_p, decoder.parameters(), grad_outputs=mu, retain_graph=True)
        
        return None, None, None, None, None, None, None, None, mu_df_d_theta
```

**Parameters:**
*   `num_secant_steps` ($n_{sec}$): Number of secant iterations. Default: 8 [S1, unofficial].
*   `depth_range`: Range for invalid pixels. Default: $[0., 1400.]$ [S1, unofficial].
*   `decode_in_once`: Max batch size for decoder inference. Default: 5,700,000 [S1, unofficial].
*   `steps_schedule`: Training schedule for increasing sampling steps. Default: $[50000, 100000, 250000]$ (steps in training) [S1, unofficial].
*   `init_steps`: Initial number of sampling steps. Default: 16 [S1, unofficial].
*   `default_steps`: Default number of sampling steps. Default: 128 [S1, unofficial].

**Pitfalls:**
*   If no sign changes are detected, the method returns infinity for depths [S1, unofficial].
*   Gradients of the dot product are clamped to a minimum absolute value of $1e-3$ to prevent division by zero or vanishing gradients [S1, unofficial].

## Operating characteristics
**Time Complexity:** Not given in the sources.
**Memory Complexity:** Not given in the sources.
**Performance:** Not given in the sources.
**Strengths:** Not given in the sources.
**Limitations:** Not given in the sources.
**When to use:** Not given in the sources.
**When not to use:** Not given in the sources.

## Background
Originated in the context of differentiable volume rendering and neural surface reconstruction [S1, unofficial]. The method is part of a pipeline for generating meshes from neural SDFs [S1, unofficial].

## Sources
[S1] HyunHo99/Group17-dvr, https://github.com/HyunHo99/Group17-dvr, fetched 2026-11-02 (unofficial)
