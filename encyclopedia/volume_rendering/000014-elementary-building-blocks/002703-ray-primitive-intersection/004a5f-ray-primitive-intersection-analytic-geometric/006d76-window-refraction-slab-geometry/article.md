# Window Refraction (Slab Geometry)
Also called: Slab Refraction, Parallel-Sided Window Refraction

## Overview
This method models the propagation of light rays through a parallel-sided glass slab, calculating refraction at the first interface, linear propagation through the medium, and refraction at the second interface [S1, unofficial]. It distinguishes itself from single-surface refraction by explicitly handling the spatial displacement and angular change caused by traversing a finite thickness of material with a different refractive index [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs**: Incident rays defined by origin $\mathbf{o}$ and direction $\mathbf{d}$ (normalized); slab geometry defined by two parallel interfaces; refractive indices $n_{ext}$ (external) and $n_{glass}$ (internal) [S1, unofficial].
*   **Outputs**: Refracted rays with updated origins (exit points), updated directions, and transmission-modulated luminosities [S1, unofficial].

**Data Structures**
Rays are represented as batched tensors:
*   `origins`: $(N, 3)$ tensor of 3D coordinates.
*   `directions`: $(N, 3)$ tensor of normalized direction vectors.
*   `luminosities`: $(N,)$ tensor of intensity values.
*   `meta`: Additional per-ray metadata [S1, unofficial].

**Parameters**
*   $n_{ext}$: Refractive index of the external medium.
*   $n_{glass}$: Refractive index of the slab material.
*   $\mu = n_{glass} / n_{ext}$: Relative refractive index ratio [S1, unofficial].

**Steps**
1.  **Interface Intersection**: Calculate intersection parameters $t_{left}$ and $t_{right}$ for the ray with the left and right slab interfaces [S1, unofficial].
2.  **Entry Point Selection**: Select $t = t_{right}$ if $t_{right} < t_{left}$, otherwise $t = t_{left}$ [S1, unofficial]. Replace infinite values with NaN to mark invalid intersections [S1, unofficial].
3.  **Masking**: Create a boolean mask `mask = ~isnan(t)` identifying rays that intersect the first interface [S1, unofficial]. If no rays intersect, return early [S1, unofficial].
4.  **Internal Ray Construction**: Compute the entry points and the surface normal $\mathbf{n}$ at the entry interface for valid rays [S1, unofficial].
5.  **First Refraction**: Compute the refracted direction $\mathbf{d}_{glass}$ inside the slab using the vector form of Snell's law [S1, unofficial]:
    $$ c = \mathbf{n} \cdot \mathbf{d} $$
    $$ \text{tmp} = 1 - \mu^2 (1 - c^2) $$
    $$ \mathbf{d}_{glass} = \sqrt{\text{tmp}} \, \mathbf{n} + \mu (\mathbf{d} - c \, \mathbf{n}) $$
6.  **Exit Intersection**: Calculate the intersection parameter $t_{exit}$ for the internal ray (origin $\mathbf{p}_{entry}$, direction $\mathbf{d}_{glass}$) with the second interface [S1, unofficial].
7.  **Validity Update**: Update the entry times: where $t_{exit}$ is not NaN, set $t_{entry} = t_{exit}$; where $t_{exit}$ is NaN, retain $t_{entry}$ (rays lost inside the slab) [S1, unofficial].
8.  **Output Assembly**: Filter all ray attributes by the valid exit mask. Return new rays with refracted origin $\mathbf{p}_{exit} = \mathbf{p}_{entry} + t_{exit} \mathbf{d}_{glass}$, direction $\mathbf{d}_{glass}$, updated luminosities $L_{out} = L_{in} \times T$, and a boolean mask of all True [S1, unofficial].

**Formulas**
*   Relative index: $\mu = n_{glass} / n_{ext}$ [S1, unofficial].
*   Cosine of incidence: $c = \mathbf{n} \cdot \mathbf{d}$ [S1, unofficial].
*   Snell's discriminant: $\text{tmp} = 1 - \mu^2 (1 - c^2)$ [S1, unofficial].
*   Refracted direction: $\mathbf{d}_{glass} = \sqrt{\text{tmp}} \, \mathbf{n} + \mu (\mathbf{d} - c \, \mathbf{n})$ [S1, unofficial].
*   Transmission coefficient: $T = \text{fresnel\_coeff}(\arccos(c), n_{glass}, n_{ext})$ [S1, unofficial].
*   Exit point: $\mathbf{p}_{exit} = \mathbf{p}_{entry} + t_{exit} \mathbf{d}_{glass}$ [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import math

def intersect_plane(origins, directions, plane_point, plane_normal):
    """Computes intersection parameter t for rays with a plane. Returns NaN if parallel or behind."""
    denom = torch.sum(directions * plane_normal, dim=1)
    # Avoid division by zero for parallel rays
    denom_safe = torch.where(torch.abs(denom) > 1e-8, denom, torch.ones_like(denom))
    t = torch.sum((plane_point - origins) * plane_normal, dim=1) / denom_safe
    # Mark rays behind the plane or parallel as NaN
    t = torch.where((t < 0) | (torch.abs(denom) < 1e-8), float('nan'), t)
    return t

def fresnel_coeff(theta_i, n1, n2):
    """Standard Fresnel transmission coefficient for unpolarized light [G]."""
    sin_theta_t = (n1 / n2) * torch.sin(theta_i)
    cos_theta_t = torch.sqrt(torch.clamp(1.0 - sin_theta_t ** 2, min=0.0))
    cos_theta_i = torch.cos(theta_i)
    
    num_s = n1 * cos_theta_i - n2 * cos_theta_t
    den_s = n1 * cos_theta_i + n2 * cos_theta_t
    T_s = 1.0 - (num_s / den_s) ** 2
    
    num_p = n1 * cos_theta_t - n2 * cos_theta_i
    den_p = n1 * cos_theta_t + n2 * cos_theta_i
    T_p = 1.0 - (num_p / den_p) ** 2
    
    return 0.5 * (T_s + T_p)

def window_refraction_slab(origins, directions, luminosities, n_ext, n_glass, 
                           left_plane_point, left_plane_normal, right_plane_point, right_plane_normal):
    """
    Models refraction through a parallel-sided slab.
    """
    # 1. Calculate intersection times with left and right interfaces
    t_left = intersect_plane(origins, directions, left_plane_point, left_plane_normal)
    t_right = intersect_plane(origins, directions, right_plane_point, right_plane_normal)
    
    # 2. Select minimum t; set inf to NaN
    t_entry = torch.where(t_right < t_left, t_right, t_left)
    t_entry = torch.where(torch.isinf(t_entry), float('nan'), t_entry)
    
    # 3. Filter rays that intersect the first interface
    mask = ~torch.isnan(t_entry)
    if not mask.any():
        return origins, directions, luminosities, mask
    
    # 4. Compute rays inside the window (entry points and normal)
    entry_points = origins[mask] + t_entry[mask].unsqueeze(1) * directions[mask]
    window_normal = left_plane_normal  # Parallel slab, normal is constant
    
    # 5. Calculate intersection with second interface
    t_exit = intersect_plane(entry_points, directions[mask], right_plane_point, right_plane_normal)
    
    # 6. Update t1: where t2 is not NaN, t1[mask] = t2; where t2 is NaN, t1[mask] remains t1[mask]
    valid_exit = ~torch.isnan(t_exit)
    final_mask = mask & valid_exit
    
    # 7. Compute refracted properties for valid rays
    v_dirs = directions[mask]
    v_normals = window_normal.unsqueeze(0).expand(v_dirs.shape[0], -1)
    
    mu = n_glass / n_ext
    c = torch.sum(v_normals * v_dirs, dim=1)
    tmp = 1.0 - (mu ** 2) * (1.0 - (c ** 2))
    
    # Handle total internal reflection (tmp < 0) by masking out
    valid_refraction = tmp >= 0
    final_mask = final_mask & valid_refraction
    
    d_glass = torch.sqrt(tmp.unsqueeze(1)) * v_normals + mu * (v_dirs - c.unsqueeze(1) * v_normals)
    
    # 8. Output Assembly
    # origin_refracted_rays = origins + t.unsqueeze(1) * directions (origins here = entry_points, t = t_exit)
    p_exit = entry_points + t_exit.unsqueeze(1) * d_glass
    
    theta_i = torch.acos(torch.clamp(c, -1.0, 1.0))
    trans_coeff = fresnel_coeff(theta_i, n_glass, n_ext)
    
    new_luminosities = luminosities[mask] * trans_coeff
    
    # Filter by final valid mask
    return (p_exit[valid_refraction], d_glass[valid_refraction], 
            new_luminosities[valid_refraction], final_mask)
```

**Edge Cases and Pitfalls**
*   **Total Internal Reflection**: If $\text{tmp} < 0$, the ray does not refract into the slab or exits via reflection; the implementation discards these rays [G].
*   **Parallel Rays**: Rays parallel to the interface yield zero denominator in plane intersection; handled by masking as NaN [G].
*   **Precision**: Clamping $\arccos$ input to $[-1, 1]$ prevents domain errors from floating-point drift [G].

## Operating characteristics
Not given in the sources.

## Background
This method is implemented in the `gradoptics` library, part of the MAGIS (Matter-gravity Interferometer with Atomic Sensing) project infrastructure, used for simulating optical systems in precision measurement experiments [S1, unofficial].

## Sources
[S1] magis-slac/gradoptics, https://github.com/magis-slac/gradoptics, fetched 2026-10-27 (unofficial)
