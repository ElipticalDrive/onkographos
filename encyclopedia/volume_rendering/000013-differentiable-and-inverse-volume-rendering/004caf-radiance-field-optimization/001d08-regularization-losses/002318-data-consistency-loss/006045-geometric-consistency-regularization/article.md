# Geometric Consistency Regularization

Also called: Consistency-aware Fine-tuning Scheme

## Overview
Geometric Consistency Regularization enforces multi-view geometric constraints during radiance-field optimization to resolve ambiguities in sparse-view reconstruction [S1, S2]. It distinguishes itself from sibling losses by filtering candidate correspondences based on geometric agreement, which eliminates distorted geometries and artifacts common in unconstrained optimization [S1, S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Reference and target views with known camera poses, a current radiance field or Gaussian splatting model, and candidate 2D correspondences between views [S2].
*   **Outputs:** A combined geometric and photometric loss term added to the training objective [S2].

**Data Structures:**
*   **Correspondences:** A set of 2D pixel coordinates $(u, v)$ in reference and target views, mapped to 3D points via depth sampling or ray intersection [G].
*   **Threshold:** A scalar parameter $\tau_{ray}$ defining the maximum allowable geometric deviation for a correspondence to be retained [S2].

**Steps:**
1.  Compute the geometric consistency error for each candidate correspondence, typically measured as the reprojection distance between the projected 3D point and the target pixel [G].
2.  Filter correspondences by comparing the error against $\tau_{ray}$; correspondences satisfying the geometric consistency constraint are retained for regularization [S2].
3.  Compute the geometric consistency loss over the filtered correspondences [S2].
4.  In image regions lacking valid correspondences, sample random rays and apply standard photometric supervision to ensure full image coverage [S2].

**Formulas:**
*   Reprojection error: $E_{\text{reproj}} = \sqrt{(u_{\text{ref}} - u_{\text{proj}})^2 + (v_{\text{ref}} - v_{\text{proj}})^2}$ [G].
*   Geometric consistency loss: $\mathcal{L}_{\text{geo}} = \frac{1}{N_{\text{valid}}} \sum_{i=1}^{N_{\text{valid}}} \| \mathbf{I}_{\text{ref}}(\mathbf{p}_i) - \mathbf{I}_{\text{tgt}}(\mathbf{p}_i) \|^2$ [S2].
*   Total regularization loss: $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{geo}} + \mathcal{L}_{\text{photometric}}$ [S2].

**Parameters:**
*   $\tau_{ray}$: Geometry regularization threshold that balances matching accuracy against geometric detail preservation [S2].
    *   LLFF dataset: $\tau_{ray} = 0.15$ [S2].
    *   DTU dataset: $\tau_{ray} = 0.0017$ [S2].
*   $n_t, n_{ref}$: Number of target and reference rays sampled per iteration for photometric backup in unmatched regions [S2].
    *   Typical value: 50 [S2].

**Pitfalls:**
*   Higher $\tau_{ray}$ values introduce inaccurate correspondences, while lower values produce less detailed geometry descriptions [S2]. Both extremes negatively impact PSNR [S2].
*   Sparse correspondences may leave regions unsupervised without hybrid photometric backup [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def normalize(v):
    mag = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    return (v[0]/mag, v[1]/mag, v[2]/mag)

def sample_random_pixel(width, height):
    return (random.uniform(0, width), random.uniform(0, height))

def compute_geometric_consistency_loss(
    ref_camera, tgt_camera, model, correspondences, tau_ray, n_backup=50
):
    valid_correspondences = []
    for ref_uv, tgt_uv in correspondences:
        ref_ray_origin = ref_camera.origin
        ref_ray_dir = normalize(ref_camera.unproject(ref_uv))
        ref_depth = model.sample_depth(ref_ray_origin, ref_ray_dir)
        ref_point_3d = (
            ref_ray_origin[0] + ref_depth * ref_ray_dir[0],
            ref_ray_origin[1] + ref_depth * ref_ray_dir[1],
            ref_ray_origin[2] + ref_depth * ref_ray_dir[2]
        )
        tgt_uv_proj = tgt_camera.project(ref_point_3d)
        error = math.sqrt((ref_uv[0] - tgt_uv_proj[0])**2 + (ref_uv[1] - tgt_uv_proj[1])**2)
        if error < tau_ray:
            valid_correspondences.append((ref_uv, tgt_uv))
            
    loss = 0.0
    count = 0
    for ref_uv, tgt_uv in valid_correspondences:
        ref_rendered = model.render(ref_camera, ref_uv)
        tgt_rendered = model.render(tgt_camera, tgt_uv)
        loss += (ref_rendered - tgt_rendered)**2
        count += 1
        
    for _ in range(n_backup):
        backup_uv = sample_random_pixel(ref_camera.width, ref_camera.height)
        ref_rendered = model.render(ref_camera, backup_uv)
        tgt_rendered = model.render(tgt_camera, backup_uv)
        loss += (ref_rendered - tgt_rendered)**2
        count += 1
        
    return loss / count if count > 0 else 0.0
```

## Subtopics

### Geometry Regularization Threshold
A threshold parameter $\tau_{ray}$ for the geometry regularization module that filters correspondences based on geometric consistency [S2]. It balances matching accuracy against geometric detail preservation [S2].
*   **Parameter:** LLFF dataset: $\tau_{ray} = 0.15$ [S2]. DTU dataset: $\tau_{ray} = 0.0017$ [S2].
*   **Pitfall:** Higher $\tau_{ray}$ values introduce inaccurate correspondences, while lower values produce less detailed geometry descriptions [S2]. Both extremes negatively impact PSNR [S2].
*   **Performance:** LLFF ablation ($\tau_{ray}$ 0.05 to 0.35, step 0.05): Optimal PSNR 20.33 at 0.15 [S2]. SSIM and LPIPS remain stable [S2]. DTU ablation ($\tau_{ray}$ 0.0005 to 0.002, step ~0.0002): Optimal PSNR 18.71 at 0.0017 [S2].

## Operating characteristics
*   **Time Complexity:** Adds overhead for geometric verification per iteration [S2]. The method requires 44k training iterations on DTU with 3 input views and 70k iterations on LLFF [S2].
*   **Memory Complexity:** Requires storing correspondence lists and intermediate 3D points [G].
*   **Performance:** On the DTU dataset, adding the consistency-aware scheme reduces Chamfer distance from 1.28 (Pixel+Patch blending) to 1.21 [S1].
*   **Strengths:** Produces noticeably cleaner results and eliminates distorted geometries compared to schemes without it [S1]. Per-scene optimization with learned priors converges faster and avoids sub-optimal solutions caused by radiance ambiguity [S1].
*   **Limitations:** Relies heavily on the quality of initial feature matching [S2]. Sparse correspondences may leave regions unsupervised without hybrid photometric backup [S2].

## Background
The technique was introduced in SGCNeRF for few-shot neural rendering via sparse geometric consistency guidance [S2], and later adapted in SparseNeuS as a consistency-aware fine-tuning scheme for generalizable neural surface reconstruction [S1].

## Sources
[S1] SparseNeuS: Fast Generalizable Neural Surface Reconstruction from Sparse Views, https://doi.org/10.1007/978-3-031-19824-3_13, fetched 2026-10-26
[S2] SGCNeRF: Few-Shot Neural Rendering via Sparse Geometric Consistency Guidance, https://doi.org/10.1109/tcsvt.2025.3610950, fetched 2026-10-30
