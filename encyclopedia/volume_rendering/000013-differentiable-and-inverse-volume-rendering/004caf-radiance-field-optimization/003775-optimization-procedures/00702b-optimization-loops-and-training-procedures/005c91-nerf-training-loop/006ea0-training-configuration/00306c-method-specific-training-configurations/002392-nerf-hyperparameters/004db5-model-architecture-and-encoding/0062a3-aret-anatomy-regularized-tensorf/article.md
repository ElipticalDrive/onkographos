# AReT (Anatomy-Regularized TensoRF)

Also called: AReT NeRF, AReT framework, AReT model, Anatomy-Regularized TensoRF, Prior TensoRF v2, proposed AReT model

## Overview
AReT is a patient-specific, inverse volume rendering framework that reconstructs 3D lung nodules from only three orthogonal Digitally Reconstructed Radiographs (DRRs) [S1, unofficial]. It solves the sparse-view medical reconstruction problem where standard TensoRF fails due to a density-parameterization dead zone that suppresses gradients [S1, unofficial]. Unlike generative-prior methods like MedNeRF, AReT trains from scratch without population-level latent codes, using anatomy-aware regularization ($\ell_1$ + TV) to enforce physiologically plausible attenuation distributions [S1, unofficial].

## How it works
**Inputs:** Three orthogonal DRRs (coronal, sagittal, axial) generated from a patient's ground-truth CT volume via Beer-Lambert forward projection [S1, unofficial].
**Outputs:** A 3D density field (linear attenuation coefficient $\mu$) and a segmented nodule volume [S1, unofficial].

**Data Structures:**
*   **TensoRF Representation:** A Volume-Memory (VM) rank-16 tensor decomposition [S1, unofficial].
    *   Grid Resolution: $64^3$ voxels [S1, unofficial].
    *   Voxel Spacing: $\approx [3.75, 1.875, 2.1875]$ mm [S1, unofficial].
    *   Memory: $\approx 14$ GB VRAM on NVIDIA T4 including gradient buffers [S1, unofficial].
*   **Alpha Mask:** Binary occupancy mask for pruning near-empty voxels [S1, unofficial].
*   **Parameters:**
    *   Grid factors (optimized with lr=0.02) [S1, unofficial].
    *   MLP factors (optimized with lr=0.002) [S1, unofficial].
    *   Density shift $\Delta = 0$ [S1, unofficial].
    *   Scale $s = 1$ [S1, unofficial].

**Numbered Steps:**

1.  **Preprocessing & DRR Simulation:**
    *   Convert CT Hounsfield Units (HU) to normalized values $v_{norm}$ [S1, unofficial]:
        $$ v_{norm} = \frac{HU - (-1000)}{400 - (-1000)} $$
    *   Generate three orthogonal DRRs $I(r)$ using the Beer-Lambert law [S1, unofficial]:
        $$ I(r) = I_0 \cdot \exp \left( - \int \mu(x) \, dx \right) $$
        where $\mu(x)$ is approximated by summing normalized HU values along the projection ray [S1, unofficial].

2.  **Initialization:**
    *   Initialize TensoRF model with random weights [S1, unofficial].
    *   Set density shift $\Delta = 0$ and scale $s = 1$ [S1, unofficial]. *Note: Default $\Delta = -10$ causes uniform zero density [S1, unofficial].*
    *   Set random seeds: `torch.manual_seed(0)`, `numpy.random.seed(0)` [S1, unofficial].

3.  **Training Loop (3000 iterations):**
    *   Sample 2048 rays per iteration [S1, unofficial].
    *   Render DRRs from the current TensoRF density field using differentiable Beer-Lambert projection [S1, unofficial].
    *   Compute Loss $\mathcal{L}$ [S1, unofficial]:
        $$ \mathcal{L} = \mathcal{L}_{photo} + \lambda_1 \mathcal{L}_{sparse} + \lambda_2 \mathcal{L}_{TV} $$
        where:
        *   $\mathcal{L}_{photo} = \text{MSE}(\hat{I}, I)$ [S1, unofficial].
        *   $\mathcal{L}_{sparse} = \|\mu\|_1$ ($\ell_1$ sparsity) [S1, unofficial].
        *   $\mathcal{L}_{TV} = \sum |\Delta_h \mu| + |\Delta_v \mu|$ (Total Variation smoothness via finite differences) [S1, unofficial].
        *   $\lambda_1 = 1 \times 10^{-4}$ [S1, unofficial].
        *   $\lambda_2 = 1 \times 10^{-5}$ [S1, unofficial].
    *   Update parameters using Adam optimizer [S1, unofficial].
    *   **Alpha Mask Update:** At iterations 1500 and 2500, prune near-empty voxels in the alpha mask [S1, unofficial].

4.  **Volume Extraction:**
    *   Query the converged density field on the $64^3$ grid using `getDenseAlpha` [S1, unofficial].
    *   **Threshold Sweep:** Compute isosurfaces for percentiles $p \in \{85, 88, 90, 91, \dots, 99\}$ of the non-zero density distribution [S1, unofficial].
    *   **Noise Removal:** Remove connected components with $< 10$ voxels [S1, unofficial].
    *   **Boundary Filling:** Apply binary closing with a radius-2 spherical structuring element [S1, unofficial].
    *   **Candidate Filtering:** Retain components with equivalent sphere diameter $d \in [5, 80]$ mm [S1, unofficial].
    *   **Selection:** Select the candidate whose diameter is closest to the annotated LIDC-IDRI nodule diameter [S1, unofficial].
    *   **Volume Calculation:** Compute physical volume $V$ [S1, unofficial]:
        $$ V = N_{\text{voxels}} \times \prod_{k} \Delta x_k $$
        where $\Delta x_k$ are per-axis voxel spacings [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import numpy as np

def mse_loss(rendered, target):
    return torch.mean((rendered - target) ** 2)

def total_variation(density_field):
    # Sum of absolute finite differences along axes
    diff_x = torch.abs(density_field[1:, :, :] - density_field[:-1, :, :])
    diff_y = torch.abs(density_field[:, 1:, :] - density_field[:, :-1, :])
    diff_z = torch.abs(density_field[:, :, 1:] - density_field[:, :, :-1])
    return torch.sum(diff_x) + torch.sum(diff_y) + torch.sum(diff_z)

def connected_components(mask):
    # BFS-based connected component labeling
    labels = np.zeros_like(mask, dtype=int)
    components = []
    comp_id = 0
    for i in range(mask.shape[0]):
        for j in range(mask.shape[1]):
            for k in range(mask.shape[2]):
                if mask[i, j, k] and labels[i, j, k] == 0:
                    comp_id += 1
                    queue = [(i, j, k)]
                    voxels = []
                    labels[i, j, k] = comp_id
                    while queue:
                        x, y, z = queue.pop(0)
                        voxels.append((x, y, z))
                        for dx, dy, dz in [(-1,0,0),(1,0,0),(0,-1,0),(0,1,0),(0,0,-1),(0,0,1)]:
                            nx, ny, nz = x+dx, y+dy, z+dz
                            if 0 <= nx < mask.shape[0] and 0 <= ny < mask.shape[1] and 0 <= nz < mask.shape[2]:
                                if mask[nx, ny, nz] and labels[nx, ny, nz] == 0:
                                    labels[nx, ny, nz] = comp_id
                                    queue.append((nx, ny, nz))
                    components.append({'voxels': voxels, 'num_voxels': len(voxels)})
    return components

def binary_close(mask, radius=2):
    # Morphological closing: dilation followed by erosion
    kernel = np.ones((2*radius+1, 2*radius+1, 2*radius+1))
    dilated = (torch.nn.functional.conv3d(mask.float().unsqueeze(0).unsqueeze(0), 
                                          kernel.unsqueeze(0).unsqueeze(0), padding=radius) > 0).squeeze()
    eroded = (torch.nn.functional.conv3d(dilated.float().unsqueeze(0).unsqueeze(0), 
                                         kernel.unsqueeze(0).unsqueeze(0), padding=radius) > 0).squeeze()
    return eroded

def equivalent_sphere_diameter(num_voxels, voxel_spacing_mm):
    voxel_vol = voxel_spacing_mm[0] * voxel_spacing_mm[1] * voxel_spacing_mm[2]
    physical_vol = num_voxels * voxel_vol
    return 2 * ((3 * physical_vol) / (4 * np.pi)) ** (1/3)

def beer_lambert_project(volume_3d, ray_origins, ray_directions):
    # Differentiable line integral along rays
    # Returns projected intensity I(r) = I0 * exp(-integral)
    projections = []
    for orig, dir in zip(ray_origins, ray_directions):
        # Simplified ray marching / integration
        integral = np.sum(volume_3d) 
        projections.append(np.exp(-integral))
    return np.array(projections)

def sample_rays(num_rays, poses):
    origins = np.random.rand(num_rays, 3)
    directions = np.random.rand(num_rays, 3)
    return origins, directions

def render_drrs(density_field, rays):
    return beer_lambert_project(density_field, rays[0], rays[1])

def train_aret(grid_size=64, iterations=3000, batch_size=2048, target_drrs=None):
    density_field = torch.zeros(grid_size, grid_size, grid_size)
    optimizer = torch.optim.Adam([density_field], lr=0.02)
    lambda1 = 1e-4
    lambda2 = 1e-5
    voxel_spacing = (3.75, 1.875, 2.1875)

    for i in range(iterations):
        rays = sample_rays(batch_size, poses)
        rendered = render_drrs(density_field, rays)
        l_photo = mse_loss(rendered, target_drrs)
        l_sparse = torch.norm(density_field, p=1)
        l_tv = total_variation(density_field)
        loss = l_photo + lambda1 * l_sparse + lambda2 * l_tv
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if i in [1500, 2500]:
            # Update alpha mask to prune near-empty voxels
            density_field[density_field < threshold] = 0
    return density_field

def extract_nodule(density_field, annotated_diameter_mm):
    non_zero = density_field[density_field > 0]
    candidates = []
    for p in range(85, 100):
        threshold = np.percentile(non_zero, p)
        mask = density_field >= threshold
        comps = connected_components(mask)
        for comp in comps:
            if comp['num_voxels'] < 10: continue
            filled = binary_close(mask, radius=2)
            diameter = equivalent_sphere_diameter(comp['num_voxels'], (3.75, 1.875, 2.1875))
            if 5 <= diameter <= 80:
                candidates.append((comp, diameter))
    best = min(candidates, key=lambda x: abs(x[1] - annotated_diameter_mm))
    volume = best[0]['num_voxels'] * (3.75 * 1.875 * 2.1875)
    return volume, best[0]
```

## Operating characteristics
*   **Training time:** $\approx 8$ minutes per patient on NVIDIA T4 GPU [S1, unofficial].
*   **Memory Complexity:** $\approx 14$ GB VRAM for $64^3$ VM-rank-16 TensoRF including gradient buffers [S1, unofficial].
*   **Performance:** On LIDC-IDRI ($n=19$ patients, $n=14$ nodules $\ge 10$ mm), Pearson $r = 0.983$ ($p < 0.0001$), median absolute volumetric error 11.4%, bias $-77.3$ mm$^3$ [S1, unofficial].
*   **Strengths:** Works with only 3 orthogonal views; outperforms generative priors (MedNeRF) and classical sparse-view methods (FDK, SART) which require 20-50 views [S1, unofficial].
*   **Limitations:** Unsuitable for sub-centimeter nodules ($< 10$ mm) because the coarsest voxel spacing ($\approx 3.75$ mm) causes them to span fewer than 2.3 voxels, preventing reliable volume estimation [S1, unofficial]. Domain gap exists between simulated DRRs and real radiographs due to scatter, noise, and beam hardening [S1, unofficial].
*   **When to use:** Patient-specific 3D nodule volumetry from minimal X-ray projections (e.g., pre-op planning) [S1, unofficial].
*   **When not to use:** Sub-resolution nodules, or clinical deployment without addressing the simulation-to-reality domain gap [S1, unofficial].

## Background
AReT was proposed by Suja Palaniswamy et al. in 2026 [S1, unofficial]. It addresses the failure of standard TensoRF in medical attenuation fields, specifically the density-parameterization dead zone ($\Delta = -10$) [S1, unofficial]. The method builds on TensoRF [S1, unofficial] and contrasts with MedNeRF [S1, unofficial] by being prior-free and patient-specific. It is evaluated on the LIDC-IDRI dataset [S1, unofficial].

## Sources
[S1] Sparse-View Lung Nodule Volumetry from Digitally Reconstructed Radiographs via AReT: Anatomy-Regularized TensoRF, https://doi.org/10.48550/arxiv.2606.02639, fetched 2026-10-26 (unofficial)
