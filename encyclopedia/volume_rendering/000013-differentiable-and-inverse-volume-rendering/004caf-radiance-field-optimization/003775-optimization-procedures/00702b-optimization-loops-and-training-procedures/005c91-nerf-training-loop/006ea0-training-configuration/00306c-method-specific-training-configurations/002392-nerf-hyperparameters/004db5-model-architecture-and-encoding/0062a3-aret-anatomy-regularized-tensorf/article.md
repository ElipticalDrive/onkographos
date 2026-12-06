# AReT (Anatomy-Regularized TensoRF)
Also called: AReT NeRF, AReT framework, AReT model, Anatomy-Regularized TensoRF, Prior TensoRF v2, proposed AReT model

## Overview
AReT is a patient-specific inverse solver that reconstructs 3D lung nodule volumes from only three orthogonal Digitally Reconstructed Radiographs (DRRs) using a Tensorial Radiance Field (TensoRF) [S1, unofficial]. It solves the sparse-view medical reconstruction problem where standard TensoRF fails due to a density-parameterization dead zone that suppresses gradients [S1, unofficial]. Unlike generative-prior methods like MedNeRF, AReT is prior-free during training, relying instead on a corrected density initialization and anatomy-aware regularization ($\ell_1$ sparsity and Total Variation smoothness) to enforce physiologically plausible attenuation distributions [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Three orthogonal DRRs (coronal, sagittal, axial) generated from a patient's ground-truth CT volume via Beer-Lambert forward projection [S1, unofficial].
*   **Outputs:** A 3D density field representing X-ray attenuation, from which nodule volume is extracted [S1, unofficial].

**Data Structures:**
The scene is represented by a TensoRF model with the following layout [S1, unofficial]:
*   **Grid:** A 3D voxel grid of resolution $64^3$ [S1, unofficial].
*   **Tensor Rank:** VM-rank-16 (Vector-Matrix decomposition with rank 16) [S1, unofficial].
*   **MLP:** A small MLP attached to the grid features to predict density and color (though color is unused for X-ray, the architecture remains) [S1, unofficial].
*   **Memory:** The $64^3$ VM-rank-16 TensoRF requires approximately 14 GB VRAM including gradient buffers on an NVIDIA T4 [S1, unofficial].

**Parameters:**
*   **Density Shift ($\Delta$):** Set to $0$ [S1, unofficial]. (Default TensoRF value is $-10$, which causes failure) [S1, unofficial].
*   **Scale ($s$):** Set to $1$ [S1, unofficial].
*   **Optimizer:** Adam [S1, unofficial].
    *   Learning rate for grid parameters: $0.02$ [S1, unofficial].
    *   Learning rate for MLP: $0.002$ [S1, unofficial].
*   **Batch Size:** 2048 rays per iteration [S1, unofficial].
*   **Iterations:** 3000 total iterations [S1, unofficial].
*   **Regularization Weights:**
    *   $\lambda_1$ ($\ell_1$ sparsity): $1 \times 10^{-4}$ [S1, unofficial].
    *   $\lambda_2$ (TV smoothness): $1 \times 10^{-5}$ [S1, unofficial].
*   **Alpha Mask Updates:** Deterministic updates at iterations 1500 and 2500 to prune near-empty voxels [S1, unofficial].
*   **Random Seeds:** `torch.manual_seed(0)` and `numpy.random.seed(0)` set at the start of each patient experiment [S1, unofficial].

**Numbered Steps:**

1.  **CT Preprocessing:** Load the patient's CT volume. Perform Hounsfield Unit (HU) calibration and linear normalization using the formula:
    $$ v_{norm} = \frac{HU - (-1000)}{400 - (-1000)} $$
    [S1, unofficial]. Clip to lung window if necessary [S1, unofficial].

2.  **DRR Simulation:** Generate three orthogonal DRRs (coronal, sagittal, axial) from the preprocessed CT volume. Use the Beer-Lambert forward model:
    $$ I(r) = I_0 \cdot \exp \left( - \int \mu(x) \, dx \right) $$
    where $\mu(x)$ is the linear attenuation coefficient approximated by summing normalized HU values along the projection direction [S1, unofficial]. Render at $128 \times 128$ pixels [S1, unofficial].

3.  **Model Initialization:** Initialize the TensoRF model with random weights. Crucially, set the density shift parameter $\Delta = 0$ and scale $s = 1$ [S1, unofficial]. *Note: Using the default $\Delta = -10$ suppresses all learned density and prevents reconstruction [S1, unofficial].*

4.  **Training Loop:** For $k = 1$ to $3000$ iterations:
    a. Draw a batch of 2048 rays by random permutation from the three DRR views [S1, unofficial].
    b. Render the DRRs from the current TensoRF state using volume rendering integrated along the rays [S1, unofficial].
    c. Compute the photometric loss $\mathcal{L}_{photo}$ as the Mean Squared Error (MSE) between the rendered DRRs and the input DRRs [S1, unofficial].
    d. Compute the regularization losses:
       *   $\mathcal{L}_{sparse}$: $\ell_1$ norm of the density field (promotes sparsity for air-filled thorax) [S1, unofficial].
       *   $\mathcal{L}_{TV}$: Total Variation of the density field (promotes smoothness for solid nodules) [S1, unofficial].
    e. Compute total loss:
       $$ \mathcal{L} = \mathcal{L}_{photo} + \lambda_1 \mathcal{L}_{sparse} + \lambda_2 \mathcal{L}_{TV} $$
       [S1, unofficial].
    f. Backpropagate and update parameters using Adam [S1, unofficial].
    g. If $k \in \{1500, 2500\}$, update the alpha occupancy mask to prune near-empty voxels [S1, unofficial].

5.  **Volume Extraction:**
    a. Query the converged density field on a $64^3$ grid using `getDenseAlpha` [S1, unofficial].
    b. Perform a percentile threshold sweep on the non-zero density distribution for percentiles $p \in \{85, 88, 90, 91, \dots, 99\}$ [S1, unofficial].
    c. For each threshold:
       i. Remove connected components with fewer than 10 voxels [S1, unofficial].
       ii. Apply binary closing with a radius-2 spherical structuring element to fill boundary gaps [S1, unofficial].
       iii. Identify connected components with equivalent sphere diameters in $[5, 80]$ mm [S1, unofficial].
    d. Select the candidate whose equivalent sphere diameter is closest to the annotated nodule diameter from the LIDC-IDRI dataset [S1, unofficial].

6.  **Volume Calculation:** Compute the physical volume of the selected candidate:
    $$ V = \sum_{k} N_{voxels} \times \Delta x_k $$
    where $\Delta x_k$ are the per-axis voxel spacings (approx. $[3.75, 1.875, 2.1875]$ mm) [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import numpy as np

def project(volume, axis):
    """Approximate Beer-Lambert forward projection by summing normalized HU along axis."""
    return torch.sum(volume, dim=axis)

def sample_rays(batch_size, views):
    """Draw a batch of rays by random permutation from the three DRR views."""
    return torch.randperm(batch_size)

def compute_total_variation(field):
    """Compute Total Variation as sum of absolute finite differences."""
    diff_h = torch.diff(field, dim=0)
    diff_v = torch.diff(field, dim=1)
    return torch.sum(torch.abs(diff_h) + torch.abs(diff_v))

def label(mask):
    """Connected component labeling using standard algorithm."""
    from scipy.ndimage import label as scipy_label
    return scipy_label(mask.astype(int))

def binary_closing(mask, radius=2):
    """Morphological closing: dilation followed by erosion."""
    from scipy.ndimage import binary_closing as scipy_closing
    return scipy_closing(mask, structure=np.ones((radius*2+1, radius*2+1, radius*2+1)))

def compute_equivalent_sphere_diameter(voxel_count, voxel_spacing_mm):
    """Compute diameter of a sphere with equivalent volume."""
    volume_mm3 = voxel_count * np.prod(voxel_spacing_mm)
    return 2 * ((3 * volume_mm3) / (4 * np.pi)) ** (1/3)

def train_aret(ct_volume, annotations, patient_id):
    torch.manual_seed(0)
    np.random.seed(0)

    # 1. Preprocessing
    hu = ct_volume
    v_norm = (hu - (-1000)) / (400 - (-1000))

    # 2. DRR Simulation
    drr_coronal = project(v_norm, axis=0)
    drr_sagittal = project(v_norm, axis=1)
    drr_axial = project(v_norm, axis=2)
    target_drrs = [drr_coronal, drr_sagittal, drr_axial]

    # 3. Initialize TensoRF
    # Resolution 64^3, VM-rank-16
    model = torch.nn.Module()
    model.grid = torch.nn.Parameter(torch.randn(64, 64, 64, 16))
    model.delta = torch.nn.Parameter(torch.tensor(0.0))
    model.scale = torch.nn.Parameter(torch.tensor(1.0))

    optimizer = torch.optim.Adam([
        {'params': [model.grid], 'lr': 0.02},
        {'params': [model.delta, model.scale], 'lr': 0.002}
    ])

    lambda1 = 1e-4
    lambda2 = 1e-5

    # 4. Training Loop
    for iteration in range(1, 3001):
        rays = sample_rays(batch_size=2048, views=['coronal', 'sagittal', 'axial'])
        rendered_drrs = model.render(rays) # Volume rendering integrated along rays

        l_photo = torch.mean((rendered_drrs - target_drrs) ** 2)
        density_field = model.grid
        l_sparse = torch.mean(torch.abs(density_field))
        l_tv = compute_total_variation(density_field)

        loss = l_photo + lambda1 * l_sparse + lambda2 * l_tv

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if iteration in [1500, 2500]:
            model.update_alpha_mask() # Prune near-empty voxels

    return model

def extract_nodule(model, annotated_diameter_mm):
    density_grid = model.grid.detach().cpu().numpy()
    candidates = []
    non_zero_mask = density_grid > 0
    non_zero_values = density_grid[non_zero_mask]

    for p in range(85, 100):
        threshold = np.percentile(non_zero_values, p)
        binary_mask = (density_grid >= threshold).astype(np.uint8)

        labeled_mask, num_features = label(binary_mask)
        for i in range(1, num_features + 1):
            component = (labeled_mask == i)
            if np.sum(component) < 10:
                continue

            filled_component = binary_closing(component, radius=2)
            diameter_mm = compute_equivalent_sphere_diameter(np.sum(filled_component), voxel_spacing_mm=[3.75, 1.875, 2.1875])
            if 5 <= diameter_mm <= 80:
                candidates.append({
                    'mask': filled_component,
                    'diameter': diameter_mm,
                    'threshold': p
                })

    best_candidate = min(candidates, key=lambda c: abs(c['diameter'] - annotated_diameter_mm))
    volume_mm3 = np.sum(best_candidate['mask']) * (3.75 * 1.875 * 2.1875)
    return volume_mm3
```

## Operating characteristics
*   **Time Complexity:** Training converges in approximately 8 minutes per patient on an NVIDIA T4 GPU [S1, unofficial].
*   **Memory Complexity:** The $64^3$ VM-rank-16 TensoRF requires approximately 14 GB VRAM, which is near the limit of consumer/prosumer GPUs like the T4 (16 GB) [S1, unofficial]. A $128^3$ grid would exceed available memory [S1, unofficial].
*   **Performance:** On the LIDC-IDRI dataset (19 patients, 14 clinically actionable nodules $\ge 10$ mm), AReT achieves a Pearson correlation of $r = 0.983$ ($p < 0.0001$) and a median absolute volumetric error of 11.4% [S1, unofficial].
*   **Strengths:**
    *   Works with only three orthogonal views, outperforming classical methods (FDK, SART) which require 20-50 views [S1, unofficial].
    *   Outperforms generative-prior methods (MedNeRF) by being patient-specific and prior-free [S1, unofficial].
    *   Stable reconstruction when $\Delta=0$ is used, unlike the default parameterization [S1, unofficial].
*   **Limitations:**
    *   Domain gap: Uses simulated DRRs; real radiographs have scatter, noise, and beam hardening not modeled [S1, unofficial].
    *   The $64^3$ grid (voxel spacing $\approx [3.75, 1.875, 2.1875]$ mm) spans fewer than 2.3 voxels for sub-centimetre nodules ($< 10$ mm) [S1, unofficial].
    *   Semi-assisted: Requires annotated nodule diameter for final candidate selection, which is not available in blind clinical scenarios [S1, unofficial].

## Background
AReT was proposed by Suja Palaniswamy et al. from the Amrita School of Computing, India [S1, unofficial]. The method addresses the limitations of existing neural radiance field adaptations for medical imaging, specifically MedNeRF, which uses a population-level GAN prior that degrades patient-specific accuracy [S1, unofficial]. It identifies a previously unreported failure mode in TensoRF when applied to X-ray attenuation fields: the default density shift of $-10$ suppresses density gradients [S1, unofficial].

## Sources
[S1] Sparse-View Lung Nodule Volumetry from Digitally Reconstructed Radiographs via AReT: Anatomy-Regularized TensoRF, https://doi.org/10.48550/arxiv.2606.02639, fetched 2026-10-26 (unofficial)
