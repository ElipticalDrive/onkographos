# AReT (Anatomy-Regularized TensoRF)
Also called: AReT NeRF, AReT framework, AReT model, Anatomy-Regularized TensoRF, Prior TensoRF v2, proposed AReT model

## Overview
AReT is a patient-specific inverse solver that reconstructs 3D lung nodule volumes from only three orthogonal Digitally Reconstructed Radiographs (DRRs: coronal, sagittal, axial) using a Tensorial Radiance Field (TensoRF) [S1, unofficial]. It solves the problem of sparse-view medical reconstruction where standard TensoRF fails due to a density-parameterization dead zone that suppresses gradients [S1, unofficial]. Unlike generative-prior approaches like MedNeRF, AReT is prior-free during training, relying instead on a corrected density initialization and anatomy-aware regularization ($\ell_1$ sparsity and Total Variation smoothness) to enforce physiologically plausible attenuation distributions [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Three orthogonal DRRs (coronal, sagittal, axial) simulated from a patient's ground-truth CT volume using the Beer-Lambert forward model [S1, unofficial]. Camera poses are assigned based on the orthogonal projection directions [S1, unofficial].
*   **Outputs:** A 3D volume density field $\sigma(\mathbf{x})$ representing X-ray attenuation, from which nodule volumes are extracted via thresholding and connected-component analysis [S1, unofficial].

**Data Structures:**
The scene is represented by a TensoRF model with a voxel grid of resolution $64^3$ [S1, unofficial].
*   **Grid:** A rank-16 VM (Vector-Matrix) TensoRF representation [S1, unofficial]. The grid stores feature vectors and matrices that are decomposed to save memory [S1, unofficial].
*   **Memory:** A $64^3$ VM-rank-16 TensoRF requires approximately 14 GB VRAM (including gradient buffers) on an NVIDIA T4 GPU [S1, unofficial].
*   **Voxel Spacing:** Approximately $[3.75, 1.875, 2.1875]$ mm [S1, unofficial].

**Parameters:**
*   **Density Shift ($\Delta$):** Set to $0$ [S1, unofficial]. The default TensoRF value of $-10$ suppresses density gradients for X-ray attenuation [S1, unofficial].
*   **Scale ($s$):** Set to $1$ [S1, unofficial].
*   **Optimizer:** Adam [S1, unofficial]. Learning rate $0.02$ for grid parameters, $0.002$ for MLP parameters [S1, unofficial].
*   **Batch Size:** 2048 rays per iteration [S1, unofficial].
*   **Iterations:** 3000 total iterations, no early stopping [S1, unofficial].
*   **Alpha Mask Updates:** Deterministic updates at iterations 1500 and 2500 to prune near-empty voxels [S1, unofficial].
*   **Regularization Weights:** $\lambda_1 = 1 \times 10^{-4}$ ($\ell_1$ sparsity), $\lambda_2 = 1 \times 10^{-5}$ (TV smoothness) [S1, unofficial].
*   **Random Seeds:** `torch.manual_seed(0)` and `numpy.random.seed(0)` set at the start of each patient experiment [S1, unofficial].

**Numbered Steps:**

1.  **CT Preprocessing and HU Calibration:**
    *   Load DICOM slices and sort by Z-coordinate [S1, unofficial].
    *   Convert Hounsfield Units (HU) to linear attenuation coefficients [S1, unofficial].
    *   Apply linear normalization:
        $$
        v_{norm} = \frac{HU - (-1000)}{400 - (-1000)}
        $$
        [S1, unofficial]

2.  **DRR Simulation:**
    *   Generate three orthogonal DRRs (coronal, sagittal, axial) from the normalized CT volume [S1, unofficial].
    *   Use the Beer-Lambert forward model:
        $$
        I(\mathbf{r}) = I_0 \cdot \exp\left(-\int \mu(\mathbf{x}) d\mathbf{x}\right)
        $$
        where $\mu(\mathbf{x})$ is the linear attenuation coefficient [S1, unofficial].
    *   Render at $128 \times 128$ pixels [S1, unofficial].

3.  **TensoRF Initialization:**
    *   Initialize the TensoRF model with density shift parameter $\Delta = 0$ and scale $s = 1$ [S1, unofficial].
    *   Randomly initialize weights using the fixed seeds [S1, unofficial].

4.  **Training Loop:**
    *   For iteration $k = 1$ to $3000$:
        *   Sample 2048 rays randomly from the three DRRs [S1, unofficial].
        *   Render the DRRs using the current TensoRF density field [S1, unofficial].
        *   Compute the photometric loss $\mathcal{L}_{photo} = \text{MSE}(\hat{I}, I)$ [S1, unofficial].
        *   Compute the $\ell_1$ sparsity loss $\mathcal{L}_{sparse}$ and Total Variation (TV) smoothness loss $\mathcal{L}_{TV}$ on the density field [S1, unofficial].
        *   Compute total loss:
            $$
            \mathcal{L} = \mathcal{L}_{photo} + \lambda_1 \mathcal{L}_{sparse} + \lambda_2 \mathcal{L}_{TV}
            $$
            [S1, unofficial]
        *   Update parameters using Adam optimizer [S1, unofficial].
        *   If $k \in \{1500, 2500\}$, update the alpha occupancy mask to prune near-empty voxels [S1, unofficial].

5.  **Volume Extraction:**
    *   Query the converged density field on a $64^3$ grid using `getDenseAlpha` [S1, unofficial].
    *   Perform a percentile threshold sweep: Isosurfaces are swept across percentile thresholds $p \in \{85, 88, 90, 91, \dots, 99\}$ of the non-zero density distribution [S1, unofficial].
    *   For each threshold:
        *   Remove connected components with fewer than 10 voxels (noise removal) [S1, unofficial].
        *   Apply binary closing with a radius-2 spherical structuring element (boundary filling) [S1, unofficial].
        *   Retain connected components whose equivalent sphere diameter falls within $[5, 80]$ mm [S1, unofficial].
    *   **Candidate Selection:** Select the candidate whose equivalent sphere diameter is closest to the LIDC-IDRI annotated nodule diameter [S1, unofficial].
    *   Compute physical volume:
        $$
        V = N_{voxels} \times \prod \Delta x_k
        $$
        where $\Delta x_k$ are the per-axis voxel spacings [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import numpy as np
import scipy.ndimage

def train_art(ct_volume, annotations):
    # 1. Preprocessing: Normalize HU to attenuation coefficients
    normalized_ct = (ct_volume + 1000) / 1400

    # 2. DRR Simulation: Generate 3 orthogonal projections (coronal, sagittal, axial)
    drrs = []
    for axis in range(3):
        projection = np.sum(normalized_ct, axis=axis)
        drrs.append(projection)
    drrs = np.stack(drrs, axis=0)

    # 3. Initialize TensoRF: Rank-16 VM TensoRF, 64^3 grid
    # Sources do not specify the exact TensoRF initialization routine; 
    # standard rank-16 VM decomposition is assumed with corrected density params.
    model = TensoRF(rank=16, grid_size=64)
    model.set_density_params(delta=0, s=1)

    # 4. Training
    optimizer = torch.optim.Adam([
        {'params': model.grid_parameters, 'lr': 0.02},
        {'params': model.mlp_parameters, 'lr': 0.002}
    ])

    for iteration in range(1, 3001):
        # Sample rays randomly from the three DRRs
        rays = sample_rays(drrs, batch_size=2048)

        # Render DRRs using current TensoRF density field
        rendered_drrs = model.render(rays)

        # Compute Loss
        l_photo = torch.mean((rendered_drrs - drrs) ** 2)
        density_field = model.get_density_field()
        l_sparse = torch.mean(torch.abs(density_field))
        l_tv = compute_tv(density_field)

        total_loss = l_photo + (1e-4 * l_sparse) + (1e-5 * l_tv)

        # Backprop
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        # Alpha mask updates at iterations 1500 and 2500
        if iteration in [1500, 2500]:
            model.update_alpha_mask()

    return model.get_density_field()

def compute_tv(field):
    # Total Variation: sum of absolute differences along axes
    diff_x = torch.abs(field[..., 1:, :] - field[..., :-1, :])
    diff_y = torch.abs(field[..., :, 1:] - field[..., :, :-1])
    diff_z = torch.abs(field[1:, :, :] - field[:-1, :, :])
    return torch.sum(diff_x + diff_y + diff_z)

def extract_nodule(density_field, annotated_diameter):
    # Query grid
    grid = density_field.query_grid(resolution=64)

    best_candidate = None
    min_diameter_diff = float('inf')

    # Percentile sweep
    for p in range(85, 100):
        threshold = np.percentile(grid[grid > 0], p)
        binary_mask = (grid >= threshold).astype(np.uint8)

        # Noise removal: remove components with < 10 voxels
        labeled, num_features = scipy.ndimage.label(binary_mask)
        component_sizes = np.bincount(labeled.ravel())
        valid_labels = np.where(component_sizes > 10)[0]
        valid_mask = np.isin(labeled, valid_labels)

        # Boundary filling: binary closing with radius-2 spherical structuring element
        filled_mask = scipy.ndimage.binary_closing(valid_mask, structure=np.ones((5, 5, 5)))

        # Connected component analysis
        labeled_filled, num_filled = scipy.ndimage.label(filled_mask)
        component_sizes_filled = np.bincount(labeled_filled.ravel())
        candidate_labels = np.where(component_sizes_filled > 0)[0]

        for label in candidate_labels:
            mask_c = (labeled_filled == label)
            voxel_count = np.sum(mask_c)
            # Equivalent sphere diameter
            diameter = (6 * voxel_count / np.pi) ** (1/3)
            if 5 <= diameter <= 80:
                diff = abs(diameter - annotated_diameter)
                if diff < min_diameter_diff:
                    min_diameter_diff = diff
                    best_candidate = mask_c

    # Compute physical volume
    if best_candidate is not None:
        voxel_count = np.sum(best_candidate)
        # Voxel spacing approx [3.75, 1.875, 2.1875] mm
        spacing = np.array([3.75, 1.875, 2.1875])
        volume = voxel_count * np.prod(spacing)
        return volume
    return None
```

## Operating characteristics
*   **Time Complexity:** Training takes approximately 8 minutes per patient on an NVIDIA T4 GPU [S1, unofficial].
*   **Memory Complexity:** Requires ~14 GB VRAM for a $64^3$ rank-16 TensoRF model [S1, unofficial].
*   **Performance:** On 19 LIDC-IDRI patients, AReT achieves a Pearson correlation $r = 0.983$ ($p < 0.0001$) and median absolute volumetric error of 11.4% for nodules $\ge 10$ mm [S1, unofficial].
*   **Strengths:** Works with only three orthogonal projections; outperforms classical sparse-view methods (FDK, SART) which require 20-50 views; outperforms generative priors (MedNeRF) in patient-specific accuracy [S1, unofficial].
*   **Limitations:** Unsuitable for sub-centimetre nodules (< 10 mm) due to voxel spacing; relies on simulated DRRs, creating a domain gap with real radiographs (scatter, noise, beam hardening) [S1, unofficial].
*   **When to use:** Sparse-view thoracic imaging where only a few orthogonal X-rays are available [S1, unofficial].
*   **When not to use:** Dense-view scenarios, sub-centimetre nodule detection, or clinical translation requiring robustness to real-world radiographic artifacts [S1, unofficial].

## Background
AReT was proposed by Suja Palaniswamy et al. [S1, unofficial]. It addresses the limitations of previous neural radiance field adaptations for medical imaging, such as NAF (requiring 50-100 CBCT projections) and MedNeRF (using population-level priors that degrade patient-specific accuracy) [S1, unofficial]. The method identifies a critical failure mode in TensoRF when applied to X-ray attenuation fields: the default density shift of $-10$ suppresses density gradients [S1, unofficial]. By correcting this and adding anatomy-aware regularization, AReT enables stable reconstruction from ultra-sparse views [S1, unofficial].

## Sources
[S1] Sparse-View Lung Nodule Volumetry from Digitally Reconstructed Radiographs via AReT: Anatomy-Regularized TensoRF, https://doi.org/10.48550/arxiv.2606.02639, fetched 2026-10-26 (unofficial)
