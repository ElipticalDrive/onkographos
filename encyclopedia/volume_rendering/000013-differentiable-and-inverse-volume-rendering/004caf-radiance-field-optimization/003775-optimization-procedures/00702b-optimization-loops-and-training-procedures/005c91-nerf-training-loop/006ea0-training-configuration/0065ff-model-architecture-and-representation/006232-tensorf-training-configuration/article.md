# TensoRF Training Configuration


## Overview
This configuration defines the training protocol for TensoRF in sparse-view lung nodule volumetry from digitally reconstructed radiographs (DRRs) [S1, unofficial]. It reconstructs high-fidelity 3D density fields from very few 2D projections by combining a tensor-decomposed neural representation with anatomy-aware regularization [S1, unofficial]. It differs from PixelNeRF and Attenuation Field by using a Vector-Matrix (VM) decomposition for the density field and explicit sparsity/total variation penalties to enforce medical priors [S1, unofficial].

## How it works
**Inputs:**
- $N$ 2D projection images (typically 3 training views) [S1, unofficial].
- Camera extrinsics and intrinsics for each view [S1, unofficial].
- Scene Axis-Aligned Bounding Box (AABB): $x \in [-2.5, 3.5]$, $y \in [-1.5, 1.5]$, $z \in [-2.0, 1.5]$ [S1, unofficial].

**Outputs:**
- A 3D volumetric density field $\sigma(\mathbf{x})$ and appearance features, optimized over 3000 iterations [S1, unofficial].
- Extracted isosurface via Marching Cubes on a $64^3$ grid [S1, unofficial].

**Data Structures:**
1. **Density Grid (VM Decomposition):** Rank-16 decomposition along each axis, yielding three density feature planes $P_i$ [S1, unofficial].
2. **Appearance Grid:** 48 features per axis, producing 27-dimensional feature vectors [S1, unofficial].
3. **MLP:** Two hidden layers with 128 units each and ReLU activation [S1, unofficial].
4. **Positional Encoding:** 6 frequency bands applied to input coordinates [S1, unofficial].
5. **Query Grid:** $64^3$ voxels with spacing $\approx [3.75, 1.875, 2.1875]$ mm [S1, unofficial].

**Algorithm Steps:**
1. **Initialization:** Initialize density feature planes, appearance features, and MLP weights [G]. Set density parameterization constants to $\Delta = 0$ and $s = 1$ [S1, unofficial]. The density is computed as $\sigma(\mathbf{x}) = \text{ReLU}(f_\theta(\mathbf{x}) + \Delta) \cdot s$ [S1, unofficial].
2. **Ray Sampling:** Sample 2048 rays per batch [S1, unofficial].
3. **Volume Rendering:** Compute rendered image $\hat{I}$ from sampled density $\sigma(\mathbf{x})$ and appearance features using standard alpha compositing [G].
4. **Loss Computation:** Compute photometric loss $L_{\text{photo}} = \text{MSE}(\hat{I}, I)$ [S1, unofficial]. Compute sparsity loss $L_{\text{sparse}} = \sum_i \|P_i\|_1$ [S1, unofficial]. Compute total variation loss $L_{\text{TV}} = \sum_i (\|\Delta_h P_i\|_1 + \|\Delta_v P_i\|_1)$, where $\Delta_h$ and $\Delta_v$ are horizontal and vertical finite differences [S1, unofficial]. Combine into total loss $L = L_{\text{photo}} + \lambda_1 L_{\text{sparse}} + \lambda_2 L_{\text{TV}}$ with $\lambda_1 = 1 \times 10^{-4}$ and $\lambda_2 = 1 \times 10^{-5}$ [S1, unofficial].
5. **Optimization:** Update weights using the Adam optimizer [S1, unofficial]. Apply learning rates of $0.02$ for grid parameters and $0.002$ for MLP parameters [S1, unofficial]. Run for 3000 iterations [S1, unofficial].
6. **Alpha Mask Updates:** Update alpha masks at iterations 1500 and 2500 [S1, unofficial].
7. **Volume Extraction:** Query the converged density field on the $64^3$ grid [S1, unofficial]. Apply Marching Cubes with a percentile threshold sweep $p \in \{85, 88, \dots, 99\}$ [S1, unofficial].

**Pitfalls:**
- **Zero Density Initialization:** Default parameters ($\Delta = -10, s = 25$) cause $f_\theta(\mathbf{x}) + \Delta \in (-\infty, 0)$ at initialization, making $\text{ReLU}(\cdot)$ identically zero and halting gradient flow [S1, unofficial]. Setting $\Delta = 0, s = 1$ resolves this by allowing the network output to produce non-negative density [S1, unofficial].
- **Threshold Sensitivity:** Marching Cubes results are highly sensitive to the percentile threshold [S1, unofficial]. Even with corrected parameterization, high thresholds (e.g., $p=99$) can yield large reconstruction errors if the density field lacks sufficient regularization [S1, unofficial].

## Subtopics

### Raw TensoRF with Default Parameterization
Uses the original TensoRF density parameterization ($\Delta = -10, s = 25$) [S1, unofficial]. Trained on 72 MedNeRF-rendered views [S1, unofficial]. Achieves a training PSNR of 32.0 dB, confirming the model learns to reproduce projected views [S1, unofficial]. However, the resulting density field is unstable for volumetric extraction; Marching Cubes sweeps show extreme sensitivity and high error (e.g., 204% at $p=97$), revealing that high photometric fidelity does not imply geometric consistency without the corrected parameterization [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Converges in approximately 8 minutes per patient on an NVIDIA T4 GPU [S1, unofficial].
- **Memory Complexity:** The VM decomposition reduces memory compared to a full 3D grid by storing rank-16 planes and 48 features per axis instead of a dense volume [S1, unofficial].
- **Strengths:** Effective for sparse-view reconstruction (3 views) due to strong anatomical priors (L1 sparsity for air, TV for smooth nodules) [S1, unofficial]. The corrected parameterization ensures stable gradient flow and reliable isosurface extraction [S1, unofficial].
- **Limitations:** Highly sensitive to the threshold selection for Marching Cubes [S1, unofficial]. Performance is specific to thoracic/lung anatomy due to the inductive biases [S1, unofficial].
- **When to use:** Sparse-view 3D reconstruction of smooth, air-filled anatomical structures where photometric accuracy alone is insufficient for geometric recovery [S1, unofficial].

## Background
This configuration originates from the AReT (Anatomy-Regularized TensoRF) method for lung nodule volumetry from DRRs [S1, unofficial]. It addresses the instability of standard TensoRF in medical imaging by correcting the density parameterization and adding anatomy-specific regularization [S1, unofficial]. The work was published as a preprint in 2026 [S1, unofficial].

## Sources
[S1] Sparse-View Lung Nodule Volumetry from Digitally Reconstructed Radiographs via AReT: Anatomy-Regularized TensoRF, https://doi.org/10.48550/arxiv.2606.02639, fetched 2026-10-26 (unofficial)
