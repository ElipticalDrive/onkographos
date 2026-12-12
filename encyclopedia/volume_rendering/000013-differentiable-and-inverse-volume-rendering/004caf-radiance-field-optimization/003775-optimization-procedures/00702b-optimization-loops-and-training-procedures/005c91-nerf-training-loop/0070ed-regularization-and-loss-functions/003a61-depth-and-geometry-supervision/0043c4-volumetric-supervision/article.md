# Volumetric Supervision

Also called: CT-Guided Training, Hybrid Supervision

## Overview
Volumetric Supervision is a training strategy that leverages high-quality volumetric reconstructions from conventional tomography to supervise neural network training in regimes with sparse projection data [S1, unofficial]. It solves the problem of poor geometric fidelity in dynamic or sparse-data scenarios by using dense ground-truth volumes (available at start and end times) as a regularization target for intermediate states [S1, unofficial]. It differs from sibling methods like [Direct Depth Supervision](11396-direct-depth-supervision.md) by operating on the full 3D volume rather than 2D depth maps, and from [Geometric Baseline Regularization](7475-geometric-baseline-regularization.md) by using explicit volumetric correlation metrics rather than generic smoothness priors [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A neural network predicting a dynamic volumetric field (density $\sigma$ and color $\mathbf{c}$), target volumetric data $\mathbf{y}$ from conventional tomography, and predicted volumetric data $\hat{\mathbf{y}}$ from the network [S1, unofficial].
*   **Output:** A scalar loss value $\mathcal{L}_{vol}$ used for backpropagation [S1, unofficial].

**Data Structures:**
*   $\mathbf{y}$: A 3D voxel grid representing the ground-truth volume reconstructed from rich projection data at boundary times [S1, unofficial].
*   $\hat{\mathbf{y}}$: A 3D voxel grid representing the network's current prediction at intermediate times [S1, unofficial].

**Steps:**
1.  **Acquire Ground Truth:** Obtain rich projection data at boundary times ($t=0$ and $t=1$) and reconstruct 3D volumes using conventional tomography [S1, unofficial].
2.  **Predict Volume:** During training at intermediate times ($0 < t < 1$), query the neural network to predict the volume $\hat{\mathbf{y}}$ [S1, unofficial].
3.  **Compute Correlation:** Calculate the normalized correlation coefficient $C_{cor}$ between the target volume $\mathbf{y}$ and the predicted volume $\hat{\mathbf{y}}$ [S1, unofficial].
4.  **Compute Loss:** Minimize the volumetric loss $\mathcal{L}_{vol}$ defined as the negative correlation [S1, unofficial].

**Formulas:**
The volumetric loss is defined as:
$$ \mathcal{L}_{vol} = -C_{cor}(\mathbf{y}, \hat{\mathbf{y}}) $$
where $C_{cor}$ is the normalized correlation coefficient [S1, unofficial]. This metric is chosen because density scales may differ between the canonical volume and the CT-reconstructed volume [S1, unofficial].

**Parameters:**
*   **Temporal Boundaries:** The method relies on having dense data at $t=0$ and $t=1$ [S1, unofficial].
*   **Resolution:** Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Scale Mismatch:** If density scales differ significantly between the network output and the CT data, standard MSE losses may fail; the normalized correlation coefficient handles this invariance [S1, unofficial].
*   **Sparse Regime:** The supervision is only available at boundary times or via interpolation; applying it directly to sparse intermediate projections without volumetric ground truth is not defined in the primary method [S1, unofficial].

## Subtopics

### Monte Carlo Estimation for Volumetric Supervision
An optimization strategy that approximates the dense voxel objective using a subset of voxels while preserving consistency with the full-volume optimization [S2]. It uses importance-weighted Monte Carlo estimation to approximate dense reconstruction objectives from sparse voxel subsets [S2]. Instead of computing the reconstruction loss over the full voxel grid, it uses a Monte Carlo estimator to approximate the objective [S2]. Importance-weighted sampling improves coverage of informative regions while remaining consistent with the dense reconstruction objective [S2]. This updates Gaussian parameters using more representative voxel samples and stabilizes optimization [S2]. However, without slice supervision, the model lacks structured planar constraints and shows lower performance in rendered views than methods combining sparse voxel sampling with slice-based sampling [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Provides strong global geometric guidance; handles scale differences between density levels in canonical and CT-reconstructed volumes [S1, unofficial].
*   **Limitations:** Requires access to high-quality volumetric ground truth (CT scans) which may not be available for all scenes [S1, unofficial].
*   **When to Use:** When training dynamic scenes with sparse intermediate projections but dense start and end volumes [S1, unofficial].

## Background
Originated in the context of dynamic tomography, where conventional tomography is used to reconstruct volumes at keyframes to guide neural rendering at intermediate times [S1, unofficial]. The method was introduced to address the lack of geometric supervision in sparse-projection regimes [S1, unofficial].

## Sources
[S1] Neural rendering enables dynamic tomography, https://doi.org/10.48550/arxiv.2410.20558, fetched 2026-10-26 (unofficial)
[S2] Gaussian Volumetric Representation for Efficient Shear-Warp Visualization, https://doi.org/10.1007/978-3-032-37461-5_35, fetched 2026-10-26
