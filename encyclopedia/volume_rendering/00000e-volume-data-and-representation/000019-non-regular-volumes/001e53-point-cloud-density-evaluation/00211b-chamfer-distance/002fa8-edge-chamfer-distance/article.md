# Edge Chamfer Distance

Also called: ECD, EF1, Edge Chamfer Distance and Sharpness Metric, sharpness metric

## Overview
Edge Chamfer Distance (ECD) is an evaluation metric that measures the preservation of sharp edges in reconstructed 3D meshes by comparing point sets sampled specifically from the edges of the ground truth and reconstructed shapes, rather than their full surfaces [S1, S2]. It isolates edge fidelity from overall surface fidelity, addressing the limitation where standard Chamfer Distance (CD) and F-score (F1) measure global point-to-surface distance and classification accuracy across the entire mesh [S1]. ECD is paired with EF1, the F-score computed exclusively on the edge samples, to provide a comprehensive assessment of sharpness reconstruction [S1].

## How it works
The method evaluates edge reconstruction quality by filtering surface samples based on geometric sharpness and then computing the symmetric Chamfer Distance between the resulting edge point sets [S1, S2].

**Inputs and Outputs:**
*   **Input:** Two triangular meshes: Ground Truth ($M_{\text{gt}}$) and Reconstructed ($M_{\text{rec}}$).
*   **Output:** A scalar value representing the Edge Chamfer Distance (ECD).

**Data Structures:**
*   **Point Set $S$:** A set of 3D points sampled uniformly from the surface of a mesh [S1].
*   **Edge Point Set $E$:** A subset of $S$ containing points identified as lying on sharp edges [S1].

**Parameters:**
*   **$N_{\text{sample}}$:** Number of uniformly distributed points to sample from the surface. The standard value is 100,000 [S1].
*   **$\theta_{\text{threshold}}$:** Angular threshold for edge detection. The standard value is $0.2$ radians [S1].

**Steps:**
1.  **Surface Sampling:** For both $M_{\text{gt}}$ and $M_{\text{rec}}$, generate a point set $S = \{s_i\}$ uniformly distributed over the surface [S1].
2.  **Sharpness Estimation:** For each point $s_i \in S$, compute the sharpness metric $\theta(s_i)$ [S1].
3.  **Edge Filtering:** Filter the point set to retain only points where $\theta(s_i) < 0.2$ to form the edge sampling for the ground truth and the edge sampling for the reconstruction [S1].
4.  **Distance Calculation:** Compute the standard Chamfer Distance between the two edge point sets [S1, S2].

**Formula:**
The Edge Chamfer Distance is defined as the symmetric Chamfer Distance between the edge point sets:

$$ \text{ECD} = \text{CD}(E_{\text{gt}}, E_{\text{rec}}) $$

Where $\text{CD}(A, B)$ is the standard Chamfer Distance between point sets $A$ and $B$:

$$ \text{CD}(A, B) = \frac{1}{|A|} \sum_{a \in A} \min_{b \in B} \|a - b\|^2 + \frac{1}{|B|} \sum_{b \in B} \min_{a \in A} \|b - a\|^2 $$

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_edge_chamfer_distance(mesh_gt, mesh_rec, num_samples=100000, theta_threshold=0.2):
    # Step 1: Surface Sampling
    S_gt = mesh_gt.sample_uniform_points(num_samples)
    S_rec = mesh_rec.sample_uniform_points(num_samples)

    # Step 2 & 3: Sharpness Estimation and Edge Filtering
    E_gt = []
    for s in S_gt:
        # The sources define theta(s_i) as the sharpness metric but do not provide the explicit formula [S1].
        # [G] In practice, theta is computed as the angle between the vertex normal and the average normal
        # of adjacent faces, or the deviation from planarity.
        theta = compute_sharpness_angle(s, mesh_gt)
        if theta < theta_threshold:
            E_gt.append(s)

    E_rec = []
    for s in S_rec:
        theta = compute_sharpness_angle(s, mesh_rec)
        if theta < theta_threshold:
            E_rec.append(s)

    # Step 4: Distance Calculation
    return compute_chamfer_distance(E_gt, E_rec)

def compute_sharpness_angle(point, mesh):
    # [G] The exact geometric definition of theta(s) is not provided in the sources [S1].
    # Replace with the specific normal/angle computation used by the evaluator.
    return 0.0

def compute_chamfer_distance(points_a, points_b):
    if not points_a or not points_b:
        return 0.0

    dist_a_to_b = 0.0
    for p_a in points_a:
        min_dist = float('inf')
        for p_b in points_b:
            dx = p_a[0] - p_b[0]
            dy = p_a[1] - p_b[1]
            dz = p_a[2] - p_b[2]
            dist_sq = dx*dx + dy*dy + dz*dz
            if dist_sq < min_dist:
                min_dist = dist_sq
        dist_a_to_b += min_dist

    dist_b_to_a = 0.0
    for p_b in points_b:
        min_dist = float('inf')
        for p_a in points_a:
            dx = p_b[0] - p_a[0]
            dy = p_b[1] - p_a[1]
            dz = p_b[2] - p_a[2]
            dist_sq = dx*dx + dy*dy + dz*dz
            if dist_sq < min_dist:
                min_dist = dist_sq
        dist_b_to_a += min_dist

    return (dist_a_to_b / len(points_a)) + (dist_b_to_a / len(points_b))
```

## Subtopics

### Non-manifold Chamfer Distance
Evaluates reconstruction quality of non-manifold structures by comparing point sets sampled from non-manifold edges of the reconstruction ($\mathcal{E}_r^{\text{nm}}$) and ground truth ($\mathcal{E}_{\text{gt}}^{\text{nm}}$) [S3]. It is calculated as $\text{CD}_{\text{nme}} = \mathcal{L}_{\text{CD}}(\mathcal{E}_r^{\text{nm}}, \mathcal{E}_{\text{gt}}^{\text{nm}})$ [S3].

### Boundary Chamfer Distance
Assesses geometric continuity of open surfaces by comparing point sets sampled from boundary edges of the reconstructed mesh ($\mathcal{E}_r^{\text{bd}}$) and ground truth ($\mathcal{E}_{\text{gt}}^{\text{bd}}$) [S3]. It is calculated as $\text{CD}_{\text{bde}} = \mathcal{L}_{\text{CD}}(\mathcal{E}_r^{\text{bd}}, \mathcal{E}_{\text{gt}}^{\text{bd}})$ [S3].

## Operating characteristics
*   **Time Complexity:** Dominated by surface sampling $O(N_{\text{sample}})$ and Chamfer Distance calculation $O(|E_{\text{gt}}| \cdot |E_{\text{rec}}|)$ without acceleration structures [G].
*   **Memory Complexity:** $O(N_{\text{sample}})$ to store initial surface samples, plus $O(|E_{\text{gt}}| + |E_{\text{rec}}|)$ for the edge sets [G].
*   **Measured Performance:** On the ABC test set at $64^3$ resolution with SDF input, NMC achieves ECD $0.390 \times 10^{-2}$ and EF1 $0.758$ [S1]. At $32^3$ resolution with binary voxel input, NMC achieves ECD $0.910 \times 10^{-2}$ and EF1 $0.109$ [S1].
*   **Strengths:** Specifically targets preservation of sharp features, which standard CD may overlook if overall surface error is low but edges are blurred [S1].
*   **Limitations:** Sensitive to $\theta_{\text{threshold}}$ and sampling density. At low input resolutions (e.g., $32^3$ binary voxels), methods may fail to outperform baselines due to resolution approaching the receptive field size ($15^3$) of the processing network, causing overfitting [S1].
*   **When to use:** When evaluating mesh reconstruction methods where sharp edges and corners are critical features [G].
*   **When not to use:** When the primary concern is global surface smoothness or volumetric accuracy, or when the mesh lacks distinct sharp edges [G].

## Background
Edge Chamfer Distance was introduced as an evaluation metric to better gauge edge reconstruction quality and sharpness in 3D mesh generation [S2]. It was prominently used in the evaluation of Neural Marching Cubes (NMC) and related methods to demonstrate superior edge preservation compared to baseline Marching Cubes variants [S1]. The metric complements standard Chamfer Distance and F-score by isolating edge fidelity from global surface fidelity [S1].

## Sources
[S1] Neural marching cubes, https://doi.org/10.1145/3478513.3480518, fetched 2026-10-26
[S2] Self-Supervised Dual Contouring, https://doi.org/10.1109/cvpr52733.2024.00448, fetched 2026-10-26
[S3] Dual Contouring over Expanded Cubes (DCx) for Zero-Level Set Extraction from Neural Unsigned Distance Functions, https://doi.org/10.1145/3811388, fetched 2026-11-06
