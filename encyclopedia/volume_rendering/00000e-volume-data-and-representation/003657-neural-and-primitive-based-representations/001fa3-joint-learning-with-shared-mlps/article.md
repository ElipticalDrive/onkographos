# Joint Learning with Shared MLPs

Also called: Context Model Architecture, Shared decoder training

## Overview
Joint Learning with Shared MLPs is a strategy that trains multiple basic scenes simultaneously using shared lightweight Multi-Layer Perceptrons (MLPs) to decode neural editable Gaussians from compact anchor points [S1, unofficial]. It reduces redundancy while preserving fast training and rendering performance [S1, unofficial]. It sets itself apart from separate per-scene optimization by exploiting inter-scene correlations through a shared context model, and from methods that encode unique properties per primitive by conditioning a single network on aggregated hash features [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Anchor position $\mathbf{x}_a$ [S1, unofficial].
*   **Output:** Values modeling the probability distribution for anchor attributes (e.g., opacity, color, scale, rotation) [S1, unofficial].

**Data Structures:**
*   **Context Model:** A shallow MLP that decodes aggregated hash features [S1, unofficial].
*   **Hash Grids:** Multiple binary hash grids with parameter values either $+1$ or $-1$ [S1, unofficial].
*   **Scene Grouping:** Scenes are grouped based on pairwise Chamfer distances between their point clouds using hierarchical clustering [S1, unofficial].

**Steps:**
1.  **Scene Grouping:** Group geometrically similar scenes by computing pairwise Chamfer distances between their point clouds and applying hierarchical clustering [S1, unofficial].
    *   Subsample point clouds used for clustering and initialization to at most 10K points to reduce clustering cost [S1, unofficial].
2.  **Feature Aggregation:** Encode the anchor position $\mathbf{x}_a$ into the multiple binary hash grids [S1, unofficial].
3.  **Decoding:** Feed the aggregated hash features into the shared shallow MLP to output values that model the probability distribution for the anchor attributes [S1, unofficial].
4.  **Joint Training:** Train the shared context model across all scenes in a group simultaneously [S1, unofficial].

**Parameters:**
*   **Clustering Threshold (Chamfer distance):** Controls how scenes are grouped [S1, unofficial]. Tested values: 0, 0.005, 0.01, 0.02, 0.04 [S1, unofficial]. Larger thresholds group more scenes together, reducing the number of jointly trained groups [S1, unofficial].
*   **Subsample Size:** At most 10K points for clustering [S1, unofficial].

**Pitfalls:**
*   **Memory Overflow:** Setting the clustering threshold too high (e.g., 0.04) groups >20 scenes, causing Out-Of-Memory (OOM) errors during training because anchor/optimizer parameters and training images cannot fit in GPU memory [S1, unofficial]. Peak memory occurs during the joint training phase [S1, unofficial].
*   **Quality Degradation:** Joint learning across fundamentally unrelated datasets degrades quality because shared MLPs lack the capacity to simultaneously encode different volume structures [S1, unofficial]. Scene grouping based on Chamfer distance is essential [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def chamfer_distance(pc_a, pc_b):
    """Bidirectional Chamfer distance between two point clouds."""
    def min_sq_dist(p, cloud):
        return min(sum((p[i]-c[i])**2 for i in range(len(p))) for c in cloud)
    return math.sqrt(sum(min_sq_dist(p, pc_b) for p in pc_a)/len(pc_a) + sum(min_sq_dist(p, pc_a) for p in pc_b)/len(pc_b))

class BinaryHashGrid:
    """Hash grid returning +1 or -1 based on coordinate hashing."""
    def __init__(self, grid_size):
        self.grid_size = grid_size
    def query(self, coord):
        idx = 0
        for c in coord:
            idx = (idx * 2654435761) ^ int(c * 10000) & 0xFFFFFFFF
        return 1.0 if (idx % self.grid_size) % 2 == 0 else -1.0

class ShallowMLP:
    """Two-layer MLP: Linear -> ReLU -> Linear."""
    def __init__(self, input_dim, hidden_dim, output_dim):
        self.W1 = [[0.0]*input_dim for _ in range(hidden_dim)]
        self.W2 = [[0.0]*hidden_dim for _ in range(output_dim)]
    def forward(self, x):
        h = [max(0.0, sum(self.W1[i][j]*x[j] for j in range(len(x)))) for i in range(len(self.W1))]
        return [sum(self.W2[i][j]*h[j] for j in range(len(h))) for i in range(len(self.W2))]

def compute_loss(pred, gt):
    """Mean squared error loss."""
    return sum((p-g)**2 for p, g in zip(pred, gt)) / len(pred)

def group_scenes(point_clouds, threshold):
    """Groups scenes using pairwise Chamfer distances and threshold-based clustering."""
    n = len(point_clouds)
    subsampled = [pc[:10000] for pc in point_clouds]
    dist = [[0.0]*n for _ in range(n)]
    for i in range(n):
        for j in range(i+1, n):
            d = chamfer_distance(subsampled[i], subsampled[j])
            dist[i][j] = d
            dist[j][i] = d
    groups, visited = [], [False]*n
    for i in range(n):
        if not visited[i]:
            group, queue = [i], [i]
            visited[i] = True
            while queue:
                curr = queue.pop(0)
                for j in range(n):
                    if not visited[j] and dist[curr][j] <= threshold:
                        visited[j] = True
                        group.append(j)
                        queue.append(j)
            groups.append(group)
    return groups

def joint_learning(scenes, groups, num_grids, grid_size, hidden_dim, attribute_dim, max_epochs, lr):
    """Jointly trains the shared context model across grouped scenes."""
    model = ShallowMLP(input_dim=num_grids, hidden_dim=hidden_dim, output_dim=attribute_dim)
    for group in groups:
        for epoch in range(max_epochs):
            for scene in scenes:
                positions = scene.get_anchor_positions()
                features = [BinaryHashGrid(grid_size).query(pos) for pos in positions]
                pred = model.forward(features)
                gt = scene.get_ground_truth()
                loss = compute_loss(pred, gt)
                # Simplified gradient step for demonstration
                grad = [2*(p-g)/len(pred) for p, g in zip(pred, gt)]
                for i in range(len(model.W1)):
                    model.W1[i] = [model.W1[i][j] - lr*grad[j%len(grad)] for j in range(len(model.W1[i]))]
                for i in range(len(model.W2)):
                    model.W2[i] = [model.W2[i][j] - lr*grad[j%len(grad)] for j in range(len(model.W2[i]))]
```

## Subtopics

### Fast Local Shape Updating
A strategy for interactive editing that performs test-time optimization only on the patch feature volumes of edited patches, fixing all other patch feature volumes and the shared MLP decoder $f$ [S2]. It updates the learned neural representation locally when the geometry is edited, avoiding full retraining [S2]. It sets itself apart from full retraining by restricting optimization to affected patches, achieving updates in less than 2 seconds [S2]. Choose it when interactive local shape editing is required [S2]. Link: [Triplane-MLP Network Architecture](17335-triplane-mlp-network-architecture.md).

**Steps:**
1.  **Pretraining:** Pretrain the shared MLP decoder $f$ with various surface patches to instill a local shape prior [S2]. During pretraining, train the decoder $f$ and patch feature volume $FV_p$ to reconstruct patch $S_p$ using Eq. 4 [S2].
2.  **Editing:** Identify edited patches and connected patches affected by merge constraint updates [S2].
3.  **Local Update:** Fix the shared decoder $f$ and all unedited patch feature volumes [S2]. Optimize only the patch feature volumes of the edited patches [S2]. Retrain until fitting accuracy is reached [S2].

**Parameters:**
*   **Update Time:** Less than 2 seconds for local updates [S2].

**Numbers:**
*   Takes an average of 1.52 seconds to reach fitting accuracy, halving the time compared to full Patch-Grid-TS training [S2].

### MLP Attribute Decoders
Predicts opacity, color, scale, and rotation for $k$ neural Gaussians per anchor using small MLPs conditioned on the view-adaptive feature [S3]. It sets itself apart by using specific activation functions for each attribute to ensure valid ranges and quaternions [S3]. Choose it when view-adaptive rendering with structured 3D Gaussians is required [S3]. Link: [Scaffold-GS](https://doi.org/10.1109/cvpr52733.2024.01952).

**Steps:**
1.  **Feature Preparation:** Feed the view-adaptive feature $\hat{f}_v$, relative viewing direction $\vec{d}_{vc}$, and distance $\delta_{vc}$ into each MLP branch [S3].
2.  **Attribute Prediction:**
    *   Opacity: $\{o_0, ..., o_{k-1}\} = \text{Tanh}(F_\alpha)$ [S3].
    *   Color: $\{c_0, ..., c_{k-1}\} = \text{Sigmoid}(F_c)$ [S3].
    *   Scale: $\{s_0, ..., s_{k-1}\} = \text{Sigmoid}(F_s) \cdot s_v$ [S3].
    *   Rotation: $\{q_0, ..., q_{k-1}\} = \text{Normalize}(F_q)$ [S3].

**Formulas:**
*   $\{c_0, ..., c_{k-1}\} = \text{Sigmoid}(F_c)$ where $F_c$ is the color MLP [S3].
*   $\{s_0, ..., s_{k-1}\} = \text{Sigmoid}(F_s) \cdot s_v$ where $F_s$ is the scale MLP and $s_v$ is the base scaling of the anchor [S3].
*   $\{q_0, ..., q_{k-1}\} = \text{Normalize}(F_q)$ where $F_q$ is the rotation MLP, ensuring valid quaternions [S3].

**Parameters:**
*   **Hidden Dimension:** 32 for all MLPs [S3].
*   **Architecture:** LINEAR → RELU → LINEAR [S3].

**Pitfalls:**
*   **Opacity:** Uses Tanh activation where 0 serves as the natural threshold for selecting valid samples, mapping to $[0, 1)$ [S3].
*   **Color:** Uses Sigmoid activation to constrain the output range to $(0, 1)$ [S3].
*   **Rotation:** Uses normalization activation to guarantee valid quaternion outputs [S3].

## Operating characteristics
*   **Time Complexity:** Clustering overhead is negligible; for 41 scenes, clustering takes 0.49s (<0.02% of total training time) [S1, unofficial]. Joint learning reduces training time by 35% to 54% compared to separate optimization [S1, unofficial].
*   **Memory Complexity:** Peak memory occurs during joint training [S1, unofficial]. Setting the clustering threshold too high (e.g., 0.04) causes OOM errors when grouping >20 scenes [S1, unofficial]. Inference memory is significantly lower (<2 GB) [S1, unofficial].
*   **Measured Performance:** On the multivariate combustion dataset (41 scenes), joint learning reduces training time from 156.9 to 72.0 min, model size from 45.75 to 15.99 MB, and anchors from 1,049,074 to 415,275 [S1, unofficial].
*   **Scaling:** Savings in training time, model size, and anchor count grow monotonically with the number of basic scenes [S1, unofficial].
*   **Strengths:** Reduces redundancy, preserves fast training and rendering performance, and achieves superior reconstruction quality, smaller model size, and faster convergence than existing VolVis scene representation methods [S1, unofficial].
*   **Limitations:** Joint learning across fundamentally unrelated datasets degrades quality [S1, unofficial]. Requires careful tuning of the clustering threshold to avoid OOM errors [S1, unofficial].

## Background
Joint Learning with Shared MLPs was introduced in the ECoNGS framework for efficient compressive neural Gaussian splatting for volume visualization [S1, unofficial]. It leverages lightweight MLPs to decode neural editable Gaussians from compact anchor points, exploiting inter-scene correlations through a shared context model [S1, unofficial]. The method is based on BiRF [42] as the context model architecture, which incorporates multiple binary hash grids and a shallow MLP [S1, unofficial].

## Sources
[S1] ECoNGS: Efficient Compressive Neural Gaussian Splats for Volume Visualization, https://doi.org/10.48550/arxiv.2607.18466, fetched 2026-10-26 (unofficial)
[S2] Patch-Grid: An Efficient and Feature-Preserving Neural Implicit Surface Representation, https://doi.org/10.1145/3727142, fetched 2026-10-28
[S3] Scaffold-GS: Structured 3D Gaussians for View-Adaptive Rendering, https://doi.org/10.1109/cvpr52733.2024.01952, fetched 2026-10-26
