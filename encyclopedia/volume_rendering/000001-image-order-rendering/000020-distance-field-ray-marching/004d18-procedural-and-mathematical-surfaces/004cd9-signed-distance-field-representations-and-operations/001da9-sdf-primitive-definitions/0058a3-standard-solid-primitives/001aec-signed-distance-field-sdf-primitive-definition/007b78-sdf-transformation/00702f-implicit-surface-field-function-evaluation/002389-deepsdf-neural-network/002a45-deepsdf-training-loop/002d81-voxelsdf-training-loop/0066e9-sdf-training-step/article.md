# SDF Training Step

Also called: Voxel-Conditioned SDF Decoder, VoxelSDF, VoxelSDF MLP

## Overview
The SDF Training Step optimizes a VoxelSDF decoder that predicts Signed Distance Function (SDF) values for 3D points by interpolating features from a voxelized latent embedding grid [S2, unofficial]. It differs from global implicit representations by conditioning the network on localized voxel features rather than a single global latent code [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A batch of 3D query points $P \in \mathbb{R}^{N \times 3}$ and their corresponding ground-truth SDF values $D \in \mathbb{R}^{N}$ [S2, unofficial].
*   **Output:** Predicted SDF values $\hat{D} \in \mathbb{R}^{N}$ and a scalar loss value [S2, unofficial].

**Data Structures:**
1.  **Voxel Grid Embedding:** A 5D tensor of shape $(N_{models}, L, V+1, V+1, V+1)$, where $N_{models}$ is the number of models, $L$ is the latent dimension, and $V$ is the `voxel_grid_size` [S2, unofficial]. The grid stores learnable latent codes for each voxel [S2, unofficial].
2.  **Query Points and Targets:** Matrices containing the shuffled query points and target distances, respectively [S1, unofficial].

**Parameters:**
*   `voxel_grid_size`: Resolution of the voxel grid. Default: 8 [S2, unofficial].
*   `num_layers`: Number of hidden layers in the SDF MLP. Default: 4 [S2, unofficial].
*   `hidden_dim`: Dimensionality of hidden layers in the SDF MLP. Default: 128 [S2, unofficial].
*   `latent_dim`: Dimensionality of the latent codes stored in the voxel grid. Not given in the sources.

**Steps:**
1.  **Shuffle Data:** De-correlate data by shuffling the positions and distances within the training batch [S1, unofficial].
2.  **Reshape Inputs:** Reshape the voxel grid embeddings into a 5D tensor $(N_{models}, L, V+1, V+1, V+1)$ [S2, unofficial]. Reshape the input query points into a 5D tensor $(N_{models}, N_{points}, 1, 1, 3)$ to align with the interpolation grid dimensions [S2, unofficial].
3.  **Feature Sampling:** Sample latent features at the query points using bilinear interpolation with zero padding and aligned corners [S2, unofficial]. This retrieves the latent code $z$ corresponding to the spatial location of each point [S2, unofficial].
4.  **Concatenation:** Concatenate the sampled latent features $z$ with the original 3D coordinates of the points $p$ along the feature dimension, resulting in a vector of size $L + 3$ [S2, unofficial].
5.  **MLP Prediction:** Pass the concatenated vector through the SDF MLP to predict the SDF value [S2, unofficial].
6.  **Loss Computation:** Compute the loss between the predicted SDF values and the ground-truth distances [S1, unofficial].
7.  **Update State:** Increment the training step counter and update the loss scalar if required [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sdf_training_step(voxel_grid, points, targets, voxel_grid_size=8, latent_dim=128, hidden_dim=128, num_layers=4):
    # 1. Shuffle data to de-correlate positions and distances [S1, unofficial]
    indices = torch.randperm(len(points))
    points = points[indices]
    targets = targets[indices]

    # 2. Reshape inputs for interpolation [S2, unofficial]
    # voxel_grid: (N_models, latent_dim, V+1, V+1, V+1)
    # points: (N_points, 3) -> (N_models, N_points, 1, 1, 3)
    points_5d = points.view(1, -1, 1, 1, 3)

    # 3. Normalize coordinates to [-1, 1] for grid_sample [G]
    points_norm = 2.0 * points_5d - 1.0

    # 4. Sample latent features using bilinear interpolation with zero padding and aligned corners [S2, unofficial]
    sampled_features = torch.nn.functional.grid_sample(
        voxel_grid, points_norm, mode='bilinear', padding_mode='zeros', align_corners=True
    ).squeeze(-1).squeeze(-1)

    # 5. Concatenate sampled features with original 3D coordinates [S2, unofficial]
    concatenated = torch.cat([sampled_features, points_5d.squeeze(-1).squeeze(-1)], dim=-1)

    # 6. Pass through MLP [S2, unofficial]
    # First layer: Linear(latent_dim+3, hidden_dim) -> ReLU
    # Middle layers: num_layers of Linear(hidden_dim, hidden_dim) -> ReLU
    # Output layer: Linear(hidden_dim, 1) -> Tanh
    mlp = torch.nn.Sequential(
        torch.nn.Linear(latent_dim + 3, hidden_dim),
        torch.nn.ReLU(),
        *[torch.nn.Sequential(torch.nn.Linear(hidden_dim, hidden_dim), torch.nn.ReLU()) for _ in range(num_layers)],
        torch.nn.Linear(hidden_dim, 1),
        torch.nn.Tanh()
    )
    predicted_sdf = mlp(concatenated).squeeze(-1)

    # 7. Compute loss and update state [S1, unofficial]
    loss = torch.mean(torch.abs(predicted_sdf - targets))
    return loss
```

**Edge Cases and Pitfalls:**
*   **Boundary Conditions:** Points outside the voxel grid bounds must be handled correctly by the interpolation method, which uses zero padding [S2, unofficial].
*   **Precision:** Floating-point precision issues may arise during interpolation and MLP computation. Using `align_corners=True` in the interpolation ensures consistent coordinate mapping [S2, unofficial].

## Subtopics

### [PatchNet](19831-patchnet.md)
PatchNet represents a 3D object as a collection of learnable surface patches, where each patch models the geometry within a specific radius from its center using a neural implicit function. It solves the problem of generalizable surface reconstruction by treating patch latent codes and extrinsic parameters as free variables optimized directly during training, rather than regressing them from an encoder. This approach allows for controllable deformation and generalization across object categories, outperforming global implicit representations like DeepSDF and structured approaches like DSIF, particularly when training data is limited.

## Operating characteristics

## Background
The VoxelSDF method was introduced as an extension of DeepSDF, aiming to improve generalization and training efficiency by using voxelized latent codes [S2, unofficial]. It builds on the idea of implicit surface representations but structures the latent space spatially [S2, unofficial].

## Sources
[S1] jaeyeol816/Dynamic-NGPs, https://github.com/jaeyeol816/Dynamic-NGPs, fetched 2026-10-27 (unofficial)
[S2] TurtleJayWang/VC-SDFGen2, https://github.com/TurtleJayWang/VC-SDFGen2, fetched 2026-10-28 (unofficial)
