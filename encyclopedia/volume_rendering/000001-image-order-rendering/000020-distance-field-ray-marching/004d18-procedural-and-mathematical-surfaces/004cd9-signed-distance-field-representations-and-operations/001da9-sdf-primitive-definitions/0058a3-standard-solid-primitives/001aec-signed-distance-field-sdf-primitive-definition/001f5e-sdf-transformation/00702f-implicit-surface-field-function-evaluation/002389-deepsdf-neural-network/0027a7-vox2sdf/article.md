# Vox2SDF

Also called: Neural SDF from Voxels, Voxel-to-SDF

## Overview
Vox2SDF is a neural network pipeline that encodes a 3D voxel grid into a latent vector, then decodes it with a position-conditional MLP to predict signed distance function (SDF) values at arbitrary 3D points [S1, unofficial]. It solves the problem of evaluating implicit surfaces for shapes represented by voxel grids, enabling differentiable rendering and optimization in neural implicit reconstruction pipelines [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D tensor of shape $(1, 128, 128, 128)$ representing the voxel grid [S1, unofficial].
*   **Output:** A scalar SDF value per queried 3D point [S1, unofficial].

**Data Structures:**
1.  **Voxel Grid:** A 3D tensor of shape $(1, H, W, D)$ [S1, unofficial].
2.  **Latent Vector:** A 1D vector of size `latent_dimension` (default 256) encoding the global shape structure [S1, unofficial].
3.  **Query Points:** A batch of 3D coordinates $\mathbf{x}$ for which SDF values are computed [S1, unofficial].

**Steps:**
1.  Encode voxel grid through 3D CNN blocks: Conv3d(1->16, k=3, s=2, p=1) -> BN -> ReLU -> MaxPool3d(2) -> Dropout(0.3), repeated 3 times with channels 16->32->64 [S1, unofficial].
2.  Flatten features [S1, unofficial].
3.  Pass through FC layers: Linear(64, 512) -> BN -> ReLU -> Dropout(0.3) -> Linear(512, `latent_size`) [S1, unofficial].
4.  Repeat latent code for each query point [S1, unofficial].
5.  Concatenate latent code and query positions $(\mathbf{z}, \mathbf{x})$ [S1, unofficial].
6.  Decode through MLP: Layer 0 Linear(`latent_dim` + 3, `hidden_dim`), layers 1..N-2 with skip connections every 4th layer, final layer Linear(512, 1) [S1, unofficial].
7.  Apply ReLU to hidden layers, Tanh to output [S1, unofficial].

**Formula:**
$SDF(\mathbf{x}) = \tanh(W_{out} \cdot \text{ReLU}(\text{Dropout}(W_i \cdot \text{Concat}(\mathbf{z}, \mathbf{x}, \text{skip}))))$ where skip connections are added to the MLP input every 4th layer for $i \% 4 == 0$ [S1, unofficial].

**Parameters:**
*   `input_voxel_grid_size`: Spatial resolution of input voxel grid. Default: 128 [S1, unofficial].
*   `latent_dimension`: Size of the bottleneck latent vector. Default: 256 [S1, unofficial].
*   `decoder_hidden_dimension`: Width of MLP hidden layers. Default: 512 [S1, unofficial].
*   `decoder_num_hidden_layers`: Number of MLP layers. Default: 10 [S1, unofficial].
*   `num_points_per_minor_batch`: Number of query points processed per forward pass to manage memory. Default: from config [S1, unofficial].
*   `learning_rate`: Adam optimizer step size. Default: from config [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Shape Mismatch:** The encoder hardcodes the flattened feature size as `64 * 1 * 1 * 1`, which assumes a specific spatial reduction from the 3D CNN blocks [S1, unofficial]. Changing `input_voxel_grid_size` without updating this line will cause a shape mismatch at `self.fc1` [S1, unofficial].
*   **Decoder Hardcoding:** The decoder's final layer is hardcoded as `nn.Linear(512, 1)`, which breaks if `decoder_hidden_dimension` is changed from 512 [S1, unofficial].
*   **Memory Management:** During mesh extraction, query points are split into batches of 200,000 to prevent GPU OOM [S1, unofficial]. The SDF tensor is accumulated via `torch.cat` across batches before reshaping to (100, 100, 100) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class VoxelCNNEncoder(nn.Module):
    def __init__(self, latent_size=256):
        super().__init__()
        self.conv1 = nn.Conv3d(1, 16, kernel_size=3, stride=2, padding=1)
        self.bn1 = nn.BatchNorm3d(16)
        self.pool1 = nn.MaxPool3d(2)
        self.conv2 = nn.Conv3d(16, 32, kernel_size=3, stride=2, padding=1)
        self.bn2 = nn.BatchNorm3d(32)
        self.pool2 = nn.MaxPool3d(2)
        self.conv3 = nn.Conv3d(32, 64, kernel_size=3, stride=2, padding=1)
        self.bn3 = nn.BatchNorm3d(64)
        self.pool3 = nn.MaxPool3d(2)
        self.dropout = nn.Dropout3d(0.3)
        flattened_size = 64 * 1 * 1 * 1
        self.fc1 = nn.Linear(flattened_size, 512)
        self.bn_fc1 = nn.BatchNorm1d(512)
        self.fc2 = nn.Linear(512, latent_size)
        self.dropout_fc = nn.Dropout(0.3)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool1(x)
        x = self.dropout(x)
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool2(x)
        x = self.dropout(x)
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool3(x)
        x = self.dropout(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.bn_fc1(self.fc1(x)))
        x = self.dropout_fc(x)
        x = self.fc2(x)
        return x

class SDFDecoder(nn.Module):
    def __init__(self, latent_dim=256, hidden_dim=512, num_layers=10):
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.layers = nn.ModuleList()
        self.layers.append(nn.Linear(latent_dim + 3, hidden_dim))
        for i in range(1, num_layers - 1):
            if i % 4 == 0:
                self.layers.append(nn.Linear(hidden_dim + latent_dim + 3, hidden_dim))
            else:
                self.layers.append(nn.Linear(hidden_dim, hidden_dim))
        self.layers.append(nn.Linear(hidden_dim, 1))
        self.dropout = nn.Dropout(0.3)
        self.relu = nn.ReLU()
        self.tanh = nn.Tanh()

    def forward(self, latent_code, points):
        x = torch.cat([latent_code, points], dim=1)
        for i, layer in enumerate(self.layers):
            if i == 0:
                x = layer(x)
            else:
                if i % 4 == 0:
                    x = torch.cat([x, latent_code, points], dim=1)
                x = layer(x)
                if i < len(self.layers) - 1:
                    x = self.relu(x)
                    x = self.dropout(x)
        return self.tanh(x)

class Vox2SDF(nn.Module):
    def __init__(self, latent_dim=256, hidden_dim=512, num_layers=10):
        super().__init__()
        self.encoder = VoxelCNNEncoder(latent_size=latent_dim)
        self.decoder = SDFDecoder(latent_dim=latent_dim, hidden_dim=hidden_dim, num_layers=num_layers)

    def forward(self, voxel_grid, points):
        batch_size = voxel_grid.size(0)
        num_points = points.size(1)
        latent = self.encoder(voxel_grid)
        latent = latent.unsqueeze(1).expand(-1, num_points, -1)
        latent = latent.view(-1, latent.size(2))
        points = points.view(-1, 3)
        sdf_values = self.decoder(latent, points)
        sdf_values = sdf_values.view(batch_size, num_points, 1)
        return sdf_values
```

## Subtopics

### [VoxelSDF Decoder (Grid Latent Sampling + MLP)](4537-voxelsdf-decoder-grid-latent-sampling-mlp.md)
The VoxelSDF Decoder predicts Signed Distance Function (SDF) values at arbitrary 3D query points by interpolating a gridded latent code and passing the result through a Multi-Layer Perceptron (MLP). It solves the problem of evaluating implicit surfaces for shapes represented by voxel grids, enabling differentiable rendering and optimization in neural implicit reconstruction pipelines. It is chosen when the latent representation needs to be spatially distributed (gridded) rather than a single global vector, allowing for local geometric details to be captured more effectively than a global code alone.

### SDF map initialization encoder
An encoder network $E_{\phi_{sdf}}^l$ for SDF features at each level $l$, using a 3D CNN and MLP to predict target feature grid $F_l$ [S2, unofficial]. It processes input voxelized features using a small 3D CNN with 2 hidden layers, kernel size 3, and feature channels doubling after every layer [S2, unofficial]. The CNN outputs at all 3D vertices are processed by a shared two-layer MLP with hidden dimension 16 to predict the target feature grid $F_l$ [S2, unofficial]. It is trained sequentially from coarse to fine levels, using trained encoders from previous levels to compute features for training loss evaluation [S2, unofficial]. It is chosen when hierarchical multi-resolution SDF features are required for joint geometric and semantic scene understanding [S2, unofficial]. Pitfall: Noisy pose estimates at test time are accounted for by simulating pose errors with 1 deg and 1 cm rotation and translation standard deviations during training [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** The encoder output is a fixed-size latent vector [S1, unofficial]. The decoder memory usage scales with the batch size of query points [S1, unofficial]. Large batches require splitting into `num_points_per_minor_batch` (e.g., 200,000 points) to avoid GPU OOM [S1, unofficial].
*   **Performance:** Evaluated on ShapeNet categories using MSE loss on sampled SDF points [S1, unofficial]. Mesh extraction is performed via Marching Cubes at level 0 [S1, unofficial].
*   **Strengths:** Converts discrete voxel data into a continuous, differentiable implicit representation suitable for rendering and optimization [S1, unofficial].
*   **Limitations:** The encoder architecture is rigidly tied to specific input resolutions and hidden dimensions due to hardcoded sizes [S1, unofficial].

## Background
Vox2SDF was introduced as a model aiming to convert a voxel model into a neural SDF representation [S1, unofficial]. It is used for implicit surface reconstruction from discrete voxel inputs [S1, unofficial].

## Sources
[S1] TurtleJayWang/Vox2SDF, https://github.com/TurtleJayWang/Vox2SDF, fetched 2026-10-28 (unofficial)
[S2] HIGS: Hierarchical Implicit Grids for Joint Geometric and Semantic Scene Understanding, https://doi.org/10.48550/arxiv.2609.38620, fetched 2026-10-26 (unofficial)
