# NeuS2

Also called: NeuS2 Dynamic Reconstruction, NeuS2 Static Reconstruction

## Overview
NeuS2 is a fast neural surface reconstruction method for multi-view RGB input that achieves two orders of magnitude improvement in training speed over NeuS without compromising reconstruction quality [S1]. It is applicable to both static and dynamic scenes [S1]. Unlike its parent NeuS, which relies on standard MLPs and suffers from long training times (e.g., 8 hours for static scenes), NeuS2 uses multi-resolution hash encodings to accelerate training to minutes for static objects and up to 20 seconds per frame for dynamic sequences [S1]. It distinguishes itself from siblings like Voxurf and Neuralangelo by being over 3x faster than Voxurf with better geometry, and 100x faster than Neuralangelo, which sacrifices training cost for dense geometry [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Multi-view RGB images of a static or dynamic scene. For dynamic scenes, a sequence of image sets [S1].
*   **Outputs:** A neural implicit surface representation (SDF) and color field, allowing for novel view synthesis and mesh extraction [S1].

**Data Structures:**
The core data structure is a multi-resolution hash grid, as introduced in Instant-NGP [S1, S2].
*   **Hash Grid:** A collection of $L$ resolution levels [S1]. Each level $l$ contains a hash table mapping 3D coordinates to learnable feature vectors [S1].
*   **Feature Vectors:** Learnable parameters stored in the hash tables [S1].
*   **Network Architecture:**
    1.  **Hash Encoder:** Takes a 3D point $p$, hashes its coordinates to retrieve feature vectors from the multi-resolution hash grid, and combines them [S2].
    2.  **SDF Network (Geometric MLP):** Takes the combined hash features and the point coordinates $p$ as input [S2]. It outputs the Signed Distance Field value $d$ and geometric features [S2].
    3.  **Color Network (Appearance MLP):** Takes the geometric features from the SDF network and the viewing direction $v$ as input [S2]. It outputs the color value $c$ [S2].

**Numbered Steps:**

1.  **Hash Encoding:** For a query point $p$, retrieve feature vectors from the multi-resolution hash grid and combine them with the coordinates of $p$ [S1, S2].
2.  **SDF Prediction:** Feed the combined features and coordinates into the SDF network to predict the signed distance $d$ and geometric features [S1, S2].
3.  **Color Prediction:** Feed the geometric features and viewing direction into the color network to predict the color $c$ [S1, S2].
4.  **Volume Rendering:** Use the predicted SDF and color to render the image via volume rendering, integrating along rays [S1].
5.  **Second-Order Derivative Calculation:** Calculate the second-order derivatives of the SDF required for surface constraints [S1]. NeuS2 uses a novel lightweight formula tailored to ReLU-based MLPs to leverage CUDA parallelism and reduce memory footprint [S1]. This formula enables efficient GPU computation with a small memory footprint [S1].
6.  **Progressive Learning (Static):** Optimize the multi-resolution hash encodings from coarse to fine resolutions to stabilize and expedite training convergence [S1].
7.  **Incremental Learning (Dynamic):**
    *   Train the representation for the first frame [S1].
    *   For subsequent frames, sequentially fine-tune the representation, exploiting similarity in shape and appearance between consecutive frames [S1].
    *   If movement between consecutive frames is large, predict a global transformation to roughly align the frames before learning the new frame's representation [S1]. This prevents occluded regions from getting stuck in the previous frame's SDF [S1].

**Formulas:**
*   **SDF Network Input:** $[ \text{HashFeatures}(p), p ]$ [S2].
*   **Color Network Input:** $[ \text{GeoFeatures}(p), v ]$ [S2].
*   **Second-Order Derivatives:** A lightweight formula tailored to ReLU-based MLPs is used [S1]. The exact mathematical derivation is not provided in the sources, but it is noted to be simple and memory-efficient [S1].

**Parameters:**
*   **Training Time (Dynamic):** Up to 20 seconds per frame [S1].
*   **Training Time (Static):** Minutes (compared to 8 hours for NeuS) [S1].
*   **Hash Grid Resolution:** Not given in the sources. [S1]
*   **Number of Resolution Levels:** Not given in the sources. [S1]

**Edge Cases and Pitfalls:**
*   **Large Movements in Dynamic Scenes:** If the movement between consecutive frames is large, occluded regions may get stuck in the previous frame's SDF [S1]. This is addressed by predicting a global transformation to align frames [S1].
*   **Precision:** The method uses ReLU-based MLPs, which allows for the specific lightweight second-order derivative calculation [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class NeuS2:
    def __init__(self, num_levels, level_dimensions, hash_table_size):
        self.num_levels = num_levels
        self.level_dimensions = level_dimensions
        self.hash_tables = [nn.Embedding(hash_table_size, dim) for dim in level_dimensions]
        self.sdf_network = SDFNetwork(sum(level_dimensions) + 3)
        self.color_network = ColorNetwork(1 + 3)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=1e-3)

    def hash_encode(self, points):
        features = []
        for i in range(self.num_levels):
            indices = self.hash_to_indices(points, level=i)
            features.append(self.hash_tables[i](indices))
        return torch.cat(features, dim=-1)

    def hash_to_indices(self, points, level):
        # [G] Standard Instant-NGP hash encoding: truncate coordinates to level resolution, hash to indices, and lookup embeddings.
        resolution = 2 ** (level + 1)
        truncated = torch.round(points * resolution) / resolution
        h = torch.sum(truncated * 1000.0, dim=-1).long() % self.hash_tables[level].num_embeddings
        return h.unsqueeze(-1).expand(-1, self.level_dimensions[level])

    def forward(self, points, directions):
        hash_features = self.hash_encode(points)
        sdf_input = torch.cat([hash_features, points], dim=-1)
        sdf_output = self.sdf_network(sdf_input)
        sdf = sdf_output[:, 0]
        geo_features = sdf_output[:, 1:]
        color_input = torch.cat([geo_features, directions], dim=-1)
        color = self.color_network(color_input)
        return sdf, color

    def compute_second_order_derivatives(self, points, sdf_fn):
        # [S1] Lightweight formula tailored to ReLU-based MLPs.
        # [G] Exact formula not given; using autograd to compute Laplacian as a standard proxy.
        points.requires_grad_(True)
        sdf_val = sdf_fn(points)
        grad = torch.autograd.grad(sdf_val.sum(), points, create_graph=True)[0]
        laplacian = torch.autograd.grad(grad.sum(), points, create_graph=True)[0]
        return laplacian

    def train_step(self, points, directions, target_colors, target_sdfs):
        self.optimizer.zero_grad()
        sdf, color = self.forward(points, directions)
        color_loss = nn.MSELoss()(color, target_colors)
        sdf_loss = nn.MSELoss()(sdf, target_sdfs)
        laplacian = self.compute_second_order_derivatives(points, lambda p: self.forward(p, directions)[0])
        surface_loss = torch.mean(laplacian ** 2)
        loss = color_loss + sdf_loss + surface_loss
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def train_dynamic_sequence(self, frames):
        self.train_step(*frames[0])
        for i in range(1, len(frames)):
            transformation = self.predict_global_transformation(frames[i-1], frames[i])
            transformed_points = apply_transformation(frames[i].points, transformation)
            self.train_step(transformed_points, frames[i].directions, frames[i].colors, frames[i].sdfs)

    def predict_global_transformation(self, prev_frame, curr_frame):
        # [G] Estimate rigid transformation between frames.
        return torch.eye(4)

def apply_transformation(points, transformation):
    # [G] Apply 4x4 transformation matrix to 3D points.
    ones = torch.ones(points.shape[0], 1)
    points_h = torch.cat([points, ones], dim=-1)
    points_h_t = torch.matmul(points_h, transformation.T)
    return points_h_t[:, :3]

class SDFNetwork(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 256), nn.ReLU(), nn.Linear(256, 2))
    def forward(self, x):
        return self.net(x)

class ColorNetwork(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 128), nn.ReLU(), nn.Linear(128, 3))
    def forward(self, x):
        return torch.sigmoid(self.net(x))
```

## Subtopics

### Static Reconstruction
Optimizes multi-resolution hash encodings from coarse to fine [S1]. Choose when high-quality static surface reconstruction is needed with fast training times [S1]. [Link](6060-neus.md)

### Dynamic Reconstruction
Uses incremental learning with global transformation prediction [S1]. Choose when reconstructing dynamic scenes with large movements [S1]. [Link](6060-neus.md)

## Operating characteristics
*   **Time Complexity:** Significantly faster than NeuS (two orders of magnitude improvement) [S1]. Over 3x faster than Voxurf [S1]. 100x faster than Neuralangelo [S1].
*   **Memory Complexity:** Reduced memory footprint due to the lightweight second-order derivative calculation tailored for ReLU-based MLPs [S1].
*   **Measured Performance:**
    *   Static scenes: Minutes of training [S1].
    *   Dynamic scenes: Up to 20 seconds per frame [S1].
    *   Quality: Unprecedented reconstruction quality, comparable to or better than NeuS [S1].
*   **Strengths:** Fast training, high-quality geometry, applicability to dynamic scenes [S1].
*   **Limitations:** Requires multi-view RGB input. Performance may degrade if global transformation prediction is inaccurate for very large movements [S1].
*   **When to use:** When fast neural surface reconstruction is required for static or dynamic scenes from multi-view RGB images [S1].
*   **When not to use:** When single-view reconstruction is needed, or when extremely dense geometry is required at the cost of training time (Neuralangelo might be preferred despite slower speed) [S1].

## Background
NeuS2 was proposed as a fast neural surface reconstruction approach to address the long training times of NeuS [S1]. It builds on the multi-resolution hash encodings introduced in Instant-NGP [S1, S2]. The method was presented at ICCV 2023 [S1]. It is designed to handle both static and dynamic scenes, extending the static reconstruction method with an incremental learning strategy for dynamic sequences [S1].

## Sources
[S1] NeuS2: Fast Learning of Neural Implicit Surfaces for Multi-view Reconstruction, https://doi.org/10.1109/iccv51070.2023.00305, fetched 2026-10-26
[S2] Geometric implicit neural representations for signed distance functions, https://doi.org/10.1016/j.cag.2024.104085, fetched 2026-10-26
