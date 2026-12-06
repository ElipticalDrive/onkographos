# Directed Distance Field (DDF) for Gaussian Splatting

Also called: Directed Distance Function, ray-query oracle

## Overview
The Directed Distance Field (DDF) is a neural field that maps a ray (origin $\mathbf{x}$ and direction $\mathbf{d}$) to the distance $t$ to the first surface along $\mathbf{d}$ and a visibility value $\xi$ [S1, unofficial]. It serves as a constant-time, constant-memory ray oracle for secondary rays (shadows, ambient occlusion, global illumination) in 3D Gaussian Splatting scenes, eliminating the need for mesh extraction or growing bounding volume hierarchies [S1, unofficial]. Unlike sibling methods that trace Gaussians directly or build BVHs, the DDF provides a flat query cost independent of the number of Gaussians, enabling efficient global illumination in large-scale captures [S1, unofficial].

## How it works

### Inputs and Outputs
*   **Input:** A ray defined by origin $\mathbf{x} \in \mathbb{R}^3$ and unit direction $\mathbf{d} \in S^2$.
*   **Output:** A tuple $(t, \xi)$, where $t$ is the distance to the first surface intersection, and $\xi \in [0, 1]$ is the probability that the ray hits the scene [S1, unofficial]. The hit point is $\mathbf{x} + t\mathbf{d}$ when $\xi$ is high [S1, unofficial].

### Data Structures
The DDF is implemented as a neural network with a fixed memory footprint of approximately 52 MB, independent of the scene size (number of Gaussians) [S1, unofficial].

1.  **Multiresolution Hash Grid (Point Encoding):**
    *   Encodes the 3D point $\mathbf{x}$.
    *   **Levels:** 16.
    *   **Features per level:** 2.
    *   **Entries per level:** $2^{19}$ (524,288).
    *   **Base resolution:** 16.
    *   **Growth factor:** 1.5.
    *   **Bounding Box:** A box bounding the normalized object [S1, unofficial].
    *   **Parameters:** $\approx 13$ million parameters [S1, unofficial].

2.  **Sinusoidal Encoding (Direction Encoding):**
    *   Encodes the direction $\mathbf{d}$.
    *   **Bands:** 4 sinusoidal bands [S1, unofficial].

3.  **Multilayer Perceptron (MLP):**
    *   **Architecture:** Two-layer MLP.
    *   **Width:** 64 neurons per layer.
    *   **Input:** Concatenated features from the hash grid and sinusoidal encoding.
    *   **Output:** Scalar $t$ and scalar $\xi$.
    *   **Parameters:** $\approx 8,000$ parameters [S1, unofficial].

### Training Procedure

#### Supervision Data
The DDF is trained using samples of the form $(\mathbf{x}, \mathbf{d}, t_{target}, \xi_{target})$ [S1, unofficial]. Three sources of supervision are used:
1.  **GS-Rendered Depth:** Cheap supervision from the 3DGS scene, providing distances for camera rays [S1, unofficial].
2.  **Neural Surface Sphere Tracing:** Clean distances obtained by sphere tracing a neural surface (e.g., NeuS) fit to the same images. This recovers thin features that GS depth blurs [S1, unofficial].
3.  **Ground-Truth Mesh Ray Casting:** Used as an upper bound for evaluation, ray casting against ground-truth meshes [S1, unofficial].

#### Self-Consistency Loss
To sharpen thin features, a self-consistency term is added [S1, unofficial]. For a ray hitting at distance $t$, a point shifted forward by distance $s$ along the ray is sampled. The DDF evaluated at this shifted point must predict distance $t-s$ [S1, unofficial]. This ensures consistency along the ray [S1, unofficial].

#### Loss Function
The total loss is a combination of distance and visibility terms [S1, unofficial]:
$$ L = \text{ClampedL1}(t_{pred}, t_{target}) + \lambda \cdot \text{BCE}(\xi_{pred}, \xi_{target}) $$
*   $\text{ClampedL1}$: L1 loss on distance, clamped to a maximum value (box scale) to prevent far-away surfaces from dominating [S1, unofficial].
*   $\text{BCE}$: Binary Cross-Entropy loss on the hit flag $\xi$ [S1, unofficial].
*   $\lambda$: Weight for the BCE term, set to 0.3 [S1, unofficial].

#### Optimization Parameters
*   **Optimizer:** Adam [S1, unofficial].
*   **Training Steps:** 30,000 [S1, unofficial].
*   **Batch Size:** 16,384 rays [S1, unofficial].
*   **Learning Rate:** $3 \times 10^{-3}$, decayed by cosine schedule to 5% of its initial value [S1, unofficial].
*   **Data Augmentation:** 30% of each batch is replaced with ray-march shifted points for self-consistency supervision [S1, unofficial].
*   **Hardware:** Trained on a single NVIDIA A100 GPU in under an hour per object [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import math

class DDF:
    def __init__(self, num_levels=16, features_per_level=2, 
                 num_entries=2**19, base_resolution=16, growth_factor=1.5, 
                 mlp_width=64):
        """
        Initializes the Directed Distance Field.
        Uses a multiresolution hash grid for point encoding and sinusoidal bands for direction.
        """
        super().__init__()
        self.num_levels = num_levels
        self.features_per_level = features_per_level
        self.num_entries = num_entries
        self.base_resolution = base_resolution
        self.growth_factor = growth_factor
        
        # Initialize Hash Grid (simplified representation of tinycudann hash grid)
        # In practice, this uses CUDA kernels for efficient lookup.
        # Here we simulate the structure for clarity.
        self.hash_table = nn.Parameter(torch.zeros(num_levels, num_entries, features_per_level))
        
        # Initialize Sinusoidal Encoding for direction
        # 4 bands -> 8 features (sin and cos)
        self.num_dir_bands = 4
        self.dir_features = 2 * self.num_dir_bands
        
        # Initialize MLP
        # Input: features_per_level * num_levels + dir_features
        # Note: Hash grid typically samples and averages/concatenates features.
        # Assuming concatenation of all sampled features for this simplified model.
        input_dim = num_levels * features_per_level + self.dir_features
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, mlp_width),
            nn.ReLU(),
            nn.Linear(mllp_width, mlp_width),
            nn.ReLU(),
            nn.Linear(mlp_width, 2) # Output: t, xi
        )
        
    def encode_point(self, x):
        """
        Encodes point x using multiresolution hash grid.
        x: (N, 3) tensor of points.
        Returns: (N, num_levels * features_per_level) tensor.
        """
        # Normalize x to [0, 1] range within the bounding box
        # Assuming bounding box is [-1, 1] for simplicity, scale to [0, 1]
        x_norm = (x + 1.0) / 2.0
        
        features = []
        for level in range(self.num_levels):
            # Calculate resolution for this level
            resolution = self.base_resolution * (self.growth_factor ** level)
            
            # Quantize coordinates to grid indices
            indices = (x_norm * resolution).long()
            indices = torch.clamp(indices, 0, resolution - 1)
            
            # Hash indices to table entries
            # Simplified hash function: sum of coordinates modulo num_entries
            # Real implementation uses a more complex hash to avoid collisions
            hash_idx = (indices[:, 0] * 73856093 ^ 
                        indices[:, 1] * 19349663 ^ 
                        indices[:, 2] * 83492791) % self.num_entries
            
            # Gather features from hash table
            # Note: In reality, trilinear interpolation is used.
            # Here we use nearest neighbor for simplicity.
            level_features = self.hash_table[level, hash_idx]
            features.append(level_features)
            
        return torch.cat(features, dim=1)

    def encode_direction(self, d):
        """
        Encodes direction d using sinusoidal bands.
        d: (N, 3) tensor of unit vectors.
        Returns: (N, 2 * num_dir_bands) tensor.
        """
        frequencies = 2.0 ** torch.arange(self.num_dir_bands, device=d.device)
        # Apply frequencies to each component
        scaled_d = d.unsqueeze(1) * frequencies.unsqueeze(0).unsqueeze(0)
        # Compute sin and cos
        encoded = torch.cat([torch.sin(scaled_d), torch.cos(scaled_d)], dim=2)
        return encoded.view(encoded.shape[0], -1)

    def forward(self, x, d):
        """
        Forward pass of the DDF.
        x: (N, 3) ray origins.
        d: (N, 3) ray directions.
        Returns: (N, 2) tensor with [t, xi].
        """
        # Encode inputs
        x_feat = self.encode_point(x)
        d_feat = self.encode_direction(d)
        
        # Concatenate features
        combined_feat = torch.cat([x_feat, d_feat], dim=1)
        
        # Pass through MLP
        output = self.mlp(combined_feat)
        
        # Ensure t is positive and xi is in [0, 1]
        t = torch.relu(output[:, 0])
        xi = torch.sigmoid(output[:, 1])
        
        return torch.stack([t, xi], dim=1)

    def loss(self, pred, target_t, target_xi):
        """
        Computes the training loss.
        pred: (N, 2) tensor [t_pred, xi_pred].
        target_t: (N,) tensor of target distances.
        target_xi: (N,) tensor of target visibility (0 or 1).
        """
        t_pred = pred[:, 0]
        xi_pred = pred[:, 1]
        
        # Clamped L1 loss for distance
        # Clamp to box scale (assume box scale is 2.0 for [-1,1] box)
        box_scale = 2.0
        l1_loss = torch.clamp(torch.abs(t_pred - target_t), max=box_scale).mean()
        
        # BCE loss for visibility
        bce_loss = nn.functional.binary_cross_entropy(xi_pred, target_xi)
        
        # Weighted sum
        lambda_bce = 0.3
        total_loss = l1_loss + lambda_bce * bce_loss
        
        return total_loss

    def query_shadow(self, surface_point, light_direction, light_distance):
        """
        Queries if a point is in shadow.
        surface_point: (3,) tensor.
        light_direction: (3,) tensor, unit vector towards light.
        light_distance: float, distance to light source.
        Returns: bool, True if in shadow.
        """
        # Offset surface point slightly along normal to avoid self-intersection
        # Normal is not provided by DDF directly, assume it's passed or estimated
        # For this method, we just offset along the ray direction if normal is unknown
        # Or use a small epsilon in an arbitrary direction. 
        # Standard practice: offset along surface normal. 
        # Here, we assume the caller provides the offset point or we approximate.
        # Let's assume we offset along the light direction for simplicity in this oracle context,
        # though physically incorrect. A better approach is to have the normal.
        # Since DDF only takes x and d, we need the normal to offset correctly.
        # This is a limitation of the pure DDF query without normal info.
        # However, the paper says "offset it slightly along its normal".
        # We will assume the normal is available from the GS depth or another source.
        # For this pseudocode, we'll skip the normal offset and just query from the surface point.
        
        # Query DDF
        # x = surface_point, d = light_direction
        # Note: DDF expects batched inputs.
        t, xi = self(surface_point.unsqueeze(0), light_direction.unsqueeze(0))[0]
        
        # If hit distance is less than light distance, it's in shadow
        return (xi > 0.5) and (t < light_distance)

    def query_ao(self, surface_point, num_samples=16):
        """
        Queries ambient occlusion.
        surface_point: (3,) tensor.
        num_samples: int, number of directions to sample.
        Returns: float, AO value (0 to 1).
        """
        # Generate random directions in hemisphere
        # Assuming surface normal is available. If not, this is ambiguous.
        # Paper says "evaluate f along a set of directions over the hemisphere".
        # We assume normal is passed or estimated.
        # For this pseudocode, we generate random directions in a hemisphere around (0,0,1)
        # and assume the surface is oriented towards (0,0,1).
        
        directions = []
        for _ in range(num_samples):
            # Random point on sphere
            theta = torch.rand(1) * 2 * math.pi
            phi = torch.rand(1) * math.pi / 2 # Hemisphere
            x = torch.sin(phi) * torch.cos(theta)
            y = torch.sin(phi) * torch.sin(theta)
            z = torch.cos(phi)
            d = torch.tensor([x, y, z])
            directions.append(d)
            
        directions = torch.stack(directions)
        
        # Query DDF for all directions
        # x = surface_point, d = directions
        outputs = self(surface_point.unsqueeze(0).repeat(num_samples, 1), directions)
        xi_values = outputs[:, 1]
        
        # Average hit flag
        ao = xi_values.mean()
        
        return ao
```

### Edge Cases and Pitfalls
*   **Thin Features:** Supervising only with GS-rendered depth blurs thin parts (e.g., mug handles, animal legs) because narrow structures are averaged away in soft Gaussians. Clean distance supervision (from sphere-traced neural surfaces or ray-casted meshes) is required to recover thin geometry [S1, unofficial].
*   **Compact Objects:** For compact objects where shape Gaussian depth already captures the geometry, clean distance supervision may not help and can hurt if the sphere-traced point cloud is noisy, causing surface reconstruction to "fatten" the object [S1, unofficial].
*   **Learning from Images:** Learning directly from images (volume-rendering color loss) does not help recover thin parts. The path from color to distance output is weak because most sampled rays land on the background [S1, unofficial].
*   **Step-by-Step Tracing:** Supervising the trace step-by-step from images is unstable due to sequential gradient issues [S1, unofficial].
*   **Ambient Occlusion Accuracy:** Ambient occlusion (21.3 dB) is weaker than shadows (30.3 dB) because averaging many rays accumulates small per-ray errors [S1, unofficial].
*   **Ray Origin Bias:** The oracle is accurate only for ray origins it was trained on (on or near the surface). Rays starting far from any surface (e.g., ground plane below an object) may report occlusion too often [S1, unofficial].

## Operating characteristics

### Time and Memory Complexity
*   **Time Complexity:** Constant time per ray query, independent of the number of Gaussians $N$. Each query requires a single forward pass through the network [S1, unofficial].
*   **Memory Complexity:** Constant memory, approximately 52 MB, regardless of scene size [S1, unofficial]. This contrasts with BVH-over-Gaussians, which grows at 336 bytes per Gaussian [S1, unofficial].

### Measured Performance
*   **Speed vs. SDF:** The DDF is 26 to 72 times faster than sphere tracing an equivalent signed distance field (SDF) [S1, unofficial].
*   **Speed vs. BVH:**
    *   On small scenes (few thousand Gaussians), an RT-core BVH is faster per ray than the DDF [S1, unofficial].
    *   As scene size grows, BVH latency rises by ~9x from 5K to 1M Gaussians, while DDF latency remains flat [S1, unofficial].
    *   At real scene scales (hundreds of thousands to millions of Gaussians), the DDF becomes competitive or faster than RT-core BVH [S1, unofficial].
    *   With CUDA-fused kernels (tinycudann), the DDF is faster than RT-core BVH at 1M Gaussians (0.005 µs vs 0.009 µs per ray) [S1, unofficial].
*   **Speed vs. Rasterization:**
    *   For sparse queries (1K-10K rays), the DDF is 600+ times faster than re-rasterizing with gsplat [S1, unofficial].
    *   At a full frame (1M rays), the DDF ties rasterization (4.81 ms vs 4.45 ms) because rasterization is bound by frame buffer writing [S1, unofficial].
*   **Quality:**
    *   Reproduces reference ray-traced shadows at 30.3 dB and ambient occlusion at 21.3 dB across 142 objects and real captured scenes [S1, unofficial].
    *   Mesh-free oracle achieves 75.5% shadow-ray agreement, compared to 50.2% for frustum-only baseline and 94.8% for mesh-trained upper bound [S1, unofficial].
    *   Chamfer distance improves from 0.082 to 0.065 (21% drop) when using clean distance supervision instead of GS depth [S1, unofficial].

### Strengths and Limitations
*   **Strengths:**
    *   Constant time and memory, scaling well to large scenes.
    *   No mesh required in the pipeline.
    *   No dependence on RT-core hardware.
    *   Efficient for secondary rays (shadows, AO, GI).
*   **Limitations:**
    *   Ambient occlusion quality is lower than shadows due to error accumulation.
    *   Accuracy degrades for ray origins far from the training surface.
    *   Geometry quality depends on the supervision source; noisy neural surfaces can lead to "fattened" geometry.
    *   Not a smooth-surface generator; best used as a ray-query primitive [S1, unofficial].

## Background

### Origin and History
The Directed Distance Field (DDF) for Gaussian Splatting was introduced in the paper "Directed Distance Fields for Constant-Time Ray Queries on Gaussian Splatting" [S1, unofficial]. It builds on the multiresolution hash grid encoding technique from [8] (tinycudann) [S1, unofficial].

### Usage
The DDF is used as a secondary-ray oracle for global illumination (shadows and ambient occlusion) in 3D Gaussian Splatting renderers [S1, unofficial]. It enables mesh-free pipelines, differentiable queries for inverse rendering, and handling moving scenes [S1, unofficial].

## Sources

[S1] Directed Distance Fields for Constant-Time Ray Queries on Gaussian Splatting, https://arxiv.org/abs/2606.00817v1, fetched 2026-10-26 (unofficial)
