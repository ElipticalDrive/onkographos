# Lightning-NeRF Model Configuration

Also called: LightningNeRFModelConfig

## Overview
Lightning-NeRF is a configuration for neural radiance field training and rendering that decouples view-independent density prediction from view-dependent color prediction into separate, lightweight MLPs and utilizes a hash-based density grid for spatial acceleration [S1, unofficial]. It distinguishes itself from canonical NeRF by replacing the dense voxel grid with a sparse hash grid and reducing MLP hidden dimensions to 64 and 32 [S1, unofficial].

## How it works
### Inputs and Outputs
*   **Inputs:** 3D position $\mathbf{x}$, viewing direction $\mathbf{d}$, and optional appearance embedding $\mathbf{a}$ [S1, unofficial].
*   **Outputs:** Volume density $\sigma$ and RGB color $\mathbf{c}$ [S1, unofficial].

### Data Structures
The model relies on two primary hash-based data structures for spatial indexing, replacing the dense voxel grid of canonical NeRF:
1.  **Density Grid:**
    *   **Structure:** Log2-hashmap (dynamic hash table) [S1, unofficial].
    *   **Base Resolution:** `density_grid_base_res` (Default: 256) [S1, unofficial].
    *   **Hashmap Size:** `density_log2_hashmap_size` (Default: 24) [S1, unofficial].
    *   **Purpose:** Stores view-independent features used to predict density $\sigma$ [S1, unofficial].
2.  **Background Density Grid:**
    *   **Structure:** Log2-hashmap [S1, unofficial].
    *   **Resolution:** `bg_density_grid_res` (Default: 32) [S1, unofficial].
    *   **Hashmap Size:** `bg_density_log2_hashmap_size` (Default: 18) [S1, unofficial].
    *   **Purpose:** Handles background density estimation for open scenes [S1, unofficial].
3.  **Point Cloud:** Optional path `point_cloud_path` for initialization [S1, unofficial].

### Parameters
*   **Ray Marching:**
    *   `near_plane`: Start distance (Default: 0.01) [S1, unofficial].
    *   `far_plane`: End distance (Default: 6.0) [S1, unofficial].
    *   `cone_angle`: Ray divergence angle for adaptive sampling (Default: 0.004; 0.0 for blender scenes, 1./256 for real scenes) [S1, unofficial].
    *   `alpha_thre`: Opacity threshold for early ray termination (Default: 0.01) [S1, unofficial].
*   **Network Architecture:**
    *   `vi_mlp_num_layers`: Layers in View-Independent MLP (Default: 3) [S1, unofficial].
    *   `vi_mlp_hidden_size`: Hidden size of View-Independent MLP (Default: 64) [S1, unofficial].
    *   `vd_mlp_num_layers`: Layers in View-Dependent MLP (Default: 2) [S1, unofficial].
    *   `vd_mlp_hidden_size`: Hidden size of View-Dependent MLP (Default: 32) [S1, unofficial].
    *   `appearance_embedding_dim`: Dimension of appearance embedding (Default: 0) [S1, unofficial].
    *   `use_average_appearance_embedding`: Use average embedding for inference (Default: True) [S1, unofficial].
*   **Scene Configuration:**
    *   `background_color`: 'random', 'black', or 'white' (Default: 'random') [S1, unofficial].
    *   `frontal_axis`: Axis for background augmentation ('x' or 'y') (Default: 'x') [S1, unofficial].
    *   `init_density_value`: Initial density value for occupied regions (Default: 10.0) [S1, unofficial].

### Algorithm Steps
1.  Map input position $\mathbf{x}$ to the density grid using a hash function to retrieve view-independent features [S1, unofficial].
2.  Pass features through the View-Independent MLP (3 layers, 64 hidden units) to predict density $\sigma$ [S1, unofficial].
3.  Concatenate view-independent features with the positional encoding of $\mathbf{d}$ (27 dimensions) and optional appearance embedding $\mathbf{a}$ [S1, unofficial].
4.  Pass through the View-Dependent MLP (2 layers, 32 hidden units) to predict RGB color $\mathbf{c}$ [S1, unofficial].
5.  Sample points along the ray from `near_plane` to `far_plane` [S1, unofficial].
6.  If accumulated opacity exceeds `alpha_thre`, terminate early [S1, unofficial].
7.  If the ray exits the bounding box or `far_plane`, sample the background density grid or apply `background_color` [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

class HashGrid:
    def __init__(self, res, size):
        self.res = res
        self.size = size
        self.data = {}

    def query(self, x):
        x_int = (x * self.res).astype(np.int32)
        h = (x_int[0] * 73856093 ^ x_int[1] * 19349663 ^ x_int[2] * 83492791) & 0xFFFFFFFF
        idx = h % self.size
        if idx not in self.data:
            self.data[idx] = np.zeros(64)
        return self.data[idx]

class LightningNeRFModel:
    def __init__(self, config):
        self.near_plane = config.get('near_plane', 0.01)
        self.far_plane = config.get('far_plane', 6.0)
        self.cone_angle = config.get('cone_angle', 0.004)
        self.alpha_thre = config.get('alpha_thre', 0.01)
        self.vi_hidden = config.get('vi_mlp_hidden_size', 64)
        self.vd_hidden = config.get('vd_mlp_hidden_size', 32)
        self.appearance_dim = config.get('appearance_embedding_dim', 0)

        self.vi_weights = [
            np.random.randn(self.vi_hidden, self.vi_hidden),
            np.random.randn(self.vi_hidden, self.vi_hidden),
            np.random.randn(self.vi_hidden, 1)
        ]

        dir_enc_dim = 27
        color_input_dim = self.vi_hidden + dir_enc_dim + self.appearance_dim
        self.vd_weights = [
            np.random.randn(color_input_dim, self.vd_hidden),
            np.random.randn(self.vd_hidden, 3)
        ]

        self.density_grid = HashGrid(res=256, size=24)
        self.bg_density_grid = HashGrid(res=32, size=18)

    def positional_encoding(self, p, max_freq):
        freq_bands = 2.0 ** np.arange(max_freq)
        return np.concatenate([np.sin(np.pi * freq_bands * p), np.cos(np.pi * freq_bands * p)])

    def forward(self, x, d, a=None):
        vi_features = self.density_grid.query(x)
        h = vi_features
        for w in self.vi_weights[:-1]:
            h = np.maximum(0, h @ w)
        sigma = h @ self.vi_weights[-1]

        d_enc = self.positional_encoding(d, 4)
        color_input = np.concatenate([vi_features, d_enc], axis=-1)
        if a is not None:
            color_input = np.concatenate([color_input, a], axis=-1)

        h_color = color_input @ self.vd_weights[0]
        h_color = np.maximum(0, h_color)
        rgb = h_color @ self.vd_weights[1]
        return sigma, rgb

    def ray_march(self, ray_origin, ray_direction):
        num_samples = 64
        t = np.linspace(self.near_plane, self.far_plane, num_samples)
        points = ray_origin + ray_direction * t[:, np.newaxis]
        sigmas, rgbs = [], []
        for p in points:
            s, c = self.forward(p, ray_direction)
            sigmas.append(s)
            rgbs.append(c)
        sigmas = np.array(sigmas).flatten()
        rgbs = np.array(rgbs)
        alphas = 1.0 - np.exp(-sigmas * (self.far_plane - self.near_plane) / num_samples)
        transmittance = np.cumprod(1.0 - alphas)
        weights = alphas * np.concatenate([[1.0], transmittance[:-1]])
        color = np.sum(weights[:, np.newaxis] * rgbs, axis=0)
        return color
```

### Edge Cases and Pitfalls
*   **Cone Angle:** Should be 0.0 for synthetic scenes (e.g., Blender) and 1./256 for real-world scenes (e.g., KITTI, Argoverse) [S1, unofficial].
*   **Background Augmentation:** The `frontal_axis` parameter determines the orientation for generating background points; can be 'x' or 'y' [S1, unofficial].
*   **Initialization:** The `init_density_value` sets the initial density for occupied regions and defaults to 10.0 [S1, unofficial].

## Operating characteristics
*   **Time and memory complexity:** Not given in the sources.
*   **Measured performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths and limitations:** Not given in the sources.
*   **When to use it:** Not given in the sources.

## Background
Lightning-NeRF is implemented within the Nerfstudio ecosystem and described as providing efficient training and rendering for autonomous driving datasets [S1, unofficial]. It adapts hash encoding techniques for a dual-MLP architecture tailored for real-world scenes [S1, unofficial].

## Sources
[S1] Lightning-NeRF GitHub Repository, https://github.com/VISION-SJTU/Lightning-NeRF, fetched 2026-10-29 (unofficial)
