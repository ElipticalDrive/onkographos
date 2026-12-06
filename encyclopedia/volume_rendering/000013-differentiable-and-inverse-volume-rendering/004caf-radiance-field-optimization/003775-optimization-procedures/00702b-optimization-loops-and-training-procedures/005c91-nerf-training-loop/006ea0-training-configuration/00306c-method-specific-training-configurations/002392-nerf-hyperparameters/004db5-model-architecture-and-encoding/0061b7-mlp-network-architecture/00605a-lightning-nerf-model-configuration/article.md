# Lightning-NeRF Model Configuration

Also called: LightningNeRFModelConfig

## Overview
The Lightning-NeRF model configuration defines the hyperparameters for a neural radiance field optimized for efficient training and rendering, particularly in autonomous driving scenarios [S1, unofficial]. It distinguishes itself from standard NeRF implementations by integrating a hash-based density grid for spatial encoding and specific initialization strategies derived from point clouds, enabling faster convergence and reduced memory footprint compared to dense voxel grids [S1, unofficial].

## How it works
The configuration specifies the architecture of the view-independent (density) and view-dependent (color) multi-layer perceptrons (MLPs), the raymarching parameters, and the optimizer schedules for the neural fields [S1, unofficial].

### Inputs and Outputs
*   **Inputs**: Camera poses, images, optional point cloud for initialization, and hyperparameter configuration object.
*   **Outputs**: Rendered RGB images and depth maps via differentiable volume rendering.

### Data Structures and Layouts
The model relies on two primary hash maps for spatial encoding, defined by their base resolutions and log2 sizes [S1, unofficial]:
1.  **Density Grid**:
    *   `density_grid_base_res`: Base resolution (Default: 256).
    *   `density_log2_hashmap_size`: Log2 size of the hash table (Default: 24).
2.  **Background Density Grid**:
    *   `bg_density_grid_res`: Base resolution (Default: 32).
    *   `bg_density_log2_hashmap_size`: Log2 size of the hash table (Default: 18).

The MLP architectures are defined by layer counts and hidden sizes [S1, unofficial]:
*   **View-Independent (VI) MLP**:
    *   `vi_mlp_num_layers`: Number of layers (Default: 3).
    *   `vi_mlp_hidden_size`: Hidden dimension (Default: 64).
*   **View-Dependent (VD) MLP**:
    *   `vd_mlp_num_layers`: Number of layers (Default: 2).
    *   `vd_mlp_hidden_size`: Hidden dimension (Default: 32).

### Parameters and Settings
*   **Raymarching**:
    *   `near_plane`: Start distance along the ray (Default: 0.01).
    *   `far_plane`: Stop distance along the ray (Default: 6.0).
    *   `cone_angle`: Cone angle for adaptive sampling (Default: 0.004). Note: Should be 0.0 for synthetic blender scenes [S1, unofficial].
    *   `alpha_thre`: Opacity threshold for skipping empty space (Default: 0.01).
*   **Initialization**:
    *   `point_cloud_path`: Path to a `.ply` file for initializing the scene geometry [S1, unofficial].
    *   `init_density_value`: Initial density value for occupied regions in the density grid (Default: 10.0).
    *   `frontal_axis`: Axis ('x' or 'y') used for creating background augmentation points (Default: 'x') [S1, unofficial].
*   **Appearance**:
    *   `appearance_embedding_dim`: Dimension of the appearance embedding. Set to 0 to disable (Default: 0).
    *   `use_average_appearance_embedding`: Use average embedding for inference if enabled (Default: True).
    *   `background_color`: Background color mode: 'random', 'black', or 'white' (Default: 'random').
*   **Rendering**:
    *   `eval_num_rays_per_chunk`: Number of rays processed per chunk during evaluation (Default: $2^{17}$) [S1, unofficial].

### Pseudocode
The following Python-like pseudocode illustrates the configuration object structure and the initialization logic for the density grid based on the provided parameters [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class LightningNeRFModelConfig:
    def __init__(self):
        # Raymarching parameters
        self.near_plane = 0.01
        self.far_plane = 6.0
        self.cone_angle = 0.004
        self.alpha_thre = 0.01
        
        # MLP Architecture
        self.vi_mlp_num_layers = 3
        self.vi_mlp_hidden_size = 64
        self.vd_mlp_num_layers = 2
        self.vd_mlp_hidden_size = 32
        
        # Hash Grid Parameters
        self.density_grid_base_res = 256
        self.density_log2_hashmap_size = 24
        self.bg_density_grid_res = 32
        self.bg_density_log2_hashmap_size = 18
        
        # Appearance and Background
        self.appearance_embedding_dim = 0
        self.use_average_appearance_embedding = True
        self.background_color = 'random'
        
        # Initialization
        self.point_cloud_path = None
        self.frontal_axis = 'x'
        self.init_density_value = 10.0
        
        # Rendering
        self.eval_num_rays_per_chunk = 1 << 17

    def initialize_density_grid(self, point_cloud):
        """
        Initializes the density grid using the provided point cloud.
        Clips z-axis to -5m for autonomous driving scenes to avoid underground space.
        """
        if self.point_cloud_path is not None:
            # Load point cloud
            points = load_point_cloud(self.point_cloud_path)
            
            # Clip height (z-axis) to avoid underground areas
            # [G] Specific to Argoverse2/KITTI-360 scenes as noted in source
            points = clip_z_axis(points, min_z=-5.0)
            
            # Initialize density values
            # The density grid is populated using the hash map structure
            # defined by density_grid_base_res and density_log2_hashmap_size
            for point in points:
                hash_index = compute_hash(point, self.density_grid_base_res, self.density_log2_hashmap_size)
                set_density(hash_index, self.init_density_value)
        else:
            # [G] If no point cloud is provided, initialize with zeros or uniform low density
            pass

    def get_optimizer_config(self):
        """
        Returns the optimizer configuration for the different network components.
        """
        return {
            "den_encoder": {
                "optimizer": RAdamOptimizerConfig(lr=1.0),
                "scheduler": ExponentialDecaySchedulerConfig(
                    warmup_steps=10,
                    ramp="linear",
                    lr_final=0.01,
                    max_steps=10_000
                )
            },
            "col_encoder": {
                "optimizer": RAdamOptimizerConfig(lr=1.0),
                "scheduler": ExponentialDecaySchedulerConfig(
                    warmup_steps=10,
                    ramp="linear",
                    lr_final=0.01,
                    max_steps=10_000
                )
            },
            "network": {
                "optimizer": AdamOptimizerConfig(lr=1e-2, eps=1e-15),
                "scheduler": ExponentialDecaySchedulerConfig(
                    lr_final=0.0001,
                    max_steps=30_000
                )
            }
        }
```

### Edge Cases and Pitfalls
*   **Cone Angle**: Setting `cone_angle` to 0.0 is required for synthetic Blender scenes, while real-world scenes (e.g., KITTI-360) require a non-zero value (default 0.004) [S1, unofficial].
*   **Z-Axis Clipping**: In autonomous driving datasets like Argoverse2, the view frustum height (z-axis) must be clipped to a minimum of -5m to prevent wasting computational space on underground areas [S1, unofficial].
*   **Appearance Embedding**: If `appearance_embedding_dim` is 0, appearance variation is disabled. If `use_average_appearance_embedding` is True, the average embedding is used during inference to stabilize results [S1, unofficial].

## Operating characteristics
*   **Memory**: Uses hash-based grids (`density_log2_hashmap_size` 24, `bg_density_log2_hashmap_size` 18) which are more memory-efficient than dense voxel grids [S1, unofficial].
*   **Speed**: Optimized for fast training and rendering, leveraging the hash grid for efficient spatial lookups [S1, unofficial].
*   **Scalability**: The configuration supports large-scale scenes typical in autonomous driving (KITTI-360, Argoverse2) through point cloud initialization and background augmentation [S1, unofficial].
*   **Limitations**: The method is tailored for specific datasets and may require tuning of `cone_angle` and `frontal_axis` for different scene types [S1, unofficial].

## Background
Lightning-NeRF was developed by VISION-SJTU to address the computational costs of traditional NeRF methods in large-scale, real-world scenarios [S1, unofficial]. It integrates hash-based encoding and efficient training loops to enable real-time rendering and rapid convergence [S1, unofficial]. The method is particularly noted for its application in autonomous driving datasets such as KITTI-360 and Argoverse2 [S1, unofficial].

## Sources
[S1] Lightning-NeRF, https://github.com/VISION-SJTU/Lightning-NeRF, fetched 2026-10-29 (unofficial)
