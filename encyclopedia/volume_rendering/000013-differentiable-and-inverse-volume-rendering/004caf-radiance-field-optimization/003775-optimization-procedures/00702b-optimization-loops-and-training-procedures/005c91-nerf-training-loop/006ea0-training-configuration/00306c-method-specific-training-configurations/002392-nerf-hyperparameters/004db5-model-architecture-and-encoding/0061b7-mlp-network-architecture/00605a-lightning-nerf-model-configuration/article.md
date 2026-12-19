# Lightning-NeRF Model Configuration

Also called: LightningNeRFModelConfig

## Overview
The Lightning-NeRF model configuration defines the hyperparameters for the neural network architecture and rendering settings of the Lightning-NeRF method [S1, unofficial]. It specifies MLP dimensions, density grid resolutions, raymarching bounds, and optimization schedules for training [S1, unofficial].

## How it works
### Inputs and Outputs
*   **Inputs**: Hyperparameter values defining the network architecture, raymarching bounds, and optimization schedules [S1, unofficial].
*   **Outputs**: A configured model instance ready for training and differentiable volume rendering [S1, unofficial].

### Data Structures and Layouts
The configuration is structured as a class inheriting from `LightningNeRFModelConfig` [S1, unofficial]. Key fields include:
*   `near_plane`: Float. Distance along the ray to start sampling. Default: `0.01` [S1, unofficial].
*   `far_plane`: Float. Distance along the ray to stop sampling. Default: `6.0` [S1, unofficial].
*   `vi_mlp_num_layers`: Int. Number of layers in the view-independent MLP. Default: `3` [S1, unofficial].
*   `vi_mlp_hidden_size`: Int. Hidden size for the view-independent MLP. Default: `64` [S1, unofficial].
*   `vd_mlp_num_layers`: Int. Number of layers in the view-dependent MLP. Default: `2` [S1, unofficial].
*   `vd_mlp_hidden_size`: Int. Hidden size for the view-dependent MLP. Default: `32` [S1, unofficial].
*   `appearance_embedding_dim`: Int. Dimension of appearance embedding. Set to `0` to disable. Default: `0` [S1, unofficial].
*   `use_average_appearance_embedding`: Bool. Whether to use average appearance embedding or zeros for inference. Default: `True` [S1, unofficial].
*   `background_color`: String. Background color as RGB, can be `'random'`, `'black'`, or `'white'`. Default: `'random'` [S1, unofficial].
*   `alpha_thre`: Float. Threshold for opacity skipping. Default: `0.01` [S1, unofficial].
*   `cone_angle`: Float. Cone angle for raymarching. Default: `0.004` [S1, unofficial].
*   `point_cloud_path`: String or None. Optional path to a point cloud for initialization [S1, unofficial].
*   `frontal_axis`: String. Frontal axis for the scene bounding box, used for creating background augmentation points. Can be `'x'` or `'y'`. Default: `'x'` [S1, unofficial].
*   `init_density_value`: Float. Initial density value for occupied regions in the density grid. Default: `10.0` [S1, unofficial].
*   `density_grid_base_res`: Int. Base resolution for the density grid. Default: `256` [S1, unofficial].
*   `density_log2_hashmap_size`: Int. Log2 size of the density hashmap. Default: `24` [S1, unofficial].
*   `bg_density_grid_res`: Int. Resolution of the background density grid. Default: `32` [S1, unofficial].
*   `bg_density_log2_hashmap_size`: Int. Log2 size of the background density hashmap. Default: `18` [S1, unofficial].

### Numbered Steps
1.  Initialize raymarching bounds using `near_plane` and `far_plane` to define the sampling interval along each ray [S1, unofficial].
2.  Configure view-independent and view-dependent MLPs using `vi_mlp_num_layers`, `vi_mlp_hidden_size`, `vd_mlp_num_layers`, and `vd_mlp_hidden_size` [S1, unofficial].
3.  Initialize density grids using `density_grid_base_res`, `density_log2_hashmap_size`, `bg_density_grid_res`, and `bg_density_log2_hashmap_size` [S1, unofficial].
4.  Set the initial density value for occupied regions to `init_density_value` [S1, unofficial].
5.  Configure appearance embedding if `appearance_embedding_dim > 0`, and set `use_average_appearance_embedding` for inference behavior [S1, unofficial].
6.  Set background compositing mode via `background_color` [S1, unofficial].
7.  Apply raymarching constraints using `cone_angle` [S1, unofficial].
8.  Configure optimizers (`den_encoder`, `col_encoder`, `network`) with learning rates and exponential decay schedulers as defined in the parent training configuration [S1, unofficial].

### Formulas
*   **Ray Sampling Interval**: $[t_{\text{near}}, t_{\text{far}}]$ where $t_{\text{near}} = \text{near\_plane}$ and $t_{\text{far}} = \text{far\_plane}$ [S1, unofficial].
*   **Cone Angle Constraint**: $\theta = \text{cone\_angle}$, typically $0.0$ for synthetic scenes or $1/256$ for real scenes [S1, unofficial].
*   **Opacity Skipping**: Rays are skipped if accumulated opacity $\alpha < \text{alpha\_thre}$ [S1, unofficial].

### Parameters with Typical Values
*   `near_plane`: 0.01 [S1, unofficial]
*   `far_plane`: 6.0 [S1, unofficial]
*   `vi_mlp_num_layers`: 3 [S1, unofficial]
*   `vi_mlp_hidden_size`: 64 [S1, unofficial]
*   `vd_mlp_num_layers`: 2 [S1, unofficial]
*   `vd_mlp_hidden_size`: 32 [S1, unofficial]
*   `appearance_embedding_dim`: 0 [S1, unofficial]
*   `use_average_appearance_embedding`: True [S1, unofficial]
*   `background_color`: 'random' [S1, unofficial]
*   `alpha_thre`: 0.01 [S1, unofficial]
*   `cone_angle`: 0.004 [S1, unofficial]
*   `frontal_axis`: 'x' [S1, unofficial]
*   `init_density_value`: 10.0 [S1, unofficial]
*   `density_grid_base_res`: 256 [S1, unofficial]
*   `density_log2_hashmap_size`: 24 [S1, unofficial]
*   `bg_density_grid_res`: 32 [S1, unofficial]
*   `bg_density_log2_hashmap_size`: 18 [S1, unofficial]

### Edge Cases and Pitfalls
*   **Synthetic vs. Real Scenes**: The `cone_angle` parameter must be set to `0.0` for synthetic blender scenes but to `1./256` for real-world scenes [S1, unofficial].
*   **Underground Clipping**: When calculating the foreground region from camera information, the height (z-axis) of the view frustums should be clipped to a minimum value of $-5\text{m}$ in the world coordinate to avoid wasting space on underground areas [S1, unofficial].
*   **Appearance Embedding**: Setting `appearance_embedding_dim` to `0` disables the feature, which is the default configuration [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class HashGrid:
    def __init__(self, res: int, log2_hashmap_size: int):
        self.res = res
        self.log2_hashmap_size = log2_hashmap_size

class MLP:
    def __init__(self, num_layers: int, hidden_size: int):
        self.num_layers = num_layers
        self.hidden_size = hidden_size

class Embedding:
    def __init__(self, dim: int):
        self.dim = dim

class LightningNeRFModelConfig:
    def __init__(
        self,
        near_plane: float = 0.01,
        far_plane: float = 6.0,
        vi_mlp_num_layers: int = 3,
        vi_mlp_hidden_size: int = 64,
        vd_mlp_num_layers: int = 2,
        vd_mlp_hidden_size: int = 32,
        appearance_embedding_dim: int = 0,
        use_average_appearance_embedding: bool = True,
        background_color: str = 'random',
        alpha_thre: float = 0.01,
        cone_angle: float = 0.004,
        point_cloud_path: str = None,
        frontal_axis: str = 'x',
        init_density_value: float = 10.0,
        density_grid_base_res: int = 256,
        density_log2_hashmap_size: int = 24,
        bg_density_grid_res: int = 32,
        bg_density_log2_hashmap_size: int = 18
    ):
        self.near_plane = near_plane
        self.far_plane = far_plane
        self.vi_mlp_num_layers = vi_mlp_num_layers
        self.vi_mlp_hidden_size = vi_mlp_hidden_size
        self.vd_mlp_num_layers = vd_mlp_num_layers
        self.vd_mlp_hidden_size = vd_mlp_hidden_size
        self.appearance_embedding_dim = appearance_embedding_dim
        self.use_average_appearance_embedding = use_average_appearance_embedding
        self.background_color = background_color
        self.alpha_thre = alpha_thre
        self.cone_angle = cone_angle
        self.point_cloud_path = point_cloud_path
        self.frontal_axis = frontal_axis
        self.init_density_value = init_density_value
        self.density_grid_base_res = density_grid_base_res
        self.density_log2_hashmap_size = density_log2_hashmap_size
        self.bg_density_grid_res = bg_density_grid_res
        self.bg_density_log2_hashmap_size = bg_density_log2_hashmap_size

    def initialize_model(self):
        density_grid = HashGrid(res=self.density_grid_base_res, log2_hashmap_size=self.density_log2_hashmap_size)
        bg_density_grid = HashGrid(res=self.bg_density_grid_res, log2_hashmap_size=self.bg_density_log2_hashmap_size)
        vi_mlp = MLP(num_layers=self.vi_mlp_num_layers, hidden_size=self.vi_mlp_hidden_size)
        vd_mlp = MLP(num_layers=self.vd_mlp_num_layers, hidden_size=self.vd_mlp_hidden_size)
        appearance_embedding = Embedding(dim=self.appearance_embedding_dim) if self.appearance_embedding_dim > 0 else None
        return {
            'density_grid': density_grid,
            'bg_density_grid': bg_density_grid,
            'vi_mlp': vi_mlp,
            'vd_mlp': vd_mlp,
            'appearance_embedding': appearance_embedding
        }
```

## Operating characteristics
*   **Time Complexity**: Not given in the sources [S1, unofficial].
*   **Memory Complexity**: Not given in the sources [S1, unofficial].
*   **Measured Performance**: Optimized for autonomous driving scenes such as KITTI-360 [S1, unofficial].
*   **Strengths**: Efficient training and rendering configuration for large-scale scenes [S1, unofficial].
*   **Limitations**: Requires specific tuning for synthetic scenes via the `cone_angle` parameter [S1, unofficial].
*   **When to Use**: Large-scale outdoor scenes and autonomous driving datasets [S1, unofficial].
*   **When Not to Use**: Simple synthetic scenes where standard configurations suffice, or scenes with significant underground components requiring manual clipping [S1, unofficial].

## Background
The method originates from the Lightning-NeRF repository [S1, unofficial]. Specific historical development details and developer attribution are not given in the sources [S1, unofficial].

## Sources
[S1] https://github.com/VISION-SJTU/Lightning-NeRF, fetched 2026-10-29 (unofficial)
