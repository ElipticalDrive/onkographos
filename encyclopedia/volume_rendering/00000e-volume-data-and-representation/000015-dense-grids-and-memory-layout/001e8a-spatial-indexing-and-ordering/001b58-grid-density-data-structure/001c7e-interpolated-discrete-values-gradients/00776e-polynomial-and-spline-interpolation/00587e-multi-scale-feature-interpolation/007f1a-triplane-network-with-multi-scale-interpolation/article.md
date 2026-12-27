# Triplane Network with Multi-Scale Interpolation

Also called: Tri-Plane Network, Triplane MLP

## Overview
A neural network architecture that represents a 3D volume using a set of learnable 2D planes (tri-planes) indexed by coordinate combinations [S1, unofficial]. It interpolates features from these planes at query points and passes them through MLPs to predict opacity and spherical harmonic coefficients for view-dependent rendering [S1, unofficial].

## How it works
**Inputs:**
- Query point coordinates $\mathbf{x} \in \mathbb{R}^{in\_dim}$ (typically 3D) [S1, unofficial].
- View direction $\mathbf{v} \in \mathbb{R}^{in\_dim}$ [S2, unofficial].
- Spatial bounds tensor $\mathbf{B} \in \mathbb{R}^{2 \times in\_dim}$ defining the canonical volume [S2, unofficial].

**Outputs:**
- Opacity $\alpha \in [0, 1]$ [S1, unofficial].
- Spherical Harmonic (SH) coefficients for color prediction [S1, unofficial].

**Data Structures:**
1.  **Triplane Grids:** A list of `nn.ParameterList` objects, one per scale level [S1, unofficial].
    -   Each `ParameterList` contains tensors for every combination of `grid_dim` axes from `in_dim` [S1, unofficial].
    -   For `grid_dim=2` and `in_dim=3`, there are $\binom{3}{2}=3$ planes (XY, XZ, YZ) [S1, unofficial].
    -   Each plane tensor has shape `[1, out_dim, res_z, res_y]` (axes reversed relative to the combination) [S1, unofficial].
2.  **MLPs:**
    -   `opacity_net`: Predicts opacity and geometric features.
    -   `shs_net`: Predicts SH coefficients.
    -   `shs_dc_net`: Predicts DC SH coefficients.
    -   `shs_rest_net`: Predicts rest SH coefficients.
    -   MLP Structure: `num_layers` linear layers with input dim `dim_in`, hidden dim `dim_hidden`, output dim `dim_out` [S1, unofficial]. Bias is `False` [S1, unofficial]. Activation is ReLU for hidden layers, and Sigmoid for the last layer if `mlptype=='opacity'`, else ReLU [S1, unofficial]. If `mlptype=='opacity'`, returns `(sigmoid_output, rest_output)` [S1, unofficial].

**Parameters:**
-   `grid_dim`: Dimensionality of the grid for interpolation. Typically 2 [S1, unofficial].
-   `in_dim`: Dimensionality of the input coordinate space. Must match the length of `base_resolution` [S1, unofficial].
-   `out_dim`: Feature dimension of each plane coefficient tensor [S1, unofficial].
-   `resolution`: List of resolutions for the triplanes. Typical value: `[128, 128, 128]` [S2, unofficial]. Base resolution default: `[64, 64, 64]` [S1, unofficial].
-   `a, b`: Bounds for uniform initialization of plane coefficients. Default `a=0.1`, `b=0.5` [S1, unofficial]. Typical values: `a=-0.1`, `b=0.1` [S2, unofficial].
-   `sh_degree`: Degree of spherical harmonics.
-   `shs_coefs`: Number of spherical harmonic coefficients, calculated as $(sh\_degree + 1)^2$ [S1, unofficial].
-   `shs_out_dim`: Output dimension for the SH network, calculated as $3 \times ((shs\_coefs) - 1) + 3$ [S1, unofficial].

**Algorithm Steps:**

1.  **Initialization:**
    -   Generate all combinations of axes using `itertools.combinations(range(in_dim), grid_dim)` [S1, unofficial].
    -   For each combination, create a parameter tensor with shape `[1, out_dim, resolution[reversed_axes]]` [S1, unofficial].
    -   Initialize tensor values uniformly between `a` and `b` [S1, unofficial].
    -   Repeat for each scale level, calculating resolution per scale [S2, unofficial].

2.  **Forward Pass - Interpolation:**
    -   Normalize input coordinates $\mathbf{x}$ to $[-1, 1]$ using spatial bounds [S2, unofficial].
    -   For each query point, iterate through each scale level in the triplane [S1, unofficial].
    -   For each scale, iterate through each plane combination [S1, unofficial].
    -   Extract the relevant feature slice from the plane using `grid_sample_wrapper` [S1, unofficial].
    -   Perform a product reduction across all planes for that point to get the interpolated space feature for this scale [S1, unofficial].

3.  **Forward Pass - Feature Aggregation:**
    -   If `concat_f` is True, concatenate features from all scales along `dim=1` [S1, unofficial].
    -   Otherwise, sum them [S1, unofficial].

4.  **Forward Pass - Opacity Prediction:**
    -   Pass canonical features through `opacity_net` MLP [S1, unofficial].
    -   Apply sigmoid to the first output channel to get opacity [S1, unofficial].
    -   The remaining channels are geometric features [S1, unofficial].

5.  **Forward Pass - Color Prediction:**
    -   Concatenate geometric features and view directions [S1, unofficial].
    -   Pass through `shs_net` MLP [S1, unofficial].
    -   Split output into DC coefficients (via `shs_dc_net`) and rest coefficients (via `shs_rest_net`) [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import itertools

class TriPlaneNetwork(nn.Module):
    def __init__(self, in_dim=3, grid_dim=2, out_dim=64, resolution=[[64, 64, 64], [128, 128, 128]], 
                 a=0.1, b=0.5, sh_degree=3, concat_f=True, spatial_bounds=None):
        super().__init__()
        self.in_dim = in_dim
        self.grid_dim = grid_dim
        self.out_dim = out_dim
        self.resolution = resolution
        self.concat_f = concat_f
        self.spatial_bounds = spatial_bounds if spatial_bounds is not None else torch.tensor([[-1.0]*in_dim, [1.0]*in_dim])
        
        self.shs_coefs = (sh_degree + 1) ** 2
        self.shs_out_dim = 3 * (self.shs_coefs - 1) + 3
        
        self.triplanes = nn.ModuleList()
        self._init_triplanes()
        
        self.opacity_net = MLP(dim_in=out_dim, dim_hidden=128, dim_out=out_dim + 1, mlptype='opacity')
        self.shs_net = MLP(dim_in=out_dim + in_dim, dim_hidden=128, dim_out=self.shs_out_dim, mlptype='sh')
        self.shs_dc_net = MLP(dim_in=out_dim + in_dim, dim_hidden=128, dim_out=3, mlptype='sh')
        self.shs_rest_net = MLP(dim_in=out_dim + in_dim, dim_hidden=128, dim_out=self.shs_out_dim - 3, mlptype='sh')

    def _init_triplanes(self):
        axes_combinations = list(itertools.combinations(range(self.in_dim), self.grid_dim))
        for res in self.resolution:
            triplane_params = nn.ParameterList()
            for combo in axes_combinations:
                res_combo = [res[i] for i in combo]
                res_tensor_spatial = res_combo[::-1]
                plane_tensor = nn.Parameter(torch.empty(1, self.out_dim, *res_tensor_spatial))
                nn.init.uniform_(plane_tensor, self.a, self.b)
                triplane_params.append(plane_tensor)
            self.triplanes.append(triplane_params)

    def forward(self, x, v):
        N = x.shape[0]
        x_norm = (x - self.spatial_bounds[0]) / (self.spatial_bounds[1] - self.spatial_bounds[0]) * 2 - 1
        
        all_scale_features = []
        axes_combinations = list(itertools.combinations(range(self.in_dim), self.grid_dim))
        
        for triplane_params in self.triplanes:
            scale_features = None
            for i, plane_tensor in enumerate(triplane_params):
                combo = axes_combinations[i]
                x_proj = x_norm[:, list(combo)]
                grid = x_proj.unsqueeze(1).unsqueeze(1)
                sampled = F.grid_sample(plane_tensor, grid, align_corners=True).squeeze(-1).squeeze(-1)
                if scale_features is None:
                    scale_features = sampled
                else:
                    scale_features = scale_features * sampled
            all_scale_features.append(scale_features)
            
        if self.concat_f:
            canonical_features = torch.cat(all_scale_features, dim=1)
        else:
            canonical_features = torch.sum(torch.stack(all_scale_features, dim=0), dim=0)
            
        opacity_output = self.opacity_net(canonical_features)
        alpha = torch.sigmoid(opacity_output[:, 0:1])
        geo_features = opacity_output[:, 1:]
        
        view_concat = torch.cat([geo_features, v], dim=1)
        shs_dc_coeffs = self.shs_dc_net(view_concat)
        shs_rest_coeffs = self.shs_rest_net(view_concat)
        
        return alpha, shs_dc_coeffs, shs_rest_coeffs

class MLP(nn.Module):
    def __init__(self, dim_in, dim_hidden, dim_out, num_layers=2, mlptype='sh'):
        super().__init__()
        layers = []
        for i in range(num_layers):
            in_d = dim_in if i == 0 else dim_hidden
            out_d = dim_out if i == num_layers - 1 else dim_hidden
            layers.append(nn.Linear(in_d, out_d, bias=False))
            if i < num_layers - 1:
                layers.append(nn.ReLU())
            else:
                if mlptype == 'opacity':
                    pass
                else:
                    layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)
        self.mlptype = mlptype
        
    def forward(self, x):
        out = self.net(x)
        if self.mlptype == 'opacity':
            return torch.sigmoid(out[:, 0:1]), out[:, 1:]
        return out
```

**Edge Cases and Pitfalls:**
-   **Precision:** Grid sampling requires careful normalization of coordinates to the $[-1, 1]$ range expected by `grid_sample` [G]. Out-of-bounds coordinates should be handled with appropriate padding modes (e.g., 'zeros') to avoid NaNs or artifacts [G].
-   **Boundaries:** The uniform initialization bounds `a` and `b` affect the initial feature magnitude [S1, unofficial]. Incorrect bounds may lead to slow convergence or vanishing/exploding gradients [G].
-   **Degenerate Input:** If `grid_dim` does not match `in_dim` or `resolution` dimensions, the tensor shapes will mismatch [S1, unofficial]. Ensure `in_dim` matches the length of `base_resolution` [S1, unofficial].

## Subtopics

### Multi-Scale Triplane
-   **What it is:** An extension of the single-resolution triplane that uses multiple resolution levels (scales) to capture features at different granularities [S2, unofficial].
-   **What sets it apart:** Combines coarse and fine details by aggregating features from different scales, whereas single-resolution triplanes only capture one level of detail [G].
-   **When to choose:** When the scene contains both large-scale structures and fine details that cannot be captured by a single resolution [G].
-   **Link:** [Multi-scale Feature Interpolation](16183-multi-scale-feature-interpolation.md)

## Operating characteristics
-   **Time Complexity:** Linear with respect to the number of query points and the number of scales and planes [G]. Each query point requires sampling from $3 \times S$ planes (for 3D space and 2D planes), where $S$ is the number of scales [G].
-   **Memory Complexity:** Proportional to the sum of the sizes of all triplane tensors across all scales [G]. For $S$ scales and resolution $R$, memory is $O(S \times 3 \times out\_dim \times R^2)$ [G].
-   **Measured Performance:** Not given in the sources [S1, S2, unofficial].
-   **Scaling:** Scales well with the number of query points but memory usage grows quadratically with resolution and linearly with the number of scales [G].
-   **Strengths:** Efficient representation of 3D geometry using 2D planes; view-dependent rendering via SH coefficients; multi-scale features improve detail capture [S1, unofficial].
-   **Limitations:** Memory intensive for high resolutions and multiple scales; interpolation artifacts may occur at boundaries or with coarse resolutions [G].
-   **When to use:** NeRF-like rendering tasks where memory efficiency and view-dependent effects are important [G].
-   **When not:** When real-time performance is critical and memory is constrained, or when the scene is very large and requires hierarchical structures [G].

## Background
The Triplane Network architecture was introduced in the context of neural radiance fields (NeRF) and 3D Gaussian Splatting variants to provide a compact and efficient representation of 3D scenes [S1, unofficial]. It leverages the efficiency of 2D convolutions and interpolation by projecting 3D coordinates onto 2D planes [S1, unofficial]. The multi-scale extension allows for capturing multi-resolution features, improving the quality of the rendered output [S2, unofficial]. The specific implementation details, including the initialization bounds and SH coefficient calculations, are derived from the `gaussian-head` repository [S1, unofficial].

## Sources
[S1] chiehwangs/gaussian-head, https://github.com/chiehwangs/gaussian-head, fetched 2026-11-03 (unofficial)
[S2] ant-research/TensorialGaussianAvatar, https://github.com/ant-research/TensorialGaussianAvatar, fetched 2026-11-03 (unofficial)
