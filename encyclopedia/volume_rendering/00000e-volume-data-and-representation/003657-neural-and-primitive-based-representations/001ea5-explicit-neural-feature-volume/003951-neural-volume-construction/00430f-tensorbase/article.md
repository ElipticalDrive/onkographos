# TensorBase

Also called: Tensor-based volume rendering base class [S1, unofficial]

## Overview
TensorBase is a base class for tensor-based volume rendering that manages the axis-aligned bounding box (AABB), grid size, SVD volume initialization, and rendering module selection [S1, unofficial]. It provides the low-level infrastructure for coordinate normalization and step-size calculation, distinguishing itself from sibling methods by handling geometric bounds and ray sampling rather than implementing specific neural architectures or inpainting strategies [S1, unofficial].

## How it works
**Inputs and Outputs:** The class initializes with configuration parameters defining the scene's spatial bounds, grid dimensions, and neural network properties [S1, unofficial]. It outputs normalized coordinates for ray sampling and manages the state of the rendering module based on the selected shading mode [S1, unofficial].

**Data Structures and Layout:** The class maintains the following parameters [S1, unofficial]:
- `aabb`: Axis-Aligned Bounding Box, stored as a tensor of shape `[2, 3]` representing min and max coordinates [S1, unofficial].
- `gridSize`: Resolution of the voxel grid, stored as a `torch.LongTensor` [S1, unofficial].
- `device`: Compute device [S1, unofficial].
- `dtype`: Data type for tensors (default `torch.float32`) [S1, unofficial].
- `density_n_comp`: Number of components for density SVD (default 8) [S1, unofficial].
- `appearance_n_comp`: Number of components for appearance SVD (default 24) [S1, unofficial].
- `app_dim`: Dimensionality of the appearance feature vector (default 27) [S1, unofficial].
- `shadingMode`: String selecting the rendering module (default `'MLP_PE'`) [S1, unofficial].
- `alphaMask`: Optional mask for sparse rendering [S1, unofficial].
- `near_far`: Default ray sampling range `[2.0, 6.0]` [S1, unofficial].
- `density_shift`: Shift applied to density values (default -10) [S1, unofficial].
- `alphaMask_thres`: Threshold for alpha mask creation (default 0.001) [S1, unofficial].
- `distance_scale`: Scaling factor for distance (default 25) [S1, unofficial].
- `rayMarch_weight_thres`: Threshold for ray marching weights (default 0.0001) [S1, unofficial].
- `pos_pe`, `view_pe`, `fea_pe`: Number of positional encoding frequencies for position, view, and feature (default 6) [S1, unofficial].
- `featureC`: Feature channel dimension (default 128) [S1, unofficial].
- `step_ratio`: Multiplier for step size calculation (default 2.0) [S1, unofficial].
- `fea2denseAct`: Activation function for feature-to-dense conversion (default `'softplus'`) [S1, unofficial].
- `volume_init_scale`, `volume_init_bias`: Initialization parameters for the volume (default 0.1) [S1, unofficial].

**Mode Matrices for SVD:** The class initializes mode matrices for tensor decomposition operations [S1, unofficial]:
- `matMode`: `[[0, 1], [0, 2], [1, 2]]` [S1, unofficial].
- `vecMode`: `[2, 1, 0]` [S1, unofficial].
- `comp_w`: `[1, 1, 1]` [S1, unofficial].

**Numbered Steps:**

1. **Initialization (`__init__`):** Store all input parameters as instance attributes [S1, unofficial]. Initialize `matMode`, `vecMode`, and `comp_w` as defined above [S1, unofficial].

2. **Reset (`reset`):** Convert the input `aabb` to a tensor [S1, unofficial]:
   $$ \text{self.aabb} = \text{torch.tensor}(\text{aabb}, \text{dtype}=\text{self.dtype}) $$

3. **Update Step Size (`update_stepSize`):** Compute the size of the AABB [S1, unofficial]:
   $$ \text{self.aabbSize} = \text{self.aabb}[1] - \text{self.aabb}[0] $$
   Compute the inverse AABB size [S1, unofficial]:
   $$ \text{self.invaabbSize} = \frac{2.0}{\text{self.aabbSize}} $$
   Set the grid size tensor [S1, unofficial]:
   $$ \text{self.gridSize} = \text{torch.LongTensor}(\text{gridSize}).\text{to}(\text{self.device}) $$
   Compute the unit size (voxel dimensions) [S1, unofficial]:
   $$ \text{self.units} = \frac{\text{self.aabbSize}}{\text{self.gridSize} - 1} $$
   Compute the step size for ray marching [S1, unofficial]:
   $$ \text{self.stepSize} = \text{torch.mean}(\text{self.units}) \times \text{self.step\_ratio} $$
   Compute the AABB diagonal length [S1, unofficial]:
   $$ \text{self.aabbDiag} = \sqrt{\sum (\text{self.aabbSize})^2} $$
   Compute the number of samples for diagonal traversal [S1, unofficial]:
   $$ \text{self.nSamples} = \left\lfloor \frac{\text{self.aabbDiag}}{\text{self.stepSize}} \right\rfloor + 1 $$

4. **Initialize Rendering Function (`init_render_func`):** Select the rendering module based on `shadingMode` [S1, unofficial]:
   - `'MLP_PE'` $\rightarrow$ `MLPRender_PE` [S1, unofficial]
   - `'MLP'` $\rightarrow$ `MLPRender` [S1, unofficial]
   - `'SH'` $\rightarrow$ `SHRender` [S1, unofficial]
   - `'RGB'` $\rightarrow$ `RGBRender` [S1, unofficial]

5. **Normalize Coordinates (`normalize_coord`):** Map sampled 3D points `xyz_sampled` from world space to the range $[-1, 1]$ [S1, unofficial]:
   $$ \text{normalized} = (\text{xyz\_sampled} - \text{self.aabb}[0]) \times \text{self.invaabbSize} - 1 $$

6. **Sample Ray NDC (`sample_ray_ndc`):** Determine the number of samples $N_{samples}$ [S1, unofficial]. If $N_{samples} < 0$, use `self.nSamples` [S1, unofficial]. Compute linear interpolation between `near` and `far` depths [S1, unofficial]:
   $$ \text{interpx} = \text{linspace}(\text{near}, \text{far}, N_{samples}) $$
   If in training mode (`is_train`), add uniform noise to break symmetry [S1, unofficial]:
   $$ \text{interpx} \leftarrow \text{interpx} + \text{rand}() \times \frac{\text{far} - \text{near}}{N_{samples}} $$
   Compute NDC depth (assuming perspective projection parameters `ndc_near_plane`) [S1, unofficial]:
   $$ \text{ndc\_depth} = \frac{2 \times \text{ndc\_near\_plane}}{1 - \text{ndc\_near\_plane} - \text{interpx}} $$
   If `simulate_euclid_sample` is enabled, rescale the depth to simulate Euclidean spacing [S1, unofficial]:
   $$ \text{simulated\_interpx} = \text{grad\_rescale}(\text{interpx}, \text{ndc\_depth}) $$
   Compute the 3D ray points [S1, unofficial]:
   $$ \text{rays\_pts} = \text{rays\_o} + \text{rays\_d} \times \text{simulated\_interpx} $$
   (Note: Broadcasting applies to batch and ray dimensions) [G].

7. **Save/Load Parameter State:** `save_param_state` saves `reset_kwargs` and alpha mask state into a checkpoint dictionary [S1, unofficial]. `load_param_state` unpacks the bit-packed mask if an `alphaMask` is present in the checkpoint [S1, unofficial]:
   $$ \text{alpha\_volume} = \text{torch.from\_numpy}(\text{np.unpackbits}(\text{ckpt}['\text{alphaMask.mask}'])[:\text{length}].\text{reshape}(\text{ckpt}['\text{alphaMask.shape'}])) $$

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import numpy as np

class TensorBase:
    def __init__(self, aabb, gridSize, device, dtype=torch.float32,
                 density_n_comp=8, appearance_n_comp=24, app_dim=27,
                 shadingMode='MLP_PE', alphaMask=None, near_far=[2.0, 6.0],
                 density_shift=-10, alphaMask_thres=0.001, distance_scale=25,
                 rayMarch_weight_thres=0.0001, pos_pe=6, view_pe=6, fea_pe=6,
                 featureC=128, step_ratio=2.0, fea2denseAct='softplus',
                 volume_init_scale=0.1, volume_init_bias=0.1):
        self.aabb = None
        self.gridSize = None
        self.device = device
        self.dtype = dtype
        self.density_n_comp = density_n_comp
        self.appearance_n_comp = appearance_n_comp
        self.app_dim = app_dim
        self.shadingMode = shadingMode
        self.alphaMask = alphaMask
        self.near_far = near_far
        self.density_shift = density_shift
        self.alphaMask_thres = alphaMask_thres
        self.distance_scale = distance_scale
        self.rayMarch_weight_thres = rayMarch_weight_thres
        self.pos_pe = pos_pe
        self.view_pe = view_pe
        self.fea_pe = fea_pe
        self.featureC = featureC
        self.step_ratio = step_ratio
        self.fea2denseAct = fea2denseAct
        self.volume_init_scale = volume_init_scale
        self.volume_init_bias = volume_init_bias
        
        # SVD Mode Matrices
        self.matMode = [[0, 1], [0, 2], [1, 2]]
        self.vecMode = [2, 1, 0]
        self.comp_w = [1, 1, 1]
        
        self.reset_kwargs = {'aabb': aabb, 'gridSize': gridSize}
        self.init_render_func()

    def reset(self, aabb, gridSize):
        self.reset_kwargs = {'aabb': aabb, 'gridSize': gridSize}
        self.aabb = torch.tensor(aabb, dtype=self.dtype)
        self.update_stepSize(gridSize)

    def update_stepSize(self, gridSize):
        self.gridSize = torch.LongTensor(gridSize).to(self.device)
        self.aabbSize = self.aabb[1] - self.aabb[0]
        self.invaabbSize = 2.0 / self.aabbSize
        self.units = self.aabbSize / (self.gridSize - 1)
        self.stepSize = torch.mean(self.units) * self.step_ratio
        self.aabbDiag = torch.sqrt(torch.sum(torch.square(self.aabbSize)))
        self.nSamples = int((self.aabbDiag / self.stepSize).item()) + 1

    def init_render_func(self):
        # Mapping of shading modes to renderer classes
        renderers = {
            'MLP_PE': 'MLPRender_PE',
            'MLP': 'MLPRender',
            'SH': 'SHRender',
            'RGB': 'RGBRender'
        }
        renderer_name = renderers.get(self.shadingMode, 'MLPRender')
        # In a real implementation, this would import and instantiate the class
        # self.render_module = importlib.import_module(f"renderer.{renderer_name}")
        self.render_module = renderer_name

    def normalize_coord(self, xyz_sampled):
        return (xyz_sampled - self.aabb[0]) * self.invaabbSize - 1

    def sample_ray_ndc(self, rays_o, rays_d, near, far, is_train=True, 
                       simulate_euclid_sample=False, ndc_near_plane=0.0, N_samples=-1):
        if N_samples < 0:
            N_samples = self.nSamples
            
        # Linear interpolation
        interpx = torch.linspace(near, far, N_samples, device=self.device, dtype=self.dtype).unsqueeze(0)
        
        # Add noise for training
        if is_train:
            noise = torch.rand_like(interpx).to(rays_o) * ((far - near) / N_samples)
            interpx = interpx + noise
            
        # NDC Depth calculation
        ndc_depth = 2 * ndc_near_plane / (1 - ndc_near_plane - interpx)
        
        # Simulate Euclidean sampling
        if simulate_euclid_sample:
            # [G] util.grad_rescale not provided in sources; placeholder for depth rescaling
            simulated_interpx = interpx 
        else:
            simulated_interpx = interpx
            
        # Compute 3D points
        # rays_o: [B, 3], rays_d: [B, 3], simulated_interpx: [1, N]
        rays_pts = rays_o[..., None, :] + rays_d[..., None, :] * simulated_interpx[..., None]
        
        return rays_pts, simulated_interpx

    def save_param_state(self):
        ckpt = {'tensorf_reset_kwargs': self.reset_kwargs}
        if self.alphaMask is not None:
            ckpt['alphaMask'] = self.alphaMask.state_dict()
        return ckpt

    def load_param_state(self, ckpt):
        self.reset(**ckpt['tensorf_reset_kwargs'])
        if 'alphaMask' in ckpt and self.alphaMask is not None:
            self.alphaMask.load_state_dict(ckpt['alphaMask'])
        elif 'alphaMask' in ckpt:
            # Handle legacy bit-packed mask format if present
            if 'alphaMask.mask' in ckpt:
                mask_data = ckpt['alphaMask']
                length = mask_data['shape'][0] * mask_data['shape'][1] * mask_data['shape'][2]
                alpha_volume = torch.from_numpy(np.unpackbits(ckpt['alphaMask.mask'])[:length].reshape(ckpt['alphaMask.shape']))
                # Reconstruct AlphaGridMask from alpha_volume [G]
                # self.alphaMask = AlphaGridMask(alpha_volume)
```

**Edge Cases and Pitfalls:**
- **Division by Zero:** `self.gridSize - 1` in `update_stepSize` will cause division by zero if any grid dimension is 1 [G].
- **Precision:** SVD operations in related methods often require double precision (`torch.float64`) to avoid numerical instability, though `TensorBase` itself defaults to `float32` [G].
- **NDC Plane:** The `ndc_near_plane` parameter in `sample_ray_ndc` must be valid (typically $< 1$) to avoid singularities in the NDC depth calculation [G].

## Subtopics

### [UniVoxel](16853-univoxel.md)
UniVoxel is a unified voxelization framework for inverse rendering that encodes a scene into two learnable voxel fields: a Signed Distance Function (SDF) field for geometry and a semantic field for materials and illumination. It enables efficient trilinear interpolation and volumetric physics-based rendering, jointly modeling geometry, materials, and incident light radiance using local Spherical Gaussians (SG). Unlike environment map-based methods that require expensive visibility simulation for every incident direction, UniVoxel avoids this heavy computational burden by integrating illumination directly into the voxel grid.

## Operating characteristics
- **Time Complexity:** Initialization is $O(1)$ relative to grid size for setting up constants, but `update_stepSize` is $O(D)$ where $D$ is the number of grid dimensions (typically 3) [G]. Ray sampling is $O(N_{samples})$ [G].
- **Memory Complexity:** The base class itself stores minimal state ($O(1)$) [G]. However, it manages references to large tensor volumes (SVD components) whose memory footprint depends on `density_n_comp`, `appearance_n_comp`, and `gridSize` [G].
- **Performance:** Performance is heavily dependent on the chosen `shadingMode` and the efficiency of the underlying rendering module (e.g., MLP vs. SH) [S1, unofficial]. The `step_ratio` parameter directly controls the trade-off between rendering speed and visual fidelity; higher ratios result in fewer samples and faster rendering but potential aliasing [S1, unofficial].
- **Strengths:** Provides a standardized interface for coordinate normalization and ray sampling, reducing boilerplate code for tensor-based volume renderers [G].
- **Limitations:** Does not define the neural architecture itself; it relies on external modules for feature decoding. The default `MLP_PE` shading mode may be computationally expensive for high-resolution grids [G].

## Background
TensorBase is defined in the Joint-TensoRF repository [S1, unofficial].

## Sources
[S1] Nemo1999/Joint-TensoRF, https://github.com/Nemo1999/Joint-TensoRF, fetched 2026-10-27 (unofficial)
