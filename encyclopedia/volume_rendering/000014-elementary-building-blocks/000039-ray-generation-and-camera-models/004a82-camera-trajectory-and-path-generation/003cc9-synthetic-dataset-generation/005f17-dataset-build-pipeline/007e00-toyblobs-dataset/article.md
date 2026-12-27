# ToyBlobs Dataset

Also called: ToyBlobs

## Overview
ToyBlobs is a synthetic dataset generator for training 3D Gaussian Splatting models by creating random Gaussian splats and rendering them from multiple views [S1, unofficial]. It differs from real-world datasets by providing perfect ground-truth labels and controlled geometric complexity [S1, unofficial].

## How it works
The method generates a dataset item by creating a random scene of Gaussian primitives, rendering it from multiple camera poses, and returning the rendered images, depth, masks, and semantic labels [S1, unofficial].

### Inputs and Outputs
* **Inputs**: Configuration object `cfg` (containing `n_classes`, `render_scale`, `render_hw`, `grid`, `far`), item index `idx`, and random generator `gen` [S1, unofficial].
* **Outputs**: A dictionary containing `x1` (low-resolution RGB-D-Mask tensor), `gt` (high-resolution ground truth dictionary with `rgb`, `mask`, and `depth`), and `label` (semantic class label) [S1, unofficial].

### Data Structures
* **Gaussian Splat**: Defined by `means` (3D position), `scales` (3D scale), `quats` (4D rotation quaternion), `colors` (RGB), and `opacities` (scalar) [S1, unofficial].
* **Camera**: Defined by world-to-camera matrix `c2w` and intrinsic matrix `K` [S1, unofficial].
* **Palettes**: `PALETTES` is a list of 4 lists, each containing 3 RGB color tuples [S1, unofficial].

### Parameters
* `cfg.n_classes`: Number of semantic classes [S1, unofficial].
* `cfg.render_scale`: Scale factor for high-resolution rendering intrinsics [S1, unofficial].
* `cfg.render_hw`: Height and width for high-resolution rendering [S1, unofficial].
* `cfg.grid`: Grid size for low-resolution rendering [S1, unofficial].
* `cfg.far`: Far plane value for depth [S1, unofficial].

### Steps
1. **Initialization**: Compute camera poses `c2w` and intrinsics `K` using `orbit_cameras(cfg)` [S1, unofficial]. Create high-resolution intrinsic matrix `Kr = K.clone()` and scale the first two columns by `cfg.render_scale` [S1, unofficial]. Initialize a `NaiveRenderer` instance [S1, unofficial]. Initialize a cache dictionary `_cache` [S1, unofficial].
2. **Generate Ground Truth Splats** (`_gt_splats`): Compute `label = idx % cfg.n_classes` [S1, unofficial]. Sample number of splats `k` uniformly from integers in range `[4, 9]` using `gen` [S1, unofficial]. Sample `means` from a normal distribution `torch.randn(k, 3)`, scale by 0.35, and clamp to `[-0.6, 0.6]` [S1, unofficial]. Sample `scales` as `0.05 + torch.rand(k, 3) * 0.12` [S1, unofficial]. Sample `quats` from a normal distribution and normalize to unit length [S1, unofficial]. Select a color palette from `PALETTES[label]` [S1, unofficial]. Sample `colors` by picking 3 random colors from the palette, adding Gaussian noise `torch.randn(k, 3) * 0.05`, and clamping to `[0.05, 0.95]` [S1, unofficial]. Set `opacities` to a tensor of 0.92 with size `k` [S1, unofficial]. Return `(label, dict(means, scales, quats, colors, opacities))` [S1, unofficial].
3. **Render and Return Item** (`__getitem__`): If `idx` is in `_cache`, return the cached item [S1, unofficial]. Generate ground truth splats by calling `_gt_splats(idx, gen)` [S1, unofficial]. For each view `vi` in the camera poses, render high-resolution RGB, mask, and depth using `Kr`, `render_hw`, and the splats to get `rgb2`, `m2`, `d2` [S1, unofficial]. Render low-resolution RGB, mask, and depth using `K`, `grid`, and the splats to get `rgb1`, `m1`, `d1` [S1, unofficial]. Compute binary mask `msk = (m2 > 0.5).float()` [S1, unofficial]. Set `d2 = torch.where(msk > 0, d2, torch.full_like(d2, cfg.far))` [S1, unofficial]. Set `d1` similarly using `m1` [S1, unofficial]. Compute `x1 = rgbd_to_raw_labels(torch.stack(rgb1), torch.stack(d1), torch.stack(m1), cfg)` [S1, unofficial]. Return `dict(x1=x1, gt=dict(rgb=torch.stack(rgb2), mask=torch.stack(m2), depth=torch.stack(d2)), label=label)` [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

# [G] Helper: Generates camera poses and intrinsics for an orbit around the origin.
def orbit_cameras(cfg, device):
    N = 12  # Typical number of views for orbital sampling
    c2w = torch.eye(4, device=device).unsqueeze(0).repeat(N, 1, 1)
    # Simulate a simple orbit
    for i in range(N):
        theta = 2 * torch.pi * i / N
        c2w[i, 0, 3] = torch.cos(theta)
        c2w[i, 2, 3] = torch.sin(theta)
        c2w[i, 1, 1] = 1.0
    K = torch.tensor([[1.0, 0.0, 0.0],
                      [0.0, 1.0, 0.0],
                      [0.0, 0.0, 1.0]], device=device)
    return c2w, K

# [G] Helper: Minimal rasterization stub. The source does not specify the internal rendering math.
class NaiveRenderer:
    def render(self, splats, c2w, K, res):
        # [G] Returns dummy tensors matching expected shapes for (n_views, channels, H, W)
        channels = 3
        h, w = res, res
        rgb = torch.zeros((channels, h, w), device=splats['means'].device)
        mask = torch.zeros((channels, h, w), device=splats['means'].device)
        depth = torch.ones((channels, h, w), device=splats['means'].device) * 10.0
        return rgb, mask, depth

# [G] Helper: Converts stacked RGB-D-Mask tensors to a format suitable for the diffusion model.
def rgbd_to_raw_labels(rgb, depth, mask, cfg):
    # [G] Stacks inputs into a single tensor of shape (n_views, channels, grid, grid)
    # The exact channel arrangement is not specified in the source.
    return torch.cat([rgb, depth.unsqueeze(1), mask.unsqueeze(1)], dim=1)

class ToyBlobs:
    PALETTES = [
        [(0.9, 0.2, 0.2), (0.95, 0.6, 0.2), (0.8, 0.1, 0.4)],
        [(0.2, 0.4, 0.9), (0.2, 0.8, 0.9), (0.5, 0.3, 0.9)],
        [(0.2, 0.8, 0.3), (0.7, 0.9, 0.2), (0.1, 0.6, 0.5)],
        [(0.6, 0.6, 0.65), (0.9, 0.85, 0.8), (0.3, 0.3, 0.35)]
    ]

    def __init__(self, cfg, n_items=256, seed=0):
        self.cfg = cfg
        self.n = n_items
        self.seed = seed
        self.c2w, self.K = orbit_cameras(cfg, device=cfg.device)
        self.Kr = self.K.clone()
        self.Kr[:, :2] *= cfg.render_scale
        self.renderer = NaiveRenderer()
        self._cache = {}

    def __len__(self):
        return self.n

    def _gt_splats(self, idx, gen):
        cfg = self.cfg
        label = idx % cfg.n_classes
        k = int(torch.randint(4, 9, (1,), generator=gen))
        means = (torch.randn(k, 3, generator=gen) * 0.35).clamp(-0.6, 0.6)
        scales = 0.05 + torch.rand(k, 3, generator=gen) * 0.12
        quats = F.normalize(torch.randn(k, 4, generator=gen), dim=-1)
        palette = self.PALETTES[label]
        pal_colors = torch.tensor(palette, dtype=torch.float32)
        color_indices = torch.randint(0, 3, (k,), generator=gen)
        colors = (pal_colors[color_indices] + torch.randn(k, 3, generator=gen) * 0.05).clamp(0.05, 0.95)
        opacities = torch.full((k,), 0.92)
        return label, {
            'means': means, 'scales': scales, 'quats': quats,
            'colors': colors, 'opacities': opacities
        }

    def __getitem__(self, idx):
        if idx in self._cache:
            return self._cache[idx]
        
        label, splats = self._gt_splats(idx, torch.Generator().manual_seed(self.seed + idx))
        
        rgb2_list, m2_list, d2_list = [], [], []
        rgb1_list, m1_list, d1_list = [], [], []
        
        for i in range(self.c2w.shape[0]):
            rgb2, m2, d2 = self.renderer.render(splats, self.c2w[i], self.Kr, self.cfg.render_hw)
            rgb2_list.append(rgb2); m2_list.append(m2); d2_list.append(d2)
            
            rgb1, m1, d1 = self.renderer.render(splats, self.c2w[i], self.K, self.cfg.grid)
            rgb1_list.append(rgb1); m1_list.append(m1); d1_list.append(d1)
        
        rgb2 = torch.stack(rgb2_list); m2 = torch.stack(m2_list); d2 = torch.stack(d2_list)
        rgb1 = torch.stack(rgb1_list); m1 = torch.stack(m1_list); d1 = torch.stack(d1_list)
        
        msk = (m2 > 0.5).float()
        d2 = torch.where(msk > 0, d2, torch.full_like(d2, self.cfg.far))
        m1_mask = (m1 > 0.5).float()
        d1 = torch.where(m1_mask > 0, d1, torch.full_like(d1, self.cfg.far))
        
        x1 = rgbd_to_raw_labels(rgb1, d1, m1, self.cfg)
        
        result = {'x1': x1, 'gt': {'rgb': rgb2, 'mask': m2, 'depth': d2}, 'label': label}
        self._cache[idx] = result
        return result
```

### Edge Cases and Pitfalls
* **Color Clamping**: Colors are clamped to `[0.05, 0.95]` to prevent extreme values during generation [S1, unofficial].
* **Depth Clamping**: Depth values for non-visible pixels are explicitly set to `cfg.far` using `torch.where` to avoid incorrect depth assignments [S1, unofficial].
* **Caching**: The cache dictionary stores generated items by index to avoid regeneration, requiring memory proportional to `n_items` [S1, unofficial].

## Operating characteristics
* Time complexity: Not given in the sources.
* Memory complexity: Not given in the sources.
* Strengths: Not given in the sources.
* Limitations: Not given in the sources.
* When to use: Not given in the sources.
* When not to use: Not given in the sources.

## Background
ToyBlobs was introduced in the PixGS repository as a synthetic dataset generator for training 3D Gaussian Splatting models [S1, unofficial].

## Sources
[S1] jaco-bro/PixGS, https://github.com/jaco-bro/PixGS, fetched 2026-11-03 (unofficial)
