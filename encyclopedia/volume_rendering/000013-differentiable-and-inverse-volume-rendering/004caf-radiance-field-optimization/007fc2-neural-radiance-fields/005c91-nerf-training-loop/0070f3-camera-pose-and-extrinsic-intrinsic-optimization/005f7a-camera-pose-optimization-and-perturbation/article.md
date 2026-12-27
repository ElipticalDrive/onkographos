# Camera Pose Optimization and Perturbation

Also called: CameraOptModule, Pose Optimization and Perturbation, Pose Perturbation

## Overview
This method refines camera extrinsic parameters during NeRF training by applying two distinct mechanisms: random perturbation for regularization and learnable adjustment for convergence [S1, S2, unofficial]. It addresses inaccurate or noisy initial camera poses by injecting noise to escape local minima and optimizing a learnable offset to correct systematic errors [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Initial camera-to-world matrices (`camtoworlds`), image IDs, and configuration flags (`cfg.pose_opt`, `cfg.pose_noise`) [S1, S2, unofficial].
- Output: Refined `camtoworlds` matrices used for ray casting [S1, S2, unofficial].

**Data Structures:**
- `CameraOptModule`: A PyTorch `nn.Module` containing learnable parameters stored per image index [S1, S2, unofficial].
  - For perturbation: Stores random noise vectors scaled by `cfg.pose_noise` [S1, S2, unofficial].
  - For adjustment: Stores learnable offset parameters for translation and rotation, initialized to zero [S1, S2, unofficial].
- Optimizer: Adam optimizer configured for pose parameters [S2, unofficial].

**Numbered Steps:**

1. **Initialization:** If `cfg.pose_noise > 0`, initialize `pose_perturb` module with `len(self.trainset)` entries and call `random_init(cfg.pose_noise)` to populate with random noise scaled by the magnitude [S2, unofficial]. If `cfg.pose_opt` is true, initialize `pose_adjust` module with `len(self.trainset)` entries and call `zero_init()` to ensure a neutral initial pose with zero offset [S1, S2, unofficial].

2. **Distributed Setup:** If `world_size > 1` (distributed training), wrap both `pose_perturb` and `pose_adjust` in a Distributed Data Parallel wrapper [S1, S2, unofficial].

3. **Optimizer Setup:** Create an Adam optimizer for `pose_adjust.parameters()` [S2, unofficial]. Set the learning rate to `cfg.pose_opt_lr * math.sqrt(cfg.batch_size)` and weight decay to `cfg.pose_opt_reg` [S1, S2, unofficial].

4. **Training Loop Application:** Retrieve current `camtoworlds` for the batch [S1, S2, unofficial]. If `cfg.pose_noise > 0`, apply perturbation: `camtoworlds = self.pose_perturb(camtoworlds, image_ids)` [S1, unofficial]. If `cfg.pose_opt` is enabled, apply learnable adjustment: `camtoworlds = self.pose_adjust(camtoworlds, image_ids)` [S1, unofficial]. Use the refined `camtoworlds` for ray casting and volume rendering [G]. Compute loss $\mathcal{L}$ and backpropagate to update both NeRF weights and `pose_adjust` parameters [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.optim as optim
import math

class CameraOptModule(nn.Module):
    """
    Module for camera pose perturbation or adjustment.
    Stores parameters per image index.
    """
    def __init__(self, num_images, mode='adjust'):
        super().__init__()
        self.num_images = num_images
        self.mode = mode
        # 6 parameters per image: 3 for translation offset, 3 for rotation offset (axis-angle)
        self.params = nn.Parameter(torch.zeros(num_images, 6))

    def zero_init(self):
        with torch.no_grad():
            self.params.fill_(0.0)

    def random_init(self, noise_scale):
        with torch.no_grad():
            self.params.normal_(0, noise_scale)

    def forward(self, camtoworlds, image_ids):
        """
        Apply perturbation or adjustment to camtoworlds.
        camtoworlds: Tensor of shape (N, 4, 4)
        image_ids: Tensor of shape (B,) containing indices into the module's parameters
        """
        offsets = self.params[image_ids]  # Shape (B, 6)
        camtoworlds_out = camtoworlds.clone()
        # Apply translation offset
        camtoworlds_out[:, :3, 3] += offsets[:, :3]
        # Apply small rotation offset using axis-angle approximation
        # R_new = R_old * exp(rx, ry, rz)
        # For small angles, exp(theta) approx I + skew(theta)
        rx, ry, rz = offsets[:, 0], offsets[:, 1], offsets[:, 2]
        skew = torch.zeros_like(camtoworlds_out[:, :3, :3])
        skew[:, 0, 1] = -rz; skew[:, 1, 0] = rz
        skew[:, 0, 2] = ry; skew[:, 2, 0] = -ry
        skew[:, 1, 2] = -rx; skew[:, 2, 1] = rx
        camtoworlds_out[:, :3, :3] = camtoworlds_out[:, :3, :3] @ (torch.eye(3, device=camtoworlds.device) + skew)
        return camtoworlds_out

class DistributedDataParallel:
    """Minimal wrapper for distributed training to satisfy self-contained pseudocode requirement."""
    def __init__(self, module):
        self.module = module
    def parameters(self):
        return self.module.parameters()
    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

def setup_pose_optimization(cfg, trainset, world_size):
    pose_perturb = None
    pose_adjust = None
    optimizer = None

    if cfg.pose_noise > 0.0:
        pose_perturb = CameraOptModule(len(trainset), mode='perturb')
        pose_perturb.random_init(cfg.pose_noise)
        if world_size > 1:
            pose_perturb = DistributedDataParallel(pose_perturb)

    if cfg.pose_opt:
        pose_adjust = CameraOptModule(len(trainset), mode='adjust')
        pose_adjust.zero_init()
        if world_size > 1:
            pose_adjust = DistributedDataParallel(pose_adjust)

    if pose_adjust is not None:
        optimizer = optim.Adam(pose_adjust.parameters(),
                               lr=cfg.pose_opt_lr * math.sqrt(cfg.batch_size),
                               weight_decay=cfg.pose_opt_reg)

    return pose_perturb, pose_adjust, optimizer

def apply_pose_modules(camtoworlds, image_ids, pose_perturb, pose_adjust, cfg):
    if pose_perturb is not None and cfg.pose_noise > 0:
        camtoworlds = pose_perturb(camtoworlds, image_ids)
    if pose_adjust is not None and cfg.pose_opt:
        camtoworlds = pose_adjust(camtoworlds, image_ids)
    return camtoworlds
```

**Parameters:**
- `cfg.pose_opt`: Boolean flag to enable learnable pose adjustment [S1, S2, unofficial].
- `cfg.pose_noise`: Magnitude of random noise for perturbation [S1, S2, unofficial].
- `cfg.pose_opt_lr`: Base learning rate for the pose optimizer [S1, S2, unofficial].
- `cfg.pose_opt_reg`: Weight decay for the pose optimizer [S1, S2, unofficial].
- `cfg.batch_size`: Used to scale the learning rate [S1, S2, unofficial].

**Edge Cases and Pitfalls:**
- **Precision:** Pose updates are sensitive to local minima; separate optimizers or learning rates are recommended [G].
- **Boundaries:** Ensure `image_ids` are within bounds of the `CameraOptModule` parameters [G].
- **Degenerate Input:** If `cfg.pose_noise` is 0, the perturbation module is not created, avoiding unnecessary computation [S1, S2, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Originated in the context of NeRF training pipelines to handle imperfect camera calibration [S1, S2, unofficial]. The `CameraOptModule` implementation is found in unofficial repositories such as AugSplat and gaussian_splat [S1, S2, unofficial].

## Sources
[S1] llazzaroni/AugSplat, https://github.com/llazzaroni/AugSplat, fetched 2026-10-27 (unofficial)
[S2] korporalK/gaussian_splat, https://github.com/korporalK/gaussian_splat, fetched 2026-11-03 (unofficial)
