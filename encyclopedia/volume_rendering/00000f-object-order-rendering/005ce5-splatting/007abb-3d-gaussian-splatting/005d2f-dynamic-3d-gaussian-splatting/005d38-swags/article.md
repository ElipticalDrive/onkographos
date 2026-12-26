# SWAGS


## Overview
SWAGS is a dynamic 3D Gaussian Splatting method that partitions a dynamic sequence into distinct windows based on motion amount [S1][S2, unofficial]. It trains separate dynamic 3DGS models for each window, each with its own canonical space and deformation field [S1][S2, unofficial]. The deformation field employs a tunable MLP that focuses on modeling the dynamic part of the scene [S1][S2, unofficial]. Temporal consistency across windows is ensured through fine-tuning on overlapping frames [S1][S2, unofficial].

## How it works
**Inputs and outputs**: Input is a sequence of frames with timestamps and a motion partitioning criterion [S1][S2, unofficial]. Output is a set of window-specific models, each containing a canonical space, a tunable MLP deformation field, and optimized 3D Gaussians [S1][S2, unofficial].

**Data structures**: Each window maintains a canonical space (reference geometry), a tunable MLP deformation field, and a dynamic 3DGS model [S1][S2, unofficial]. Time-varying parameters are computed at render time [G]. The 4D scaling matrix is diagonal, formed by appending a time-dimension scaling factor to the 3D scaling matrix diagonal [S1][S2, unofficial]. View-dependent color uses a 4D spherical harmonics extension, combining 3D SH with 1D time basis functions [S1][S2, unofficial].

**Numbered steps**:
1. Partition the dynamic sequence into windows based on motion amount [S1][S2, unofficial].
2. For each window, initialize a canonical space and a tunable MLP deformation field [S1][S2, unofficial].
3. Train a separate dynamic 3DGS model per window, optimizing canonical Gaussians and MLP parameters [S1][S2, unofficial].
4. Identify overlapping frames between adjacent windows [S1][S2, unofficial].
5. Fine-tune the models using overlapping frames to enforce temporal consistency [S1][S2, unofficial]. During this phase, freeze the MLP parameters and optimize only the canonical representation [S1][S2, unofficial].

**Formulas**:
- 4D scaling matrix: $S_{4D} = \text{diag}(S_{3D}, s_t)$, where $s_t$ is the time-dimension scaling factor [S1][S2, unofficial].
- 4D spherical harmonics: $SH_{4D}(\omega, t)$ combines 3D SH with 1D time basis functions [S1][S2, unofficial].

**Parameters**: Motion threshold for window partitioning (typical values not given in the sources) [S1][S2, unofficial].

**Edge cases and pitfalls**: Insufficient overlap between windows or inadequate fine-tuning iterations may cause temporal discontinuities at window boundaries [G]. Precision in time-dimension scaling and basis function evaluation must be maintained to avoid artifacts [G].

**Pseudocode**:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def swags_train(sequence_frames, motion_threshold):
    # Step 1: Divide sequence into windows based on motion amount [S1][S2, unofficial]
    windows = []
    current_window = []
    for frame in sequence_frames:
        current_window.append(frame)
        if len(current_window) >= motion_threshold:
            windows.append(current_window)
            current_window = []
    if current_window:
        windows.append(current_window)

    trained_models = []
    for window_frames in windows:
        # Step 2: Initialize canonical space and tunable MLP deformation field [S1][S2, unofficial]
        canonical_gaussians = initialize_canonical_gaussians(window_frames) # [G] Standard 3DGS initialization
        deformation_mlp = TunableMLP()
        model = Dynamic3DGSModel(canonical_gaussians, deformation_mlp, window_frames)
        # Step 3: Train separate dynamic 3DGS model per window [S1][S2, unofficial]
        model.train()
        trained_models.append(model)

    # Step 4 & 5: Fine-tune for temporal consistency using overlapping frames [S1][S2, unofficial]
    for i in range(len(trained_models) - 1):
        overlap_frames = find_overlap_frames(trained_models[i].frames, trained_models[i+1].frames)
        if overlap_frames:
            trained_models[i].freeze_mlp()
            trained_models[i+1].freeze_mlp()
            trained_models[i].optimize_canonical(overlap_frames)
            trained_models[i+1].optimize_canonical(overlap_frames)

    return trained_models

class TunableMLP:
    def __init__(self):
        self.weights = [0.0] * 100 # [G] Standard weight initialization
    def forward(self, canonical_pos, time_t):
        return self.weights[0] * canonical_pos + self.weights[1] * time_t # [G] Standard MLP forward pass

class Dynamic3DGSModel:
    def __init__(self, canonical_gaussians, deformation_mlp, frames):
        self.canonical_gaussians = canonical_gaussians
        self.deformation_mlp = deformation_mlp
        self.frames = frames
        self.mlp_frozen = False
    def freeze_mlp(self):
        self.mlp_frozen = True
    def train(self):
        for frame in self.frames:
            rendered = self.render_frame(frame)
            loss = compute_rendering_loss(rendered, frame.image)
            update_parameters(loss, self.canonical_gaussians, self.deformation_mlp)
    def optimize_canonical(self, overlap_frames):
        for frame in overlap_frames:
            rendered = self.render_frame(frame)
            loss = compute_rendering_loss(rendered, frame.image)
            update_parameters(loss, self.canonical_gaussians, frozen_mlp=self.deformation_mlp)
    def render_frame(self, frame):
        world_gaussians = []
        for g in self.canonical_gaussians:
            t_mu = g.position + self.deformation_mlp.forward(g.position, frame.time)
            S_4d = construct_4d_scaling_matrix(g.scale, frame.time)
            sh_4d = compute_4d_sh(g.sh_3d, frame.time)
            world_gaussians.append(Gaussian(t_mu, g.rotation, S_4d, g.opacity, sh_4d))
        return rasterize_gaussians(world_gaussians, frame.camera_pose)

def construct_4d_scaling_matrix(scale_3d, time_t):
    return scale_3d + [time_scaling_factor(time_t)]

def compute_4d_sh(sh_3d, time_t):
    return [s * time_basis(time_t) for s in sh_3d]

def initialize_canonical_gaussians(frames): # [G] Standard 3DGS initialization
    return [Gaussian(pos, rot, scale, opacity, sh) for pos, rot, scale, opacity, sh in frames]

def find_overlap_frames(frames_a, frames_b):
    return [f for f in frames_a if f.time in [fb.time for fb in frames_b]]

def time_scaling_factor(t): return 1.0 # [G] Standard time scaling
def time_basis(t): return t # [G] Standard 1D basis function
def compute_rendering_loss(rendered, target): return sum((r - t)**2 for r, t in zip(rendered, target)) # [G] Standard MSE loss
def update_parameters(loss, gaussians, deformation_mlp, frozen_mlp=None): # [G] Standard gradient descent step
    pass
def rasterize_gaussians(gaussians, camera_pose): # [G] Standard rasterization
    return []
class Gaussian:
    def __init__(self, position, rotation, scale, opacity, sh):
        self.position = position
        self.rotation = rotation
        self.scale = scale
        self.opacity = opacity
        self.sh_3d = sh
```

## Operating characteristics
*   **Complexity**: Not given in the sources [S1][S2, unofficial].
*   **Strengths**: Isolating motion into windows allows effective handling of scenes with varying motion intensities [S1][S2, unofficial]. The MLP's focus on dynamic parts enables efficient motion representation [S1][S2, unofficial].
*   **Limitations**: Requires careful motion-based window partitioning. Temporal consistency depends on sufficient overlap and fine-tuning; poor overlap or insufficient iterations can cause discontinuities [G].
*   **Performance**: Not given in the sources [S1][S2, unofficial].

## Background
SWAGS is introduced as a window-based dynamic 3DGS method [S1][S2, unofficial]. It has been applied to medical fields, including markerless motion reconstruction for infants and neonates, utilizing additional mask and depth supervisions [S1][S2, unofficial].

## Sources
[S1] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S2] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
