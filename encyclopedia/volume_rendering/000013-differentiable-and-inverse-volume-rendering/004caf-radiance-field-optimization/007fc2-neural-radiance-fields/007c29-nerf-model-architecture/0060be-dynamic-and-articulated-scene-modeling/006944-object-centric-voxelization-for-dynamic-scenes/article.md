# Object-Centric Voxelization for Dynamic Scenes

Also called: DynaVol, Unsupervised Learning for Dynamic Scenes through Object-Centric Voxelization

## Overview
Object-Centric Voxelization (DynaVol) is an unsupervised 3D dynamic scene decomposition method that unifies geometric structures and object-centric learning within a differentiable volume rendering framework [S1, unofficial]. It solves the multi-view mismatch inherent in 2D object segmentation by enabling 3D-consistent scene understanding, novel view synthesis, and direct scene editing [S1, unofficial]. Unlike 2D image decomposition methods such as SAVi, DynaVol ensures 3D consistency and allows for direct scene editing (e.g., object removal, replacement, trajectory modification) by manipulating voxel grids or the learned deformation function without further training [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Initial timestamp images and poses $\{I_v^{t=1}, T_v^{t=1}\}_{v=1}^V$ and monocular video frames $\{I_t, T_t\}_{t=2}^T$ [S1, unofficial]. The method handles scenarios where $V=1$ (only one initial camera pose) and monocular camera trajectories [S1, unofficial].
*   **Outputs:** Synthesized target pixel values for novel views and time steps, along with object-centric representations $\{(c_n, \sigma_n)\}_{n=1}^N$ [S1, unofficial].

**Data Structures:**
*   **Object-centric 4D Voxel Representation:** $V_t \in \mathbb{R}^{N \times N_x \times N_y \times N_z}$ [S1, unofficial]. This structure maintains the time-varying density $\{\sigma_n\}_{n=1}^N$ for each possible object across spatial dimensions $N_x, N_y, N_z$ and time $t$ [S1, unofficial].
*   **Slots:** $N$ is the predefined number of object slots, assumed to be larger than the actual number of objects in the scene to handle unknown counts [S1, unofficial].

**Algorithm:**
The method learns an object-centric projection of $(x, d, t) \rightarrow \{(c_n, \sigma_n)\}_{n=1}^N$, where $x = (x, y, z)$ is a 3D point sampled by the neural renderer, $d$ is the view direction, and $t$ is the timestamp [S1, unofficial]. The process consists of three main network components:

1.  **Dynamics Module:** Learns the transitions of voxel grid features in canonical space over time [S1, unofficial]. This involves a 3D voxel warmup phase followed by fine-tuning of learnable parameters to model the deformation function [S1, unofficial].
2.  **Volume Slot Attention Module:** Progressively refines object-level, time-invariant global features by aggregating the voxel representations from $V_t$ [S1, unofficial].
3.  **Compositional NeRF Decoder:** Estimates density $\sigma_n$ and color $c_n$ for each object at view direction $d$, driven by both local voxel features and global object representations [S1, unofficial].

**Rendering Equation:**
The renderer re-combines the object-specific density and color $\{(c_n, \sigma_n)\}_{n=1}^N$ to synthesize the target pixel value $C(r)$ along a ray $r$ [S1, unofficial]. Standard volume rendering integration is applied to the compositional outputs [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dynavol_render(voxel_grid, points, directions, timestamps, num_slots):
    """
    Renders a frame using the DynaVol object-centric voxelization method.
    voxel_grid: List of N 3D arrays (Nx x Ny x Nz) representing V_t.
    points: List of num_rays lists, each containing num_samples tuples (x,y,z).
    directions: List of num_rays tuples (dx,dy,dz).
    timestamps: List of num_rays lists, each containing num_samples floats.
    num_slots: Predefined number of object slots N.
    Returns: List of num_rays tuples (R,G,B).
    """
    # Step 1: Dynamics Module - Update voxel features based on time
    updated_grid = dynamics_update(voxel_grid, timestamps)

    # Step 2: Extract local voxel features for each slot and time
    local_features = extract_voxel_features(updated_grid, points, timestamps)

    # Step 3: Volume Slot Attention - Refine global features
    global_features = volume_slot_attention(local_features, num_slots)

    # Step 4: Compositional NeRF Decoder - Estimate density and color per object
    object_densities = []
    object_colors = []
    for n in range(num_slots):
        sigma, color = compositional_decoder(local_features, global_features, directions, n)
        object_densities.append(sigma)
        object_colors.append(color)

    # Step 5: Re-combine and Volume Render
    rendered_color = volume_render_integration(object_densities, object_colors)
    return rendered_color

def dynamics_update(grid, timestamps):
    # [G] Time-conditioned feature
```

## Sources
[S1] DynaVol: Unsupervised Learning for Dynamic Scenes through Object-Centric Voxelization, https://doi.org/10.48550/arxiv.2305.00393, fetched 2026-10-26 (unofficial)
