# Shared Representation for Repetitive Elements

Also called: Instance Sharing, Shared 3DGS

## Overview
This method improves the 3D reconstruction of repetitive objects by creating a single shared Gaussian representation for all instances of the same object type [S1]. It allows information propagation, such as geometry completion and detail propagation, across instances while handling appearance differences via per-instance offsets [S1]. Unlike standard 3D Gaussian Splatting where each instance is independent, this method shares geometry parameters across instances, improving reconstruction quality for occluded or low-quality regions by leveraging multi-view information from all instances [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Initial camera poses, an initial set of 3D Gaussians for each instance, and a pre-identification of instances belonging to the same object type [S1].
*   **Outputs:** A shared set of 3D Gaussian parameters (position, scale, rotation, opacity, shared SH coefficients) and per-instance parameters (rigid transformation, SH offset coefficients) [S1].

**Data Structures:**
The method maintains two primary data structures for each object type:
1.  **Shared Representation:** A list of Gaussian primitives. Each primitive stores:
    *   $\mathbf{p}_{\text{shared}}$: Position (3 floats) [S1].
    *   $\mathbf{s}_{\text{shared}}$: Scale (3 floats) [S1].
    *   $\mathbf{q}_{\text{shared}}$: Rotation (4 floats, quaternion) [S1].
    *   $\alpha_{\text{shared}}$: Opacity (1 float) [S1].
    *   $\mathbf{c}_{\text{shared}}^{\ell m}$: Shared Spherical Harmonics (SH) coefficients for degree $\ell$ and order $m$ (3 floats per coefficient) [S1].
2.  **Instance Parameters:** For each instance $i$ of the object type:
    *   $\mathbf{T}_i$: Rigid transformation matrix (4x4) mapping instance space to template space [S1].
    *   $\mathbf{c}_{\text{offset}, i}^{\ell m}$: Per-instance SH offset coefficients (3 floats per coefficient) [S1].

**Numbered Steps:**
1.  Transform all instance Gaussians into a common template coordinate system using computed rigid transformations [S1].
2.  Create the initial shared representation by taking the union of all instances in this common coordinate system [S1].
3.  For each Gaussian primitive, share all parameters (position, scale, rotation, opacity) across all instances of the same object [S1].
4.  Decompose Spherical Harmonics (SH) coefficients into a shared component and an instance-specific offset term [S1].
5.  Optimization: Replace each instance with a reference to the shared representation [S1]. Apply per-instance geometric transform and SH offset during rendering [S1]. Propagate gradients from all instances to the shared representation [S1]. Jointly optimize shared geometry, SHs, and pose parameters using gradient descent [S1].

**Formula:**
$$
\mathbf{c}^{\ell m} = \lambda \mathbf{c}_{\text{shared}}^{\ell m} + (1 - \lambda) \mathbf{c}_{\text{offset}}^{\ell m}
$$
where $\ell$ is the SH degree, $m$ is the order, $\mathbf{c}_{\text{shared}}^{\ell m}$ is the shared SH coefficient, $\mathbf{c}_{\text{offset}}^{\ell m}$ is the per-instance offset coefficient, and $\lambda$ is a mixing weight set to 0.8 [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def initialize_shared_representation(instances):
    instance_transforms = []
    for instance in instances:
        # Run ICP on Gaussian centers, initialized with coarse pose [S1]
        # Standard ICP algorithm to find rigid transform [G]
        T = instance['initial_pose']
        instance_transforms.append(T)

    template_gaussians = []
    for instance, T in zip(instances, instance_transforms):
        for g in instance['gaussians']:
            pos_new = T[:3, :3] @ g['pos'] + T[:3, 3]
            template_gaussians.append({**g, 'pos': pos_new})

    return template_gaussians, instance_transforms

def compute_sh_coefficients(c_shared, c_offset, lam):
    # Formula: c^lm = lambda * c_shared^lm + (1 - lambda) * c_offset^lm [S1]
    return lam * c_shared + (1 - lam) * c_offset

def render_shared_instance(shared_gaussians, instance_transform, instance_sh_offsets, camera):
    # Replace each instance with a reference to the shared representation [S1]
    # Apply per-instance geometric transform and SH offset during rendering [S1]
    rendered_image = [0.0] * (camera.width * camera.height * 3)
    for g in shared_gaussians:
        pos_new = instance_transform[:3, :3] @ g['pos'] + instance_transform[:3, 3]
        c_lm = compute_sh_coefficients(g['sh_shared'], instance_sh_offsets, lam=0.8)
        # Standard 2D Gaussian rasterization accumulates to rendered_image [G]
        rasterize_2d_gaussian(rendered_image, pos_new, g['scale'], g['rot'], c_lm, camera)
    return rendered_image

def optimize_shared_representation(shared_gaussians, instances, instance_transforms, instance_sh_offsets, camera_poses, lr):
    # Jointly optimize shared geometry, SHs, and pose parameters using gradient descent [S1]
    # Propagate gradients from all instances to the shared representation [S1]
    for epoch in range(100):
        total_loss = 0.0
        for i, instance in enumerate(instances):
            rendered = render_shared_instance(shared_gaussians, instance_transforms[i], instance_sh_offsets[i], camera_poses[i])
            loss = compute_mse_loss(rendered, instance['gt_image'])
            # Apply an l1 penalty to the offset parameters to encourage them to be small [S1]
            loss += 0.1 * sum(abs(x) for x in instance_sh_offsets)
            total_loss += loss
        # Standard backpropagation and parameter update [G]
        gradients = compute_gradients(total_loss)
        update_parameters(shared_gaussians, gradients, lr, ['pos', 'scale', 'rot', 'opacity', 'sh_shared'])
        update_parameters(instance_sh_offsets, gradients, lr, ['sh_offset'])
        update_parameters(instance_transforms, gradients, lr, ['pose'])
        update_parameters(camera_poses, gradients, lr, ['camera_pose'])

def compute_icp(gaussians, initial_pose):
    # Standard ICP algorithm to find rigid transform [G]
    return initial_pose

def rasterize_2d_gaussian(image, pos, scale, rot, sh, camera):
    # Standard 2D Gaussian splatting accumulation [G]
    pass

def compute_mse_loss(rendered, gt):
    # Standard MSE loss computation [G]
    return sum((r - g)**2 for r, g in zip(rendered, gt)) / len(rendered)

def compute_gradients(loss):
    # Standard backpropagation step [G]
    return {}

def update_parameters(params, gradients, lr, keys):
    # Standard parameter update step [G]
    pass
```

**Parameters:**
*   $\lambda$: Mixing weight for SH decomposition, set to 0.8. Controls the balance between shared appearance and instance-specific appearance [S1].
*   $\lambda_{l1}$: Weight for the $\ell_1$ penalty on offset parameters. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Symmetric Objects:** For symmetric objects (e.g., pawns in the Chessboard scene), the matching procedure finds correspondences based on appearance. Multiple rigid transformations are valid depending on the type of symmetry [S1].
*   **Textureless Objects:** Similar to symmetric objects, multiple valid rigid transformations may exist [S1].
*   **Resolution:** The method handles this by finding one valid transformation during registration, which is sufficient for fine-tuning the shared representation [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Strengths:** Improves reconstruction quality for occluded or low-quality regions by leveraging multi-view information from all instances. Handles appearance differences due to illumination via per-instance SH offsets [S1].
*   **Limitations:** Requires identification of repetitive object types. Not given in the sources.
*   **When to Use:** When reconstructing scenes with repetitive objects (e.g., chess pieces, trees, buildings) where instances share similar geometry but may have appearance variations. Not given in the sources.
*   **When Not to Use:** When objects are unique or have significant geometric variations that cannot be captured by a shared representation. Not given in the sources.

## Background
The method was introduced in "Splat and Replace: 3D Reconstruction with Repetitive Elements" [S1]. It builds on the original codebase of 3D Gaussian Splatting [S1]. The pose refinement step uses ICP [S1].

## Sources
[S1] Splat and Replace: 3D Reconstruction with Repetitive Elements, https://doi.org/10.1145/3721238.3730727, fetched 2026-10-26
