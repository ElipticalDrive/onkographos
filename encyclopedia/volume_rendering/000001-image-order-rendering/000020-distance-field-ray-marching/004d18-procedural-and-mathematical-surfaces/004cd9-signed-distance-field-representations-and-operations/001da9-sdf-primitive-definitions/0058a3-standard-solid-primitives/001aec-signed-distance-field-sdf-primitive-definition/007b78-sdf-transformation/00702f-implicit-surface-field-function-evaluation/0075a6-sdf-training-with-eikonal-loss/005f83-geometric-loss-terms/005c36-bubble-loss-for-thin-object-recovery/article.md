# Bubble Loss for Thin Object Recovery
Also called: Lbubble
## Overview
Bubble Loss is a geometric regularization term designed to recover thin or small objects in Signed Distance Field (SDF) representations where standard training fails due to vanishing gradients [S1]. It addresses the limitation that neural SDFs often ignore small structures because the gradient signal from the radiance loss diminishes rapidly as the distance from the learned surface increases [S1]. Unlike standard depth losses that supervise the zero-level set globally, Bubble Loss specifically targets "bubbles"—3D points derived from depth images corresponding to missing geometry—to enforce zero SDF values and restore gradient flow [S1].
## How it works
**Inputs and Outputs:**
- Input: A minibatch of sampled pixels $P$, depth image $D(u,v)$, camera pose $[R|t]$, and camera intrinsics $K$ [S1].
- Input: The trained or partially trained SDF network $d(x; \theta)$ [S1].
- Output: A scalar loss value $\mathcal{L}_{\text{bubble}}$ [S1].

**Data Structures:**
- $D$: A 2D array of depth values, where $D(u,v)$ is the depth at pixel coordinates $(u,v)$ [S1].
- $P$: A set of pixel indices $(u,v)$ sampled for the current training iteration [S1].

**Steps:**
1. **Sample Pixels:** Select a minibatch of pixels $P$ from the depth image [S1].
2. **Back-project to 3D:** For each pixel $p=(u,v) \in P$, compute the corresponding 3D point $x(p, D)$ in the world coordinate system using the depth value and camera parameters [S1]:
   $$ x(p, D) = t + D(u, v) \cdot R K^{-1} \begin{bmatrix} u \\ v \\ 1 \end{bmatrix} $$
   where $t$ is the camera translation vector, $R$ is the rotation matrix, and $K$ is the intrinsic matrix [S1].
3. **Evaluate SDF:** Query the neural network to obtain the predicted SDF value $d(x)$ at the computed 3D point $x(p, D)$ [S1].
4. **Compute Loss:** Calculate the absolute value of the SDF prediction for each point and sum them over the minibatch [S1]:
   $$ \mathcal{L}_{\text{bubble}} = \sum_{p \in P} |d(x(p, D))| $$

**Pitfalls:**
- **Vanishing Gradients:** In standard SDF training, the radiance loss involves a sigmoid function $\sigma(d) = \frac{1}{1 + e^{-\beta d}}$ [S1]. The derivative $\frac{\partial \sigma}{\partial d}$ vanishes rapidly as the distance $d$ increases, especially when the learned parameter $\beta$ is large [S1]. This prevents gradient flow to thin objects that are not yet close to the zero-level set, causing the network to ignore them [S1]. Bubble Loss circumvents this by directly minimizing $|d(x)|$, which provides a non-vanishing gradient signal even when the SDF value is large, effectively "inserting" a surface at the depth location to guide the SDF growth [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def bubble_loss(depth_image, camera_pose, intrinsics, sdf_network, sampled_pixels):
    """
    Computes the Bubble Loss for thin object recovery.
    
    Args:
        depth_image: 2D array D(u,v) containing depth values.
        camera_pose: Tuple (R, t) representing rotation matrix and translation vector.
        intrinsics: Matrix K for camera intrinsics.
        sdf_network: Function d(x; theta) evaluating the SDF at point x.
        sampled_pixels: List of pixel coordinates [(u1, v1), ...].
        
    Returns:
        Scalar loss value.
    """
    R, t = camera_pose
    K_inv = invert_matrix(intrinsics) # Standard matrix inversion [G]
    loss_sum = 0.0
    
    for u, v in sampled_pixels:
        # 1. Get depth value
        d_val = depth_image[u][v]
        
        # 2. Back-project to 3D world coordinates
        # Homogeneous pixel coordinate
        pixel_homo = (u, v, 1.0)
        
        # Matrix-vector multiplication: K_inv @ pixel_homo
        ray_dir_cam = tuple(sum(K_inv[i][j] * pixel_homo[j] for j in range(3)) for i in range(3))
        
        # Matrix-vector multiplication: R @ ray_dir_cam
        ray_dir_world = tuple(sum(R[i][j] * ray_dir_cam[j] for j in range(3)) for i in range(3))
        
        # Vector addition: t + d_val * ray_dir_world
        x_3d = tuple(t[i] + d_val * ray_dir_world[i] for i in range(3))
        
        # 3. Evaluate SDF at this point
        sdf_val = sdf_network(x_3d)
        
        # 4. Accumulate absolute SDF value
        loss_sum += abs(sdf_val)
        
    return loss_sum

def invert_matrix(M):
    # Standard matrix inversion algorithm (e.g., Gauss-Jordan elimination)
    # Not given in the sources. [G]
    pass
```
## Subtopics

### [SDF Growth Refinement](23288-sdf-growth-refinement.md)
A post-training optimization strategy that uses error-guided sampling to iteratively guide SDF growth from spatial points where missing thin segments meet the existing surface. It builds on the concept of targeting error-prone areas but operates after the initial training phase to further refine thin structures.

## Operating characteristics
- **Complexity:** The computational cost is linear with respect to the number of sampled pixels $|P|$, as it involves a single back-projection and SDF query per pixel [G].
- **Performance:** It is most effective for scenes containing thin structures (e.g., lamp wires, branches) that are otherwise lost during standard SDF optimization [S1].
- **Limitations:** Applying this loss uniformly across all pixels is computationally wasteful for large planar areas that are already well-reconstructed [S1].
- **Scaling:** The loss scales with the number of bubbles inserted; however, since it only requires a forward pass through the SDF network, it integrates efficiently into standard training loops [G].
## Background
Bubble Loss was introduced in the context of *I²-SDF: Intrinsic Indoor Scene Reconstruction and Editing via Raytracing in Neural SDFs* [S1]. The method was developed to address the specific failure mode of neural SDFs in recovering small or thin geometry, which is a common issue in indoor scene reconstruction where such objects constitute a small percentage of the total volume but are visually significant [S1]. The term "bubble" refers to the 3D points derived from depth images [S1].
## Sources
[S1] I²-SDF: Intrinsic Indoor Scene Reconstruction and Editing via Raytracing in Neural SDFs, https://doi.org/10.1109/cvpr52729.2023.01202, fetched 2026-11-01
