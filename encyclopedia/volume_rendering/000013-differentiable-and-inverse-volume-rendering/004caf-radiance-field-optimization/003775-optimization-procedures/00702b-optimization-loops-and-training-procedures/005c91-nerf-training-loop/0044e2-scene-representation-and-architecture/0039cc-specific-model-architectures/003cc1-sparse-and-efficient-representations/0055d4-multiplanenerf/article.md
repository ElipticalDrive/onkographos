# MultiPlaneNeRF

Also called: MultiPlane NeRF

## Overview
MultiPlaneNeRF is a radiance field representation that replaces trainable 3D parameters (such as voxel grids or learned feature planes) with a fixed set of pre-existing 2D images [S1]. It solves the problems of long training times and poor generalization to unseen data found in vanilla NeRF by decoupling the scene representation from the neural network weights [S1]. Unlike siblings like [Quadri-Plane Radiance Fields](11128-quadri-plane-radiance-fields.md) which use learned feature planes, MultiPlaneNeRF uses non-trainable, explicit 2D images as the spatial prior, allowing a small implicit decoder to generalize across many objects by simply swapping the input images [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $n$ training images $I_i$ for $i = 1, \dots, n$, each with resolution $N \times N \times 3$ [S1]. For generalization tasks, the camera positions $P(I_i)$ corresponding to each image are also provided [S1]. A 3D point $\mathbf{x} = (x, y, z)$ and a viewing direction $\mathbf{d}$ [S1].
*   **Outputs:** Volume density $\sigma$ and color $\mathbf{c}$ (RGB) [S1].

**Data Structures:**
*   **Image Representation:** The $n$ images are stored as fixed tensors [S1]. They are part of the model architecture and must be stored with the model weights [S1].
*   **Aggregate Vector $Z$:** A vector constructed for each 3D point $\mathbf{x}$ containing projected coordinates and interpolated colors from the $n$ images [S1].
    *   Standard dimension: $\mathbb{R}^{5n}$ [S1].
    *   Generalization dimension: $\mathbb{R}^{8n}$ [S1].

**Numbered Steps:**

1.  **Image Splitting:** Split the initial set of $n$ 2D training images into two subsets [S1]. Subset 1 builds the 2D representation used as input to the decoder [S1]. Subset 2 is utilized as a training set to calculate the weights of the implicit decoder [S1]. For generalization experiments, the model trains on a dataset (e.g., ShapeNet) containing multiple objects, where each object has its own set of images [S1].
2.  **Projection:** For a given 3D point $\mathbf{x} = (x, y, z)$, project it onto each of the $n$ images $I_i$ to obtain 2D coordinates $\mathbf{z}_{I_i}$ [S1].
    $$
    \text{Pr}(\mathbf{x}, I_i) = \mathbf{z}_{I_i} \in \mathbb{R}^2
    $$
    where $\mathbf{z}_{I_i}$ represents the point in $\mathbb{R}^2$ created by projecting $\mathbf{x}$ on image $I_i$ [S1]. This uses the world-to-camera transformation defined by the camera pose of $I_i$ [S1].
3.  **Color Interpolation:** Obtain the RGB color from each image $I_i$ at the projected coordinate $\mathbf{z}_{I_i}$ using linear interpolation [S1]. This handles rays that do not cross pixel centers exactly [S1].
    $$
    \mathbf{c}_{I_i} = I_i[\mathbf{z}_{I_i}] \in \mathbb{R}^3
    $$
4.  **Aggregate Vector Construction:** Concatenate the projected coordinates and the interpolated colors to form the input vector $Z(\mathbf{x})$ [S1].
    *   **Standard Mode (Single Object/No Generalization):**
        $$
        Z(\mathbf{x}) = [\mathbf{c}_{I_1}, \mathbf{z}_{I_1}, \dots, \mathbf{c}_{I_n}, \mathbf{z}_{I_n}] \in \mathbb{R}^{5n}
        $$
        where $\mathbf{c}_{I_i} \in \mathbb{R}^3$ is the RGB color and $\mathbf{z}_{I_i} \in \mathbb{R}^2$ is the 2D coordinate [S1].
    *   **Generalization Mode (Multi-Object):** Add the camera position $P(I_i)$ for each image to the vector [S1].
        $$
        Z(\mathbf{x}) = [\mathbf{c}_{I_1}, \mathbf{z}_{I_1}, P(I_1), \dots, \mathbf{c}_{I_n}, \mathbf{z}_{I_n}, P(I_n)] \in \mathbb{R}^{8n}
        $$
        where $P(I_i)$ is the position of the camera dedicated to image $I_i$ [S1].
5.  **Implicit Decoding:** Pass the aggregate vector $Z(\mathbf{x})$ and the viewing direction $\mathbf{d}$ to the implicit decoder $F_{\text{MultiPlaneNeRF}}$ to produce the color $\mathbf{c}$ and density $\sigma$ [S1].
    $$
    F_{\text{MultiPlaneNeRF}}(\mathbf{x}, \mathbf{d}, I_1, \dots, I_n; \Theta) = (\mathbf{c}, \sigma)
    $$
    In generalization mode:
    $$
    F_{\text{MultiPlaneNeRF}}(\mathbf{x}, \mathbf{d}; \Theta, I_1, P(I_1), \dots, I_n, P(I_n)) = (\mathbf{c}, \sigma)
    $$
    The decoder $\Theta$ is a small neural network (MLP) [S1].
6.  **Rendering:** Compute the pixel color $C(\mathbf{r})$ via volumetric rendering using the standard NeRF integral [S1].
    $$
    C(\mathbf{r}) = \sum_{i=1}^N T_i \alpha_i \mathbf{c}_i, \quad \text{where } \alpha_i = 1 - \exp(-\sigma_i \delta_i), \quad T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)
    $$
    where $\delta_i$ is the distance between samples [S1].
7.  **Training:** Single-object training optimizes the decoder weights $\Theta$ using the second subset of images as ground truth [S1]. Generalization training runs on a large dataset of various objects, sampling random renders from random objects in each batch [S1]. The model trains for approximately 40k epochs [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def project_point_to_image(point_3d, camera_pose, image_shape):
    """Projects 3D point to 2D image coordinates using camera pose."""
    point_cam = camera_pose @ np.append(point_3d, 1.0)
    if point_cam[2] <= 0:
        return np.array([0.0, 0.0])
    u = point_cam[0] / point_cam[2]
    v = point_cam[1] / point_cam[2]
    return np.array([u, v])

def interpolate_color(image_tensor, uv_coords):
    """Linearly interpolates RGB color from image_tensor at uv_coords."""
    h, w, _ = image_tensor.shape
    u = np.clip(uv_coords[0], 0, w - 1)
    v = np.clip(uv_coords[1], 0, h - 1)
    u0, v0 = int(np.floor(u)), int(np.floor(v))
    u1, v1 = min(u0 + 1, w - 1), min(v0 + 1, h - 1)
    wa = u - u0
    wb = v - v0
    c00 = image_tensor[v0, u0]
    c01 = image_tensor[v0, u1]
    c10 = image_tensor[v1, u0]
    c11 = image_tensor[v1, u1]
    return (1 - wa) * (1 - wb) * c00 + wa * (1 - wb) * c01 + (1 - wa) * wb * c10 + wa * wb * c11

def build_aggregate_vector(point_3d, images, camera_positions=None, use_generalization=False):
    """Constructs the input vector Z for the decoder."""
    n = len(images)
    components = []
    for i in range(n):
        uv = project_point_to_image(point_3d, images[i].camera_pose, images[i].shape)
        color = interpolate_color(images[i].data, uv)
        components.append(color)
        components.append(uv)
        if use_generalization and camera_positions is not None:
            components.append(camera_positions[i])
    return np.concatenate(components)

def multi_plane_nerf_forward(point_3d, view_dir, images, decoder, camera_positions=None, use_generalization=False):
    """Main forward pass of MultiPlaneNeRF."""
    Z = build_aggregate_vector(point_3d, images, camera_positions, use_generalization)
    return decoder(Z, view_dir)

def render_ray(ray_origin, ray_direction, t_near, t_far, num_samples, images, decoder, camera_positions=None, use_generalization=False):
    """Renders a single ray using volumetric rendering."""
    t_vals = np.linspace(t_near, t_far, num_samples)
    deltas = np.diff(t_vals, prepend=t_near)
    points_3d = ray_origin + ray_direction * t_vals
    sigma_list = []
    color_list = []
    for point in points_3d:
        sigma, color = multi_plane_nerf_forward(point, ray_direction, images, decoder, camera_positions, use_generalization)
        sigma_list.append(sigma)
        color_list.append(color)
    sigma = np.array(sigma_list)
    color = np.array(color_list)
    alpha = 1.0 - np.exp(-sigma * deltas)
    T = np.cumprod(np.concatenate([[1.0], 1.0 - alpha[:-1]]))
    return np.sum(T * alpha * color, axis=0)
```

**Parameters:**
*   $n$: Number of input images. Typical values depend on the dataset (e.g., 50 images per object in ShapeNet experiments) [S1].
*   $N$: Resolution of input images (e.g., $200 \times 200$) [S1].
*   Decoder Size: $\sim 0.5$ million parameters [S1].
*   Training Epochs: 40k [S1].

**Edge Cases and Pitfalls:**
*   **Interpolation:** Rays may not cross pixel centers exactly; linear interpolation is required to obtain color values [S1].
*   **Generalization vs. Quality:** Training on a large dataset results in slightly worse rendering quality compared to training each object separately [S1].
*   **Camera Positions:** Camera positions $P(I_i)$ are only added to the input decoder for generalization tasks; they do not change rendering results for single-object training [S1].

## Operating characteristics
*   **Time Complexity:** Training time is significantly reduced compared to vanilla NeRF because the 3D representation is non-trainable (fixed images) and only a small implicit decoder is trained [S1].
*   **Memory Complexity:** The model stores $n$ images of resolution $N \times N \times 3$ along with the decoder weights [S1]. This is more memory-efficient than large voxel grids or high-resolution feature planes used in some other sparse methods [S1].
*   **Performance:** Achieves results comparable to state-of-the-art models (like vanilla NeRF and voxel-based NSFV) with fewer parameters [S1].
*   **Strengths:**
    *   Generalizes to unseen objects by simply changing the input images without retraining the decoder [S1].
    *   Can be used as a component in large generative models (e.g., GANs) [S1].
    *   Interpolation between objects is possible by mixing images from two different objects [S1].
*   **Limitations:**
    *   Trade-off between rendering quality and generalization; large dataset training yields slightly lower quality than per-object training [S1].
    *   Requires pre-existing 2D images for the representation [S1].

## Background
MultiPlaneNeRF was introduced to address the limitations of vanilla NeRF, specifically long training times and poor generalization to unseen data [S1]. It builds on the idea of using non-trainable representations, similar to voxel-based methods but using 2D images instead of voxels [S1]. The method was proposed by researchers associated with the publication "MultiPlaneNeRF: Neural radiance field with non-trainable representation" [S1]. It has been used in the MultiPlaneGAN architecture, replacing the TriPlane decoder in EG3D GAN [S1].

## Sources
[S1] MultiPlaneNeRF: Neural radiance field with non-trainable representation, https://doi.org/10.1016/j.eswa.2025.127350, fetched 2026-10-29
