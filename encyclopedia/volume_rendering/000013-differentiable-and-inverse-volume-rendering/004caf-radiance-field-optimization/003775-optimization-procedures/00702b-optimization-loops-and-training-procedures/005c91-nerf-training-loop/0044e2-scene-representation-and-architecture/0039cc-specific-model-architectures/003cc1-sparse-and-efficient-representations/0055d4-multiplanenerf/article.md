# MultiPlaneNeRF

Also called: MultiPlane NeRF

## Overview
MultiPlaneNeRF is a neural radiance field (NeRF) variant that replaces trainable 3D representations with a fixed set of pre-existing 2D images [S1]. It solves the long training times and poor generalization to unseen data found in vanilla NeRF by decoupling the scene representation from the neural decoder [S1]. Unlike vanilla NeRF, which encodes object shape and color in network weights requiring separate training per object, MultiPlaneNeRF uses a non-trainable planar representation, enabling a small implicit decoder to generalize across many objects or classes [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $n$ training images $I_i$ for $i = 1, \dots, n$, each with resolution $N \times N \times 3$ [S1]. A 3D point coordinate $\mathbf{x} = (x, y, z)$ [S1]. A viewing direction $\mathbf{d}$ [S1]. For generalization tasks, camera positions $P(I_i)$ for each image $I_i$ [S1].
*   **Outputs:** RGB color $\mathbf{c}$ and volume density $\sigma$ [S1].

**Data Structures:**
*   **Image Representation:** The $n$ images $I_i$ are stored as part of the model architecture and must be stored with the model weights [S1]. These images are non-trainable [S1].
*   **Aggregate Information Vector:** For a 3D point $\mathbf{x}$, the input to the decoder is an aggregate vector $\mathbf{Z}(\mathbf{x})$ [S1].
    *   In the standard rendering setup, $\mathbf{Z}(\mathbf{x}) \in \mathbb{R}^{5n}$ [S1].
    *   In the generalization setup, $\mathbf{Z}(\mathbf{x}) \in \mathbb{R}^{8n}$ [S1].

**Numbered Steps:**
1.  **Image Splitting:** Split the initial set of $n$ 2D training images into two subsets: the first subset builds the 2D representation used as input to the decoder, and the second subset is utilized as a training set to calculate the decoder weights [S1].
2.  **Projection:** For a 3D point $\mathbf{x} = (x, y, z)$, apply projection on each of the $n$ given 2D images $I_i$ to obtain 2D coordinates $\mathbf{z}_{I_i}$ [S1].
    $$ \text{Pr}(\mathbf{x}, I_i) = \mathbf{z}_{I_i} \in \mathbb{R}^2 $$
    where $\mathbf{z}_{I_i}$ represents the point in $\mathbb{R}^2$ created by projecting $\mathbf{x}$ on image $I_i$ [S1].
3.  **Color Sampling:** Obtain RGB color from the 2D images at the projected coordinates $\mathbf{z}_{I_i}$ using linear interpolation to handle rays not crossing pixel centers [S1]. Let $\mathbf{I}_i[\mathbf{z}_{I_i}] \in \mathbb{R}^3$ be the RGB color of position $\mathbf{z}_{I_i}$ on image $I_i$ [S1].
4.  **Aggregation:** Concatenate the projected coordinates and sampled colors for all $n$ images to form the input vector $\mathbf{Z}(\mathbf{x})$ [S1].
    *   Standard Input:
        $$ \mathbf{Z}(\mathbf{x}) = [\mathbf{I}_1[\mathbf{z}_{I_1}], \mathbf{z}_{I_1}, \dots, \mathbf{I}_n[\mathbf{z}_{I_n}], \mathbf{z}_{I_n}] \in \mathbb{R}^{5n} $$
        where the vector consists of $n$ blocks of $[\text{RGB}, \text{coord}]$, each of size $3+2=5$ [S1].
    *   Generalization Input:
        $$ \mathbf{Z}(\mathbf{x}) = [\mathbf{I}_1[\mathbf{z}_{I_1}], \mathbf{z}_{I_1}, P(I_1), \dots, \mathbf{I}_n[\mathbf{z}_{I_n}], \mathbf{z}_{I_n}, P(I_n)] \in \mathbb{R}^{8n} $$
        where $P(I_i)$ is the position of the camera dedicated to image $I_i$ [S1].
5.  **Decoding:** Pass the aggregated input $\mathbf{Z}(\mathbf{x})$ (and viewing direction $\mathbf{d}$) to the implicit decoder $F_{\text{MultiPlaneNeRF}}$ to produce RGB color $\mathbf{c}$ and volume density $\sigma$ [S1].
    $$ F_{\text{MultiPlaneNeRF}}(\mathbf{x}, \mathbf{d}, I_1, \dots, I_n; \Theta) = (\mathbf{c}, \sigma) $$
    For generalization:
    $$ F_{\text{MultiPlaneNeRF}}(\mathbf{x}, \mathbf{d}; \Theta, I_1, P(I_1), \dots, I_n, P(I_n)) = (\mathbf{c}, \sigma) $$
    where $\Theta$ are the decoder parameters [S1].
6.  **Rendering:** Use the standard NeRF volume rendering procedure with the predicted $\mathbf{c}$ and $\sigma$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def project_point_to_image(point_3d, camera_intrinsics, camera_pose):
    """Projects 3D point to 2D image coordinates."""
    # Transform to camera space
    point_cam = camera_pose @ np.append(point_3d, 1.0)
    point_cam = point_cam[:3]
    # Project to normalized coordinates
    point_norm = np.linalg.inv(camera_intrinsics) @ point_cam
    # Project to pixel coordinates
    u = point_norm[0] / point_norm[2]
    v = point_norm[1] / point_norm[2]
    return np.array([u, v])

def linear_interpolate_color(image, u, v):
    """Bilinear interpolation for RGB color at non-integer coordinates."""
    H, W, _ = image.shape
    v_floor = int(np.floor(v))
    u_floor = int(np.floor(u))
    v_ceil = v_floor + 1
    u_ceil = u_floor + 1
    # Clamp to valid pixel indices
    v_floor = np.clip(v_floor, 0, H - 2)
    u_floor = np.clip(u_floor, 0, W - 2)
    v_ceil = np.clip(v_ceil, 0, H - 1)
    u_ceil = np.clip(u_ceil, 0, W - 1)
    # Image indexing is [row, col] -> [v, u]
    c00 = image[v_floor, u_floor]
    c01 = image[v_floor, u_ceil]
    c10 = image[v_ceil, u_floor]
    c11 = image[v_ceil, u_ceil]
    du = u - u_floor
    dv = v - v_floor
    top = c00 * (1 - du) + c01 * du
    bottom = c10 * (1 - du) + c11 * du
    return top * (1 - dv) + bottom * dv

def multi_plane_nerf_forward(point_3d, direction, images, camera_poses, camera_intrinsics, decoder, use_camera_pos=False):
    """Forward pass computing aggregate input and decoding."""
    n = len(images)
    aggregated_input = []
    for i in range(n):
        z_i = project_point_to_image(point_3d, camera_intrinsics[i], camera_poses[i])
        color_i = linear_interpolate_color(images[i], z_i[0], z_i[1])
        block = np.concatenate([color_i, z_i])
        aggregated_input.append(block)
        if use_camera_pos:
            # Camera center in world coordinates from world-to-camera pose
            R = camera_poses[i][:3, :3]
            t = camera_poses[i][:3, 3]
            cam_center = -R.T @ t
            aggregated_input.append(cam_center)
    Z = np.concatenate(aggregated_input)
    return decoder(Z, direction)

def sample_rays_for_image(camera_pose, image_h, image_w):
    """Generates ray origins and directions for each pixel."""
    origins = []
    directions = []
    for i in range(image_h):
        for j in range(image_w):
            origin = camera_pose[:3, 3]
            direction = camera_pose[:3, :3] @ np.array([j - image_w / 2, image_h / 2 - i, -1.0])
            direction /= np.linalg.norm(direction)
            origins.append(origin)
            directions.append(direction)
    return origins, directions

def sample_points_along_ray(origin, direction, num_samples=128, near=0.1, far=10.0):
    """Samples points along a ray."""
    t_vals = np.linspace(near, far, num_samples)
    points = origin + direction * t_vals[:, np.newaxis]
    return points, t_vals

def volume_render(points, colors, densities, t_vals):
    """Standard NeRF volume rendering."""
    deltas = np.diff(t_vals, prepend=t_vals[0])
    densities = np.maximum(densities, 1e-6)
    alphas = 1.0 - np.exp(-densities * deltas)
    transmittance = np.cumprod(1.0 - alphas + 1e-10)
    transmittance = np.roll(transmittance, 1)
    transmittance[0] = 1.0
    weights = alphas * transmittance
    rendered_color = np.sum(weights[:, np.newaxis] * colors, axis=0)
    return rendered_color

def compute_loss(rendered_color, ground_truth_color):
    """Computes mean squared error loss."""
    return np.mean((rendered_color - ground_truth_color) ** 2)

def update_decoder(decoder, loss, learning_rate=0.001):
    """Performs a gradient descent step on decoder parameters."""
    # [G] Standard optimizer step; in practice calls optimizer.step() on decoder weights.
    pass

def train_multi_plane_nerf(rep_images, loss_images, rep_poses, loss_poses, intrinsics, decoder, epochs=40000):
    """Training loop."""
    for epoch in range(epochs):
        # The training procedure involves images from many different objects.
        # Each training batch has images of various objects taken from different positions.
        rep_img = rep_images[0]
        gt_img = loss_images[0]
        gt_pose = loss_poses[0]
        # Sample rays and points
        origins, directions = sample_rays_for_image(gt_pose, *gt_img.shape[:2])
        for origin, direction in zip(origins, directions):
            points, t_vals = sample_points_along_ray(origin, direction)
            colors, densities = [], []
            for point in points:
                c, s = multi_plane_nerf_forward(point, direction, [rep_img], [rep_poses[0]], intrinsics, decoder)
                colors.append(c)
                densities.append(s)
            rendered = volume_render(points, np.array(colors), np.array(densities), t_vals)
            # Ground truth color at ray pixel location
            gt_color = gt_img[int(direction[1] * 100), int(direction[0] * 100)]
            loss = compute_loss(rendered, gt_color)
            update_decoder(decoder, loss)
```

**Parameters:**
*   **Number of images ($n$):** The dimension of the aggregate information vector $\mathbf{Z}$ is $\mathbb{R}^{5n}$ (or $\mathbb{R}^{8n}$ for generalization) [S1]. The model obtains better results when the number of images in the representation increases [S1].
*   **Image Resolution:** The images have resolution $N \times N \times 3$ [S1]. Better results are obtained when trained images and expected image resolution match (e.g., training on 200x200 images for 800x800 rendering) [S1].
*   **Decoder Size:** The evaluation network uses $\sim 0.5$M parameters [S1].
*   **Training Epochs:** 40k epochs [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** Rays do not cross pixel centers exactly; linear interpolation is required to obtain color at projected coordinates [S1].
*   **Generalization vs. Quality:** The main limitation of the model is the trade-off between rendering quality and generalization properties [S1]. By training the model on a large dataset, we get a slightly worse quality than training each object separately [S1].
*   **Camera Positions:** In the case of training on one element, camera positions do not change rendering results, so they are used only in generalization tasks [S1].

## Operating characteristics
*   **Time and Memory Complexity:** The model uses fewer parameters than other hybrid methods because the representation is explicit and non-trainable, requiring no optimized data structures during training [S1]. The decoder is small ($\sim 0.5$M parameters) [S1].
*   **Measured Performance:** MultiPlaneNeRF achieves results comparable to state-of-the-art models for synthesizing new views [S1]. On ShapeNet Cars, it achieved a PSNR of 24.79 (test) compared to Auto-encoder's 20.86 [S1]. On Diffuse Synthetic 360, it achieved 24.26 (test) vs Auto-encoder's 14.18 [S1].
*   **Scaling:** The model can generalize across different classes by training on a large dataset [S1].
*   **Strengths:** No trainable 3D representation scheme; efficient processing by a shallow decoder; generalization to unseen objects by changing the image-based representation without additional training [S1].
*   **Limitations:** Slightly worse rendering quality when trained on a large dataset compared to per-object training [S1].

## Background
MultiPlaneNeRF was proposed to address the limitations of vanilla NeRF, specifically long training times and poor generalization to unseen data [S1]. It builds on the concept of using non-trainable representations, similar to TriPlane models, but uses pre-existing 2D images instead of learned planes [S1]. The method was demonstrated to be usable as a component in large generative models like GANs, specifically in MultiPlaneGAN, replacing the TriPlane decoder in the EG3D architecture [S1].

## Sources
[S1] MultiPlaneNeRF: Neural radiance field with non-trainable representation, https://doi.org/10.1016/j.eswa.2025.127350, fetched 2026-10-29
