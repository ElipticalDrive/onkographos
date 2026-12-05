# MultiPlaneNeRF

Also called: MultiPlane NeRF

## Overview
MultiPlaneNeRF is a NeRF variant that replaces trainable 3D representations (such as voxels or learned planes) with a fixed set of $n$ pre-existing 2D images as a non-trainable planar representation [S1]. It solves the problems of long training times and poor generalization to unseen data found in vanilla NeRF by projecting 3D points onto these 2D images to create an aggregate input vector for a small implicit decoder [S1]. Unlike siblings like [AdaNeRF](6195-adanerf.md) or [Quadri-Plane Radiance Fields](11128-quadri-plane-radiance-fields.md) which learn features on planes, MultiPlaneNeRF uses static, non-trainable image data, enabling the decoder to generalize across many objects by changing only the input images without retraining the network weights [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $n$ training images $I_i$ for $i = 1, \dots, n$, each with resolution $N \times N \times 3$ [S1]. For generalization tasks, camera positions $P(I_i)$ associated with each image are also provided [S1]. A 3D point coordinate $\mathbf{x} = (x, y, z)$ and viewing direction $\mathbf{d}$ [S1].
*   **Outputs:** RGB color $\mathbf{c}$ and volume density $\sigma$ [S1].

**Data Structures:**
*   **Image Representation:** The $n$ images $I_i$ are stored as part of the model architecture and must be stored with the model weights [S1]. They are non-trainable [S1].
*   **Aggregate Information Vector:** The input to the decoder is an aggregated vector $Z(\mathbf{x})$.
    *   For standard rendering: $Z(\mathbf{x}) \in \mathbb{R}^{5n}$ [S1].
    *   For generalization tasks: $Z(\mathbf{x}) \in \mathbb{R}^{8n}$ [S1].

**Numbered Steps:**
1.  **Image Splitting:** Split the initial set of $n$ 2D training images into two subsets: the first subset builds the 2D representation used as input to the implicit decoder, and the second subset is utilized as a training set to calculate the weights of the decoder [S1].
2.  **Projection:** For a 3D point $\mathbf{x} = (x, y, z)$, apply projection on each of the $n$ given 2D images $I_i$ to obtain 2D coordinates $\mathbf{z}_{I_i} \in \mathbb{R}^2$ [S1].
    $$ \text{Pr}(\mathbf{x}, I_i) = \mathbf{z}_{I_i} \in \mathbb{R}^2 $$
    where $\mathbf{z}_{I_i}$ represents the point in $\mathbb{R}^2$ created by projecting $\mathbf{x}$ on image $I_i$ [S1].
3.  **Color Sampling:** Obtain RGB color from the 2D images at the projected coordinates using linear interpolation to handle rays not crossing pixel centers [S1]. Let $I_i[\mathbf{z}_{I_i}] \in \mathbb{R}^3$ be the RGB color of position $\mathbf{z}_{I_i}$ on image $I_i$ [S1].
4.  **Aggregation:** Concatenate the projected coordinates and sampled colors for all $n$ images to form the input vector $Z(\mathbf{x})$ [S1].
    *   Standard case:
        $$ Z(\mathbf{x}) = [I_1[\mathbf{z}_{I_1}], \mathbf{z}_{I_1}, \dots, I_n[\mathbf{z}_{I_n}], \mathbf{z}_{I_n}] \in \mathbb{R}^{5n} $$
        where each term $[I_i[\mathbf{z}_{I_i}], \mathbf{z}_{I_i}]$ contributes 5 dimensions (3 for RGB, 2 for coordinates) [S1].
    *   Generalization case: Include camera positions $P(I_i)$:
        $$ Z(\mathbf{x}) = [I_1[\mathbf{z}_{I_1}], \mathbf{z}_{I_1}, P(I_1), \dots, I_n[\mathbf{z}_{I_n}], \mathbf{z}_{I_n}, P(I_n)] \in \mathbb{R}^{8n} $$
        where $P(I_i)$ is the position of the camera dedicated to image $I_i$ [S1].
5.  **Decoding:** Pass the aggregated input $Z(\mathbf{x})$ to the implicit decoder $F_{\text{MultiPlaneNeRF}}$ along with the viewing direction $\mathbf{d}$ to produce RGB color $\mathbf{c}$ and volume density $\sigma$ [S1].
    $$ F_{\text{MultiPlaneNeRF}}(\mathbf{x}, \mathbf{d}, I_1, \dots, I_n; \Theta) = (\mathbf{c}, \sigma) $$
    For generalization:
    $$ F_{\text{MultiPlaneNeRF}}(\mathbf{x}, \mathbf{d}; \Theta, I_1, P(I_1), \dots, I_n, P(I_n)) = (\mathbf{c}, \sigma) $$
    where $\Theta$ are the decoder parameters [S1].
6.  **Rendering:** Use the standard NeRF volume rendering procedure with the predicted $\mathbf{c}$ and $\sigma$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def multi_plane_nerf_forward(x, d, images, camera_positions=None):
    """
    x: (3,) 3D point coordinates
    d: (3,) viewing direction
    images: list of n images, each (N, N, 3)
    camera_positions: list of n camera positions, each (3,) or None
    """
    n = len(images)
    aggregated_input = []
    
    for i in range(n):
        I_i = images[i]
        # Step 2: Project 3D point to 2D image coordinates
        # Pr(x, I_i) = z_I_i
        z_I_i = project_3d_to_2d(x, I_i) # Returns (2,)
        
        # Step 3: Sample RGB color using linear interpolation
        # I_i[z_I_i] in R^3
        color = sample_image_color(I_i, z_I_i) # Returns (3,)
        
        # Step 4a: Concatenate color and coordinates
        # Contribution: [color, z_I_i] -> (3 + 2) = 5 dims
        aggregated_input.append(torch.cat([color, z_I_i]))
        
        # Step 4b: If generalization, add camera position
        if camera_positions is not None:
            P_I_i = camera_positions[i] # Returns (3,)
            aggregated_input.append(P_I_i)
            
    # Concatenate all contributions
    # Standard: R^(5n), Generalization: R^(8n)
    Z = torch.cat(aggregated_input)
    
    # Step 5: Decode
    # F_MultiPlaneNeRF(Z, d; Theta) -> (c, sigma)
    c, sigma = implicit_decoder(Z, d)
    
    return c, sigma

def project_3d_to_2d(x, image):
    """
    Projects 3D point x onto the 2D image plane.
    Assumes standard camera projection matrix is available or derived from image context.
    Returns 2D coordinates (u, v).
    """
    # Implementation detail: This requires the camera intrinsics/extrinsics 
    # associated with the image. The source states "Using the same transformation, 
    # we can reverse the process to obtain world-to-camera" [S1].
    # For a specific image I_i, we assume its camera pose is known.
    # x_cam = R_inv * (x - t)
    # u, v = K * x_cam
    # Return normalized or pixel coordinates as required by sampling.
    # [G] Placeholder for specific projection math based on image metadata.
    pass

def sample_image_color(image, uv_coords):
    """
    Samples RGB color from image at uv_coords using linear interpolation.
    uv_coords: (2,) float coordinates (e.g., normalized or pixel).
    """
    # [G] Standard bilinear interpolation from image tensor at uv_coords.
    pass
```

**Parameters:**
*   $n$: Number of images in the representation. The dimension of the aggregate vector is $\mathbb{R}^{5n}$ (standard) or $\mathbb{R}^{8n}$ (generalization) [S1].
*   $N$: Resolution of input images, typically $200 \times 200$ in experiments [S1].
*   Decoder Parameters $\Theta$: The implicit decoder uses $\sim 0.5$M parameters [S1].

**Edge Cases and Pitfalls:**
*   **Training on Large Datasets:** Training on a large dataset results in slightly worse rendering quality compared to training each object separately [S1].
*   **Resolution Matching:** Better results are obtained when the resolution of the training images matches the expected image resolution during rendering [S1].
*   **Camera Positions:** Camera positions are only added to the input decoder for generalization tasks; they do not change rendering results for single-object training [S1].

## Subtopics

### MultiPlaneGAN
A GAN-based generative model that uses the MultiPlaneNeRF decoder as a component, replacing the TriPlane decoder in architectures like EG3D [S1]. It produces interpretable representations since the planes are 2D images with three RGB channels [S1].

### Object Interpolation
The model can mix images from two objects (using $k$ images from the first and $n-k$ from the second) to produce a transition/interpolation between objects [S1].

## Operating characteristics
*   **Time and Memory Complexity:** The model uses fewer parameters than other hybrid methods (like voxel-based or TriPlane) because the representation is non-trainable and explicit [S1]. The decoder is small ($\sim 0.5$M parameters) [S1].
*   **Measured Performance:** MultiPlaneNeRF achieves results comparable to state-of-the-art models (including vanilla NeRF and voxel-based NSFV) for synthesizing new views [S1]. In generalization tasks on ShapeNet, it obtains slightly better results than auto-encoder-based architectures like Points2NeRF [S1].
*   **Scaling:** Performance improves when the number of images in the representation increases [S1].
*   **Strengths:** Solves long training times and poor generalization of vanilla NeRF; allows generalization to unseen objects by changing only the input images without additional training [S1].
*   **Limitations:** Trade-off between rendering quality and generalization; training on a large dataset yields slightly worse quality than training each object separately [S1].

## Background
MultiPlaneNeRF was proposed to address limitations of vanilla NeRF, specifically long training times and poor generalization to unseen data [S1]. It was introduced in the paper "MultiPlaneNeRF: Neural radiance field with non-trainable representation" [S1]. The source code is available at https://github.com/gmum/MultiPlaneNeRF [S1]. It is used in MultiPlaneGAN as a decoder in EG3D GAN architecture, replacing TriPlane [S1].

## Sources
[S1] MultiPlaneNeRF: Neural radiance field with non-trainable representation, https://doi.org/10.1016/j.eswa.2025.127350, fetched 2026-10-29
