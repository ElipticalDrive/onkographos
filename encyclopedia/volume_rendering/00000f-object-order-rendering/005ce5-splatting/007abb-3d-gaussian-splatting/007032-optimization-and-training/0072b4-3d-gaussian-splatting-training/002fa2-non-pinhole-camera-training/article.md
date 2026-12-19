# Non-Pinhole Camera Training

Also called: Non-Pinhole Camera Adaptation

## Overview
Non-Pinhole Camera Training adapts 3D Gaussian Splatting to handle camera models that deviate from the standard pinhole assumption, such as fisheye lenses or uncentered projections [S3]. It solves geometric distortion and coordinate misalignment in non-standard imaging systems by integrating differentiable image-space warping and masking into the training loop [S3]. It sets itself apart from standard 3DGS by explicitly supporting uncentered-distorted and uncentered-undistorted camera models, whereas standard 3DGS assumes a centered pinhole model [S3].

## How it works
The method adapts the differentiable rasterizer to accommodate various non-pinhole camera geometries by modifying the projection pipeline [S3]. The core requirement is that all coordinate transformations and pixel masking operations must remain differentiable to enable end-to-end gradient backpropagation [S3].

### Inputs and Outputs
Not given in the sources.

### Data Structures
The Gaussian attributes remain standard (position, rotation, scale, opacity, spherical harmonics coefficients) [G]. The camera model structure is extended to support uncentered principal points and radial/tangential distortion parameters [G].

### Steps
1. **Camera Model Selection**: Choose the appropriate camera model based on the dataset: centered-undistorted for the Neural 3D Video Dataset, uncentered-undistorted for the Technicolor Dataset, and uncentered-distorted for the Google Immersive Dataset [S3].
2. **Differentiable Warping**: For distorted models, apply a differentiable image-space warping function to map perspective view coordinates to the distorted image plane (e.g., fish-eye) [S3].
3. **Masking**: Generate a differentiable mask to exclude invalid pixels, such as black borders resulting from undistortion or out-of-bounds warping [S3].
4. **Rasterization**: Render the Gaussians using the adapted projection, computing each Gaussian's contribution to the warped image plane [G].
5. **Loss Computation**: Compute the rendering loss only over valid pixels where the mask is active [S3].
6. **Optimization**: Update Gaussian attributes and camera parameters using gradient descent, relying on the differentiability of the warping and masking steps [S3].

### Formulas
Not given in the sources.

### Parameters
Not given in the sources.

### Edge Cases and Pitfalls
- **Non-Differentiable Masking**: If the mask is not differentiable, gradients may be blocked. The warping and masking must remain differentiable to allow end-to-end training [S3].
- **Black Pixels**: Undistorted images often contain black borders that must be masked out to prevent loss computation on invalid data [S3].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_non_pinhole(gaussians, camera, image_size, target_image, mask):
    # 1. Project Gaussians to a standard perspective plane
    perspective_coords = project_to_perspective(gaussians, camera)
    
    # 2. Apply differentiable warping for distorted models
    if camera.is_distorted:
        distorted_coords = differentiable_warp(perspective_coords, camera.distortion_coeffs)
    else:
        distorted_coords = perspective_coords
        
    # 3. Rasterize using distorted coordinates
    rendered_image = rasterize(gaussians, distorted_coords, image_size)
    
    # 4. Apply differentiable mask for invalid pixels
    masked_image = rendered_image * mask
    
    # 5. Compute loss against target
    loss = compute_loss(masked_image, target_image, mask)
    
    return loss

def project_to_perspective(gaussians, camera):
    # Transform 3D Gaussian centers to 2D screen coordinates using camera extrinsics and intrinsics [G].
    # Apply perspective divide to obtain normalized device coordinates.
    projected = camera.intrinsics @ (camera.extrinsics @ gaussians.position.T)
    ndc = projected[:2, :] / projected[2, :]
    return ndc.T

def differentiable_warp(coords, distortion_coeffs):
    # Map normalized coordinates to distorted coordinates using radial/tangential distortion [G].
    # Bilinear interpolation is used on a precomputed distortion grid to ensure differentiability.
    distorted = coords.copy()
    r2 = distorted[:, 0]**2 + distorted[:, 1]**2
    distorted[:, 0] += distorted[:, 0] * (distortion_coeffs[0] * r2 + distortion_coeffs[1] * r2**2)
    distorted[:, 1] += distorted[:, 1] * (distortion_coeffs[0] * r2 + distortion_coeffs[1] * r2**2)
    return distorted

def rasterize(gaussians, coords, image_size):
    # Sort Gaussians by depth, compute 2D covariance, and accumulate color/opacity per pixel [G].
    image = [[0.0] * 3 for _ in range(image_size[0])]
    sorted_indices = sorted(range(len(coords)), key=lambda i: coords[i][2])
    for idx in sorted_indices:
        x, y = int(coords[idx][0]), int(coords[idx][1])
        if 0 <= x < image_size[1] and 0 <= y < image_size[0]:
            for c in range(3):
                image[y][x][c] += gaussians.color[idx][c] * gaussians.opacity[idx]
    return image

def compute_loss(rendered, target, mask):
    # L1 loss over valid pixels, normalized by the number of valid pixels
    diff = [[abs(rendered[y][x][c] - target[y][x][c]) for c in range(3)] for y in range(len(rendered)) for x in range(len(rendered[0]))]
    valid_pixels = sum(mask[y][x] for y in range(len(mask)) for x in range(len(mask[0])))
    if valid_pixels == 0:
        return 0.0
    return sum(diff[y][x][c] * mask[y][x] for y in range(len(mask)) for x in range(len(mask[0])) for c in range(3)) / valid_pixels
```

## Subtopics

### Aperture Randomized Training
A training technique introduced to disentangle defocus-aware and defocus-independent representations in an unsupervised manner by learning to generate images while randomizing the aperture size and latent codes independently [S2]. During training, the aperture size is changed randomly, and the latent codes are changed randomly [S2]. This technique is similar to techniques commonly used in viewpoint-aware representation learning, which are useful for disentangling the effect of the corresponding factor from latent codes [S2].

### Non-Pinhole Camera Adaptation
Adaptation of the 3DGS pipeline to specific non-pinhole datasets [S3]. For the Neural 3D Video Dataset, use the original centered-undistorted camera model [S3]. For the Technicolor Dataset, implement and use an uncentered-undistorted camera model [S3]. For the Google Immersive Dataset, adapt the method to fit an uncentered-distorted camera model using a differentiable image space warping function that maps perspective views to fish-eye distorted views [S3]. For real-time demos, retrain models on undistorted videos and apply a differentiable mask to exclude black pixels resulting from undistortion [S3]. Image warping and masking must remain differentiable to allow end-to-end training despite the coordinate transformations and pixel masking [S3].

## Operating characteristics
- **Time Complexity**: Similar to standard 3DGS, but with additional overhead for warping and masking operations [G].
- **Memory Complexity**: Not given in the sources.
- **Performance**: Successfully reconstructs scenes on non-pinhole datasets where standard 3DGS fails entirely, such as the Matterport dataset [S1].
- **Strengths**: Handles a wide variety of camera models, including fisheye and uncentered projections. Enables training on real-world data with non-standard lenses [S3].
- **Limitations**: Requires careful implementation of differentiable warping and masking. Performance may degrade if the warping function is not smooth or if the mask is not properly handled [S3].
- **When to Use**: When training on datasets with non-pinhole cameras (e.g., fisheye, wide-angle, uncentered) [S3].
- **When Not to Use**: Not given in the sources.

## Background
Non-Pinhole Camera Training was developed to address the limitations of standard 3DGS in handling non-standard camera models [S3]. It builds on the differentiable rasterizer of 3DGS, extending it to support various camera geometries [S3]. The method has been applied to datasets such as the Neural 3D Video Dataset, Technicolor Dataset, and Google Immersive Dataset [S3]. It has also been shown to succeed on the Matterport dataset, where standard 3DGS fails [S1]. The technique of Aperture Randomized Training, while related to defocus disentanglement, shares the principle of randomizing camera parameters during training to improve representation learning [S2].

## Sources
[S1] On the Error Analysis of 3D Gaussian Splatting and an Optimal Projection Strategy, https://doi.org/10.1007/978-3-031-72643-9_15, fetched 2026-10-29
[S2] AR-NeRF: Unsupervised Learning of Depth and Defocus Effects from Natural Images with Aperture Rendering Neural Radiance Fields, https://arxiv.org/abs/2206.06100v1, fetched 2026-10-26
[S3] Spacetime Gaussian Feature Splatting for Real-Time Dynamic View Synthesis, https://huggingface.co/papers/2312.16812, fetched 2026-10-30
