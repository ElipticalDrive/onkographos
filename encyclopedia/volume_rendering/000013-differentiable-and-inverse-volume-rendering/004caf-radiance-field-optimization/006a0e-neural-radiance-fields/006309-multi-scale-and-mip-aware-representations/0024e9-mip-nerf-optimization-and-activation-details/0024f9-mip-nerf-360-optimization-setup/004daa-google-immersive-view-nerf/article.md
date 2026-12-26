# Google Immersive View NeRF

Also called: Indoor NeRF Reconstruction, NeRF Reconstruction for Immersive View

## Overview
A method for 3D reconstruction and novel view synthesis that distills a dense collection of indoor photos into a neural field to render photorealistic views from viewpoints not present in the original collection, specifically optimized for Google Maps Immersive View [S1, unofficial]. It distinguishes itself by integrating low-dimensional generative latent optimization (GLO) vectors and metadata-derived exposure conditioning into the radiance network, resolving cloudy geometry artifacts caused by lighting changes without sacrificing interpretability [S1, unofficial]. It builds on [Mip-NeRF 360 Optimization Setup](3426-mip-nerf-360-optimization-setup.md) as its architectural base [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
1. **Capture Data:** A dense collection of DSLR photographs of an indoor venue, captured within a short timeframe [S1, unofficial].
2. **Metadata:** Photo metadata including ISO, aperture, and white balance settings [S1, unofficial].
3. **Camera Parameters:** Extrinsic (position, orientation) and intrinsic (focal length) parameters solved via Structure-from-Motion (SfM) [S1, unofficial].

**Outputs:**
1. **NeRF Model:** A trained neural radiance field specific to the location [S1, unofficial].
2. **Immersive Video:** 360° rendered video along a smoothed flight path [S1, unofficial].

### Data Structures
The method utilizes the standard Mip-NeRF 360 architecture [S1, unofficial]. The key structural modification is in the **Radiance Network** inputs:
* **Positional/Orientation Encodings:** Standard positional and angular encodings for the 3D point and view direction [S1, unofficial].
* **GLO Vectors:** A set of learned real-valued latent vectors, one per input image, appended to the radiance network inputs [S1, unofficial].
* **Exposure Conditioning:** Scalar or vector values derived directly from photo metadata (ISO, etc.), appended to the radiance network inputs [S1, unofficial].

### Numbered Steps
1. **Capture:** Photograph the venue using DSLR cameras [S1, unofficial]. Ensure every surface is observed from multiple directions [S1, unofficial]. Keep camera properties (white balance, aperture) fixed [S1, unofficial]. Freeze the scene (no movement, stable lighting) [S1, unofficial].
2. **Privacy Processing:** Automatically scan uploaded photos and blur personally identifiable content [S1, unofficial].
3. **Structure-from-Motion (SfM):** Run an SfM pipeline to solve for each photo's camera parameters (position, orientation, focal length) [S1, unofficial]. Associate each pixel with a 3D point and direction [S1, unofficial].
4. **Scale Calibration:** Capture pairs of images exactly 3 meters apart during the session [S1, unofficial]. Use this known distance to scale the generated 3D model for consistent video velocity [S1, unofficial].
5. **Model Initialization:** Initialize a new NeRF model from scratch for the location, using Mip-NeRF 360 as the base architecture [S1, unofficial].
6. **Latent Vector Assignment:** Assign a unique low-dimensional generative latent optimization (GLO) vector to each input image [S1, unofficial]. These vectors are learned during training [S1, unofficial].
7. **Exposure Conditioning Extraction:** Extract exposure values from the photo metadata for each image [S1, unofficial].
8. **Radiance Network Input Construction:** For each ray sampled during training, construct the input vector for the radiance network comprising:
    * Standard positional/orientation encodings [S1, unofficial].
    * The GLO vector corresponding to the source image of the ray [S1, unofficial].
    * The exposure conditioning value corresponding to the source image [S1, unofficial].
9. **Training:** Train the model from scratch using the Mip-NeRF 360 optimization loop, minimizing rendering loss against the input photos [S1, unofficial].
10. **Video Rendering:** Define a flight path by interpolating keyframe positions computed during SfM [S1, unofficial]. Render 360° videos by ray casting through a virtual spherical camera along this path [S1, unofficial].

### Formulas
The sources do not provide explicit mathematical formulas for the GLO vector integration or exposure conditioning [S1, unofficial]. The radiance network function $\mathcal{F}$ can be conceptually described as [S1, unofficial]:

$$
(\sigma, \mathbf{c}) = \mathcal{F}(\mathbf{x}, \mathbf{d}, \mathbf{z}_i, \mathbf{e}_i)
$$

Where:
* $\mathbf{x}$ is the 3D position [S1, unofficial].
* $\mathbf{d}$ is the view direction [S1, unofficial].
* $\mathbf{z}_i$ is the GLO vector for image $i$ [S1, unofficial].
* $\mathbf{e}_i$ is the exposure conditioning for image $i$ [S1, unofficial].
* $\sigma$ is the density [S1, unofficial].
* $\mathbf{c}$ is the color [S1, unofficial].

### Parameters
* **Capture Timeframe:** < 1 hour [S1, unofficial].
* **Calibration Distance:** 3 meters between image pairs [S1, unofficial].
* **Hardware:** TPUs or GPUs [S1, unofficial].

### Edge Cases and Pitfalls
* **Lighting Changes:** If lighting changes during capture, reconstruction quality suffers significantly [S1, unofficial].
* **Cloudy Geometry:** Without GLO vectors or exposure conditioning, casual NeRF captures exhibit "cloudy geometry" artifacts when handling lighting variations [S1, unofficial].
* **Scene Movement:** The scene must be frozen in time; any movement degrades reconstruction [S1, unofficial].
* **Privacy Processing:** The system automatically scans and blurs personally identifiable content to respect privacy [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import numpy as np

def train_immersive_nerf(photos, metadata, sfm_cameras):
    """
    Trains a NeRF model for Immersive View using GLO and Exposure conditioning.
    Args:
        photos: List of image arrays.
        metadata: List of metadata dicts containing 'iso', 'aperture', etc.
        sfm_cameras: Dict mapping image index to camera parameters (position, orientation, focal_length).
    Returns:
        trained_model: The trained NeRF model.
        glo_vectors: Learned latent vectors for each image.
    """
    # 1. Privacy Processing: Automatically scan and blur personally identifiable content [S1, unofficial]
    blurred_photos = [apply_privacy_mask(photo) for photo in photos]
    num_images = len(blurred_photos)

    # 2. Model Initialization: Base architecture follows Mip-NeRF 360 details from parent article [3426-mip-nerf-360-optimization-setup.md] [S1, unofficial]
    model = initialize_mipnerf360_base()

    # 3. Auxiliary Inputs
    # GLO vectors initialized to zero, learned during training [G]
    glo_vectors = torch.zeros(num_images, 16)
    # Exposure values extracted directly from metadata [S1, unofficial]
    exposure_values = torch.tensor([meta.get('iso', 100) for meta in metadata], dtype=torch.float32)

    # 4. Scale Calibration: SfM results are scaled using the known 3-meter distance between image pairs [S1, unofficial]
    scale_factor = compute_scale_factor(sfm_cameras, calibration_distance=3.0)
    sfm_cameras = scale_sfm_results(sfm_cameras, scale_factor)

    # 5. Training Loop
    optimizer = torch.optim.Adam(list(model.parameters()) + [glo_vectors], lr=1e-3)
    max_epochs = 500000  # Not given in the sources. [G]
    
    for epoch in range(max_epochs):
        for i in range(num_images):
            # Sample rays through each pixel of the source image
            rays = sample_rays_from_image(blurred_photos[i], sfm_cameras[i])
            glo_vec = glo_vectors[i]
            exposure_val = exposure_values[i]

            # Forward pass: radiance network receives position, direction, glo_vec, exposure_val
            density, color = render_rays(model, rays, glo_vec, exposure_val)

            # Compute loss against the source image
            loss = compute_rendering_loss(color, blurred_photos[i])

            # Backpropagate gradients
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    return model, glo_vectors

def render_immersive_video(model, keyframe_indices, sfm_cameras, video_length_frames):
    """
    Renders a 360 video by interpolating keyframes.
    """
    # 1. Define Flight Path: Interpolate camera positions and orientations from SfM results of keyframes [S1, unofficial]
    path = interpolate_path([sfm_cameras[i] for i in keyframe_indices], video_length_frames)

    # 2. Render Frames
    frames = []
    for camera in path:
        # Ray cast through virtual spherical camera
        rays = cast_spherical_rays(camera)
        # For novel view video rendering, GLO and exposure are not tied to a specific source image.
        # The sources do not specify how auxiliary inputs are handled for novel views. [G]
        _, color = render_rays(model, rays, glo_vec=None, exposure_val=None)
        frames.append(color)
    return frames

# Self-contained helper definitions
def apply_privacy_mask(image):
    """Automatically scans and blurs personally identifiable content."""
    # Exact algorithm not specified in sources. Applies privacy mask conceptually. [G]
    return image

def initialize_mipnerf360_base():
    """Returns the base Mip-NeRF 360 neural network architecture."""
    # Assumes standard implementation from parent article [3426-mip-nerf-360-optimization-setup.md]
    return {}

def compute_scale_factor(cameras, calibration_distance):
    """Computes scale factor based on known distance between image pairs."""
    # Uses metric scale recovery from SfM. Exact formula not specified. [G]
    return 1.0

def scale_sfm_results(cameras, scale_factor):
    """Applies scale_factor to camera positions."""
    for cam in cameras.values():
        cam['position'] *= scale_factor
    return cameras

def sample_rays_from_image(image, camera):
    """Casts rays through each pixel using camera intrinsic and extrinsic parameters."""
    # Returns list of ray origins and directions
    return []

def render_rays(model, rays, glo_vec, exposure_val):
    """Samples points along rays, queries radiance network with (x, d, glo_vec, exposure_val)."""
    # Returns density (sigma) and color (c)
    return torch.zeros(rays.shape), torch.zeros(rays.shape)

def compute_rendering_loss(rendered, target):
    """Computes MSE between rendered colors and target images."""
    return torch.mean((rendered - target) ** 2)

def interpolate_path(keyframes, num_frames):
    """Linearly interpolates camera positions and orientations between keyframes."""
    # Returns list of interpolated camera parameters
    return []

def cast_spherical_rays(camera):
    """Casts rays through a virtual spherical camera centered at camera position."""
    # Returns ray origins and directions
    return []
```

## Operating characteristics
* **Time Complexity:** Training is computationally intensive, as the method uses Mip-NeRF 360 which is noted as "more computationally intensive" than Nvidia's Instant NGP [S1, unofficial].
* **Memory Complexity:** Requires storing GLO vectors for each image and the full Mip-NeRF 360 network weights [S1, unofficial]. Not given in the sources.
* **Measured Performance:** Produces fewer artifacts and higher reconstruction quality than Instant NGP [S1, unofficial].
* **Strengths:**
    * Handles lighting changes and varying exposure without cloudy geometry artifacts [S1, unofficial].
    * Provides interpretable exposure control (ISO/brightness) at inference time [S1, unofficial].
    * Consistent quality across diverse indoor venues (dimly-lit bars to cafes) [S1, unofficial].
* **Limitations:**
    * Requires strict capture constraints (frozen scene, fixed camera properties) [S1, unofficial].
    * High computational cost compared to faster alternatives like Instant NGP [S1, unofficial].
    * GLO vectors are uninterpretable latent codes, though they solve the artifact problem [S1, unofficial].

## Background
The method was developed by Google to power the "Immersive View" feature in Google Maps, which provides indoor views of restaurants, cafes, and other venues [S1, unofficial]. It was described in a blog post in June 2023 [S1, unofficial]. The work builds on Alphabet's recent advances in neural radiance fields, specifically incorporating techniques from "NeRF in the Wild" (GLO vectors) and "Block-NeRF" (exposure conditioning) [S1, unofficial]. It was chosen over Instant NGP for its superior reconstruction quality despite higher compute requirements [S1, unofficial].

## Sources
[S1] Reconstructing Indoor Spaces with NeRF, https://ai.googleblog.com/2023/06/reconstructing-indoor-spaces-with-nerf.html, fetched 2026-10-26 (unofficial)
