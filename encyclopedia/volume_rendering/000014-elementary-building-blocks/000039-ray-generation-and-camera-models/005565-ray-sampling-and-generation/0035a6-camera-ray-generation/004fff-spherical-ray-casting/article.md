# Spherical Ray Casting
## Overview
Spherical Ray Casting generates camera rays by sampling a uniform grid in spherical coordinates ($\theta, \phi$) and mapping them to a planar image, effectively creating a perspective projection from a spherical domain [S1, unofficial]. It differs from standard pinhole models by deriving ray directions directly from angular discretization rather than linear pixel coordinates, and from [Standard Camera Model Ray Generation](23950-standard-camera-model-ray-generation.md) by its explicit construction of the direction field via meshgrids of angles [S1, unofficial].

## How it works
**Inputs:**
- `width`, `height`: Integer dimensions of the output image [S1, unofficial].
- `camtoworld`: A $4 \times 4$ transformation matrix representing the camera's extrinsic pose (rotation and translation) in world space [S1, unofficial].
- `xnp`: A numerical array library (e.g., NumPy) supporting vectorized operations [S1, unofficial].

**Outputs:**
- `origins`: Array of shape `(height, width, 3)` containing the ray origins in world space [S1, unofficial].
- `directions`: Array of shape `(height, width, 3)` containing the normalized ray directions in world space [S1, unofficial].
- `radii`: Array of shape `(height, width, 1)` representing the effective pixel radius for sampling or error estimation [S1, unofficial].
- `imageplane`: Array of shape `(height, width, 2)` initialized to zeros, representing the 2D projection plane coordinates [S1, unofficial].

**Data Structures:**
- `theta`: Azimuthal angle array, shape `(height, width)` [S1, unofficial].
- `phi`: Polar angle array, shape `(height, width)` [S1, unofficial].
- `directions`: Unit vectors in the camera reference frame before rotation [S1, unofficial].

**Steps:**
1. **Generate Angular Grids:**
   Create linearly spaced values for $\theta$ and $\phi$ [S1, unofficial].
   $$ \theta_{\text{vals}} = \text{linspace}(0, 2\pi, \text{width} + 1) $$
   $$ \phi_{\text{vals}} = \text{linspace}(0, \pi, \text{height} + 1) $$
   Create a meshgrid using `'xy'` indexing:
   $$ \theta, \phi = \text{meshgrid}(\theta_{\text{vals}}, \phi_{\text{vals}}, \text{indexing}='xy') $$
   *Note: This produces grids of size $(\text{height}+1) \times (\text{width}+1)$ [S1, unofficial].*

2. **Compute Camera-Frame Directions:**
   Calculate unit direction vectors in a right-handed camera coordinate system where $y$ is up [S1, unofficial]. The mapping from spherical angles to Cartesian coordinates $(x, y, z)$ is:
   $$ x = -\sin(\phi) \sin(\theta) $$
   $$ y = \cos(\phi) $$
   $$ z = \sin(\phi) \cos(\theta) $$
   Stack these into an array `directions_cam` of shape `(height+1, width+1, 3)` [S1, unofficial].

3. **Transform to World Space:**
   Extract the $3 \times 3$ rotation matrix $R$ from `camtoworld` (top-left $3 \times 3$ block) [S1, unofficial]. Transform the directions:
   $$ \text{directions}_{\text{world}} = R \cdot \text{directions}_{\text{cam}}^T $$
   The result maintains the `(height+1, width+1, 3)` layout [S1, unofficial].

4. **Compute Pixel Offsets (dx, dy):**
   Calculate the differences between adjacent grid points to estimate the local pixel footprint [S1, unofficial].
   $$ dy = \text{diff}(\text{directions}_{\text{world}}[:, :-1], \text{axis}=0) $$
   $$ dx = \text{diff}(\text{directions}_{\text{world}}[:-1, :], \text{axis}=1) $$
   Here, `diff` computes the difference between consecutive elements along the specified axis [S1, unofficial].

5. **Crop to Image Dimensions:**
   Remove the extra row and column introduced by the meshgrid generation to match the target image size [S1, unofficial].
   $$ \text{directions} = \text{directions}_{\text{world}}[:-1, :-1] $$
   $$ \text{origins} = \text{broadcast\_to}(\text{camtoworld}[:3, -1], \text{directions.shape}) $$
   The origin is the camera translation vector, broadcast to all pixels [S1, unofficial].

6. **Compute Radii:**
   Calculate the norm of the offset vectors $dx$ and $dy$ [S1, unofficial]. Let $dx_{\text{norm}}$ and $dy_{\text{norm}}$ be the magnitudes [S1, unofficial].
   $$ \text{radii} = \left( \frac{dx_{\text{norm}} + dy_{\text{norm}}}{2} \right) \cdot \frac{2}{\sqrt{12}} $$
   The factor $\frac{2}{\sqrt{12}}$ scales the average edge length to an equivalent radius [S1, unofficial].

7. **Initialize Image Plane:**
   Set `imageplane` to zeros with shape `(height, width, 2)` [S1, unofficial].

8. **Construct Output:**
   Return the computed `origins`, `directions`, `radii`, and `imageplane` arrays [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def spherical_ray_casting(width: int, height: int, camtoworld: np.ndarray):
    """
    Generates rays using spherical coordinate sampling.
    
    Args:
        width: Image width.
        height: Image height.
        camtoworld: 4x4 camera-to-world transformation matrix.
        
    Returns:
        origins: (H, W, 3) array of ray origins.
        directions: (H, W, 3) array of ray directions.
        radii: (H, W, 1) array of pixel radii.
        imageplane: (H, W, 2) array of zeros.
    """
    # Step 1: Generate angular grids
    theta_vals = np.linspace(0, 2 * np.pi, width + 1)
    phi_vals = np.linspace(0, np.pi, height + 1)
    theta, phi = np.meshgrid(theta_vals, phi_vals, indexing='xy')
    
    # Step 2: Compute directions in camera frame (y is up)
    sin_phi = np.sin(phi)
    cos_phi = np.cos(phi)
    sin_theta = np.sin(theta)
    cos_theta = np.cos(theta)
    
    directions_cam = np.stack([
        -sin_phi * sin_theta,
        cos_phi,
        sin_phi * cos_theta
    ], axis=-1) # Shape: (H+1, W+1, 3)
    
    # Step 3: Transform to world space
    R = camtoworld[:3, :3]
    directions_world = np.matmul(R, directions_cam[..., None])[..., 0]
    
    # Step 4: Compute offsets
    dy = np.diff(directions_world[:, :-1], axis=0)
    dx = np.diff(directions_world[:-1, :], axis=1)
    
    # Step 5: Crop to final dimensions
    directions = directions_world[:-1, :-1]
    
    # Step 6: Compute origins
    cam_translation = camtoworld[:3, -1]
    origins = np.broadcast_to(cam_translation, directions.shape)
    
    # Step 7: Compute radii
    dx_norm = np.linalg.norm(dx, axis=-1, keepdims=True)
    dy_norm = np.linalg.norm(dy, axis=-1, keepdims=True)
    radii = (0.5 * (dx_norm + dy_norm)) * 2 / np.sqrt(12)
    
    # Step 8: Initialize image plane
    imageplane = np.zeros_like(directions[..., :2])
    
    return origins, directions, radii, imageplane
```

**Edge Cases and Pitfalls:**
- **Pole Singularity:** At $\phi=0$ and $\phi=\pi$, the $\theta$ grid collapses to a single point [S1, unofficial]. The meshgrid generation handles this by repeating the pole coordinate, but the resulting directions are identical [S1, unofficial].
- **Precision:** Using `linspace` with `width+1` and `height+1` ensures that the boundaries of the spherical sector are included in the grid before cropping, preventing gaps at the edges [S1, unofficial].
- **Coordinate System:** The method assumes a specific camera frame where $y$ is up [S1, unofficial]. If the downstream renderer expects $z$-forward or $y$-down, the direction computation in Step 2 must be adjusted [G].

## Subtopics

### [Spherical Lens Projection](18274-spherical-lens-projection.md)
Spherical Lens Projection produces a cylindrical-spherical projection of a volume dataset. Movies rendered with this method can be displayed as YouTube 360-degree videos. It is distinct from its siblings, [Spherical Coordinate GPU Ray Casting with 3D Textures](19744-spherical-coordinate-gpu-ray-casting-with-3d-textures.md) which focuses on texture sampling efficiency in spherical coordinates, and [Spherical Light Grid for Shadows](19872-spherical-light-grid-for-shadows.md) which focuses on shadow computation rather than image projection [G].

### [Spherical Coordinate GPU Ray Casting with 3D Textures](19744-spherical-coordinate-gpu-ray-casting-with-3d-textures.md)
This method renders volumetric data distributed in spherical coordinates by stepping along decreasing spherical shells (constant radius intervals) rather than fixed Cartesian increments. It solves the problem of rendering spherical volumes, such as atmospheric scattering or celestial bodies, by converting Cartesian ray-sphere intersection points directly into texture coordinates for a 3D texture. Unlike Cartesian ray casting, this approach avoids interpolation artifacts in spherical domains but requires a ray-sphere intersection test per shell.

### [Spherical Light Grid for Shadows](19872-spherical-light-grid-for-shadows.md)
The Spherical Light Grid for Shadows is a ray generation and reordering technique that treats shadow rays with the same coherence as primary rays by mapping the light source’s environment into a perspective grid. It solves the problem of poor spatial locality in shadow ray tracing, where rays originating from scattered primary intersections lack the tile-based coherence found in primary ray generation. Unlike sibling methods that handle frustums separately or use cumbersome cubemap clamping, this method uses a unified spherical mapping in azimuthal-elevation space to enable efficient parallel sorting and load balancing on the GPU.

### Nonplanar 2D to 3D Input Mapping via Ray Casting
A method for mapping a nonplanar 2D input surface (such as a dome, sphere, or cylinder enclosure) to 3D volumetric data by casting a ray from the input point into the scene [S2]. To implement this, identify the point of contact on the nonplanar enclosure surface and cast a ray from that point into the 3D scene to determine interaction [S2].

### VisC3D Cutaway View
Technique to gain cutaway views of a 3D field, allowing arbitrary sections to be seen and converting 3D information into 2D information for analysis [S3, unofficial]. To implement this, obtain images of the 2D slice in the right window of ViSC3D, save 2D data as text files in an appointed folder, and provide an interactive tool where users can see the value of an arbitrary point on the 2D slice by moving the mouse [S3, unofficial].

## Operating characteristics
- **Time Complexity:** $O(W \cdot H)$ for generating the grid and computing directions, where $W$ and $H$ are image dimensions [S1, unofficial].
- **Memory Complexity:** $O(W \cdot H)$ to store the direction and origin arrays [S1, unofficial]. The intermediate meshgrids add a constant factor overhead [G].
- **Strengths:** Provides a mathematically uniform sampling of the spherical domain, avoiding the distortion artifacts that can occur when mapping linear pixel grids to spherical projections [S1, unofficial].
- **Limitations:** The method generates rays for a full spherical field of view ($2\pi$ azimuth, $\pi$ polar). If a standard rectangular frustum is required, this method must be combined with a projection matrix or filtering to discard rays outside the desired view [S1, unofficial].
- **When to use:** When rendering 360-degree content, spherical volumes, or when a uniform angular sampling is required independent of pixel aspect ratio [S1, unofficial][S2].

## Background
The method is implemented in open-source research codebases for generating camera rays from spherical coordinate grids [S1, unofficial]. It is also referenced in the context of user interfaces for volumetric displays, where ray casting is used to map nonplanar input surfaces to 3D data [S2].

## Sources
[S1] google-research/multinerf, https://github.com/google-research/multinerf, fetched 2026-10-26 (unofficial)
[S2] User interfaces for volumetric displays, https://doi.org/10.1109/2.910892, fetched 2026-10-26
[S3] PDF A09-65-A-_중국-지불됨-Accepted_ 1125-Visualization_Technique_of_Explosion ..., http://paper.ijcsns.org/07_book/200611/200611A09.pdf, fetched 2026-10-29 (unofficial)
