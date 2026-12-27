# Orthographic (Parallel) Camera Ray Generation

Also called: Orthographic ray casting, Parallel Ray Generation, PlaneParallelLens

## Overview
Orthographic (Parallel) Camera Ray Generation constructs initial rays for volume rendering by distributing origins across a 2D grid perpendicular to the viewing direction while assigning a single, identical normalized direction vector to all rays [S1, unofficial][S2, unofficial]. It solves the problem of generating camera rays for applications where perspective distortion is undesirable or unnecessary, such as biomedical imaging and scientific visualization [S2, unofficial]. Unlike [Standard Camera Model Ray Generation](23950-standard-camera-model-ray-generation.md) which typically implies perspective projection (diverging rays), this method produces parallel rays, effectively placing the camera eye at infinity [S2, unofficial][S3].

## How it works
**Inputs:**
*   `eye`: The camera position in world space (a 3D vector). Conceptually at infinity, but a finite position is required to define the viewing plane [S2, unofficial][S1, unofficial].
*   `target`: A point in world space the camera looks at (a 3D vector) [G].
*   `up`: The up vector in world space (a 3D vector, typically $[0, 1, 0]$) [G].
*   `width`, `height`: Integer dimensions of the output image [G].
*   `extent`: Half-size of the viewing region in world units along both the right and up axes. Default is $1.0$ [S1, unofficial].

**Outputs:**
*   `origins`: A 3D array of shape $(H, W, 3)$ containing the starting position of each ray [G].
*   `directions`: A 3D array of shape $(H, W, 3)$ containing the normalized direction vector for each ray [G].

**Data Structures:**
*   Pixel coordinates are generated as a meshgrid of indices $i \in [0, W-1]$ and $j \in [0, H-1]$ [S1, unofficial].
*   The `eye`, `target`, and `up` vectors are treated as 3D floats [G].
*   `right` and `cam_up` are 3D unit vectors forming the camera basis [G].

**Steps:**
1.  **Compute Camera Basis:** Calculate the forward, right, and camera-up vectors using the `eye`, `target`, and `up` inputs via a standard basis function [S1, unofficial].
    *   $\mathbf{f}_{\text{raw}} = \text{target} - \text{eye}$ [G]
    *   $\mathbf{forward} = \frac{\mathbf{f}_{\text{raw}}}{\|\mathbf{f}_{\text{raw}}\|}$ [G]
    *   $\mathbf{right} = \text{normalize}(\mathbf{forward} \times \text{up})$ [G]
    *   $\mathbf{cam\_up} = \mathbf{right} \times \mathbf{forward}$ [G]
2.  **Compute Image Plane Dimensions:** Determine the physical size of the viewing plane based on the aspect ratio and `extent` [S1, unofficial].
    *   $\text{aspect} = \frac{\text{width}}{\text{height}}$ [S1, unofficial]
    *   $\text{half\_w} = \text{extent} \times \text{aspect}$ [S1, unofficial]
    *   $\text{half\_h} = \text{extent}$ [S1, unofficial]
3.  **Generate Pixel Coordinates:** Create a grid of pixel centers and map them to the viewing plane coordinates $(u, v)$ [S1, unofficial].
    *   Create meshgrids for $i$ (columns, $0 \dots W-1$) and $j$ (rows, $0 \dots H-1$) [S1, unofficial].
    *   $u = \left( \frac{2.0 \cdot (j + 0.5)}{\text{width}} - 1.0 \right) \cdot \text{half\_w}$ [S1, unofficial]
    *   $v = \left( 1.0 - \frac{2.0 \cdot (i + 0.5)}{\text{height}} \right) \cdot \text{half\_h}$ [S1, unofficial]
4.  **Compute Origins:** Calculate the ray origin for each pixel by offsetting the `eye` position along the right and up vectors [S1, unofficial].
    *   $\text{origins} = \text{eye} + u \cdot \mathbf{right} + v \cdot \mathbf{cam\_up}$ [S1, unofficial]
    *   Broadcasting rules: `eye` is $(1, 1, 3)$, $u$ is $(H, W)$, $\mathbf{right}$ is $(3,)$, resulting in $(H, W, 3)$ [G].
5.  **Set Directions:** Assign the normalized forward vector to all rays by broadcasting it to match the origins shape [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def orthographic_ray_generation(eye, target, up, width, height, extent=1.0):
    """
    Generates orthographic camera rays.
    
    Args:
        eye: (3,) array-like, camera position.
        target: (3,) array-like, point camera looks at.
        up: (3,) array-like, up vector.
        width: int, image width.
        height: int, image height.
        extent: float, half-size of viewing region.
        
    Returns:
        origins: (H, W, 3) array of ray origins.
        directions: (H, W, 3) array of ray directions.
    """
    # 1. Compute Camera Basis
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    
    forward_raw = target - eye
    forward = forward_raw / np.linalg.norm(forward_raw)
    
    right = np.cross(forward, up)
    right_norm = np.linalg.norm(right)
    if right_norm < 1e-8:
        raise ValueError("Camera up vector is parallel to forward vector.")
    right = right / right_norm
    
    cam_up = np.cross(right, forward)
    
    # 2. Compute Image Plane Dimensions
    aspect = width / height
    half_w = extent * aspect
    half_h = extent
    
    # 3. Generate Pixel Coordinates
    # Create meshgrid: i corresponds to columns (x), j corresponds to rows (y)
    i_indices = np.arange(width)
    j_indices = np.arange(height)
    I, J = np.meshgrid(i_indices, j_indices)
    
    # Map to viewing plane coordinates
    u = (2.0 * (J + 0.5) / width - 1.0) * half_w
    v = (1.0 - 2.0 * (I + 0.5) / height) * half_h
    
    # 4. Compute Origins
    origins = eye[np.newaxis, np.newaxis, :] + \
              u[:, :, np.newaxis] * right[np.newaxis, np.newaxis, :] + \
              v[:, :, np.newaxis] * cam_up[np.newaxis, np.newaxis, :]
              
    # 5. Set Directions
    directions = np.broadcast_to(forward[np.newaxis, np.newaxis, :], (height, width, 3))
    
    return origins, directions
```

**Parameters:**
*   `extent`: Half-size of the viewing region in world units along both right and up axes. Default value is $1.0$ [S1, unofficial].
*   `eye`: The position of the camera. Although the eye is conceptually at infinity for parallel projection, a finite position is required to define the plane of origins [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Parallel Up Vector:** If the `up` vector is parallel to the `forward` vector, the cross product for `right` becomes zero, causing a division by zero or invalid basis. A guard should check for this condition [G].
*   **Aspect Ratio:** The `extent` parameter scales the viewing region uniformly in world units. The aspect ratio is handled by scaling `half_w` relative to `half_h` [S1, unofficial].
*   **Coordinate System:** The pseudocode assumes a right-handed coordinate system where `right` is derived from `forward` and `up`. If the input `up` is not orthogonal to `forward`, `cam_up` will still be orthogonal to `right` and `forward`, but the visual orientation might differ from the intended `up` if `up` was not already orthogonal. Standard practice is to ensure `up` is orthogonal to `forward` or use Gram-Schmidt orthogonalization [G].

## Subtopics

### [Viewing Plane Ray Generation](2424-viewing-plane-ray-generation.md)
Viewing Plane Ray Generation constructs the initial rays for volume rendering by defining a projection plane parallel to the scanline and casting rays in the viewing direction within that plane. It serves as the geometric foundation for orthographic ray casting, where ray origins are distributed across a 2D grid and all rays share a single normalized direction. This method generates parallel rays, contrasting with perspective ray generation which supports non-parallel viewing.

### [Orthographic Projection](4019-orthographic-projection.md)
Orthographic projection is a size-preserving mapping that flattens a 3D scene onto a 2D plane such that objects in the foreground occupy the same screen space as identical objects in the background, and parallel lines in 3D remain parallel in the projection. It differs from perspective projection, which creates depth by scaling objects smaller with distance. It is a sibling to [Viewing Plane Ray Generation](2424-viewing-plane-ray-generation.md) and builds on [Orthographic (Parallel) Camera Ray Generation](1319-orthographic-parallel-camera-ray-generation.md).

#### Orthographic Camera Handling for Point Clouds
In the context of differentiable volume rendering for point clouds (e.g., VoGE), the standard orthographic camera may be alternated with a PerspectiveCamera with a similar viewing scope to enable rendering and improve quality [S5, unofficial]. This variant allows the renderer to handle point cloud primitives that might not be well-suited for strict parallel projection, providing smoother boundaries and better qualitative results in analysis-by-synthesis tasks [S5, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(W \cdot H)$ to generate the ray grid. The computation is independent of scene complexity, making it extremely fast compared to perspective ray generation which may require per-ray normalization or more complex matrix multiplications if the camera matrix is not pre-computed [G].
*   **Memory Complexity:** $O(W \cdot H \cdot 3)$ for storing origins and directions [G].
*   **Strengths:**
    *   **Metric Accuracy:** Preserves distances and angles, making it ideal for scientific visualization and biomedical imaging where perspective distortion is undesirable [S2, unofficial].
    *   **Simplicity:** Ray directions are constant, allowing for optimization in volume traversal algorithms (e.g., fixed step sizes in world space) [G].
    *   **Parallelism:** The independence of rays makes it highly parallelizable on GPUs [G].
*   **Limitations:**
    *   **No Depth Cueing:** Lacks the depth perception provided by perspective foreshortening [G].
*   **When to Use:** Biomedical imaging, scientific visualization, CAD inspection, and any application requiring precise spatial measurements or where perspective distortion is a distraction [S2, unofficial].
*   **When Not to Use:** Applications requiring realistic depth perception, artistic rendering, or when the camera needs to simulate a human eye or standard camera lens [G].

## Background
The concept of orthographic projection and parallel ray casting has been a staple in volume visualization since its early development [S2, unofficial]. Levoy popularized the term "ray tracing of volume data" to refer to ray casting and compositing of even-spaced samples along primary viewing rays [S2, unofficial]. The distinction between parallel and perspective viewing was established early on, with parallel viewing being specifically noted for applications like biomedicine that do not benefit from perspective distortion [S2, unofficial]. The `PlaneParallelLens` is identified as the standard lens type for orthographic projections in volume rendering systems, where all rays emerge parallel to each other, arranged along a plane [S3][S4]. This method is a fundamental building block in the hierarchy of ray generation, preceding more complex models like the standard camera model which often defaults to perspective [G].

## Sources
[S1] GitHub - narnia-ai-mason/iso-surface-rendering: Robust iso-surface ..., https://github.com/narnia-ai-mason/iso-surface-rendering, fetched 2026-10-26 (unofficial)
[S2] Volume Visualization and Volume Rendering Techniques, https://www.cs.unh.edu/~cs880/visualization/Meissner-VolRenderingEGTutorial-rdb.pdf, fetched 2026-10-27 (unofficial)
[S3] 3D Visualization and Volume Rendering, https://yt-project.org/doc/visualizing/volume_rendering.html, fetched 2026-10-28
[S4] https://yt-project.org/docs/dev/visualizing/volume_rendering.html, fetched 2026-10-29
[S5] VoGE: A Differentiable Volume Renderer using Gaussian Ellipsoids for Analysis-by-Synthesis, https://doi.org/10.48550/arxiv.2205.15401, fetched 2026-10-26 (unofficial)
