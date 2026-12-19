# Ray Casting

Also called: Primary Ray Tracing, Ray Tracing of Volume Data

## Overview
Ray casting is a volume rendering technique that generates an image by casting primary viewing rays from the camera through each pixel into the 3D volume data and accumulating contributions along the ray path [S1, S2, S3, S6, S7, unofficial]. Unlike full ray tracing, which recursively traces secondary rays for reflections, refractions, and shadows to achieve photorealism, ray casting considers only primary rays and aims to visualize internal structures and features of volumetric datasets [S1, S6, S7, unofficial]. It is distinguished from rasterization by its scaling with the number of pixels and primitives to intersect, whereas rasterization scales with visible vertices [S3, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** Volume data (scalar or vector fields stored in a grid), camera parameters (intrinsic matrix $K$, extrinsic matrix $E$), and sampling parameters (step size $\Delta s$) [S3, S4, S6, unofficial].
*   **Output:** A 2D image where each pixel contains the accumulated color and opacity [S4, S6, unofficial].

**Data Structures**
*   **Volume Grid:** A 3D array of voxels [S4, unofficial]. Values are generated via point sampling, commonly trilinear filtering [S6, unofficial].
*   **Camera Model:** Defined by the pinhole camera model using intrinsic matrix $K$ and extrinsic matrix $E$ [S3, unofficial].
    *   $K = \begin{bmatrix} \alpha_x & \gamma & c_x & 0 \\ 0 & \alpha_y & c_y & 0 \\ 0 & 0 & 1 & 0 \end{bmatrix}$ [S3, unofficial].
    *   $E = \begin{bmatrix} R & t \\ 0 & 1 \end{bmatrix}$, where $R$ is rotation and $t$ is translation [S3, unofficial].
*   **Ray:** Defined by origin $\mathbf{o}$ and direction $\mathbf{d}$ [G]. The direction is typically normalized.

**Steps**
1.  **Ray Generation:** For each pixel, compute the ray origin and direction [S4, unofficial].
    *   Project world point $\mathbf{p}_w$ to camera coordinates $\mathbf{p}_c$ using world-to-cam mapping: $\mathbf{p}_c = R \cdot \mathbf{p}_w + t$ [S3, unofficial].
    *   Project to image coordinates $\mathbf{q}_p$ using homogeneous coordinates: $\mathbf{q}_p' = K \cdot E \cdot \mathbf{p}_w'$ [S3, unofficial].
    *   The ray equation is $\mathbf{R}(t) = \mathbf{O} + \mathbf{D} \cdot t$, where $\mathbf{O}$ is the origin and $\mathbf{D}$ is the direction [S2, S5, unofficial].
2.  **Sampling:** Cast the ray into the volume [S4, unofficial]. Space samples at equal distances $\Delta s$ [S6, unofficial].
    *   If frequency content is unknown, set $\Delta s = 1$ (one voxel length) following the Nyquist theorem [S6, unofficial].
    *   Some approaches jitter sampling positions to eliminate patterned artifacts or apply space-leaping for empty regions [S6, unofficial].
    *   For strict iso-surface rendering, analytically compute the iso-surface location when the ray enters a voxel [S6, unofficial].
3.  **Shading:** Compute color and opacity for each sample [S4, unofficial].
    *   Density/gradient (Post-DVRI) or color/opacity (Pre-DVRI) are generated via point sampling, commonly trilinear filtering [S6, unofficial].
    *   All samples and gradient components are computed by trilinear interpolation of the grid data [S6, unofficial].
    *   The parameterized density function along the ray is $d(t)$, where $t$ represents distance [S4, unofficial].
    *   Illumination scatter $I(t)$ is calculated as a function of position and ray density [S4, unofficial].
4.  **Compositing:** Accumulate contributions to determine the final pixel color [S4, unofficial].
    *   Use early ray termination: rays terminate when accumulated opacity reaches a value close to unity [S6, unofficial].
    *   The final pixel color is computed using shaded color values and opacity [S4, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_cast(volume, camera, width, height, step_size=1.0):
    # Initialize image buffer with zeros
    image = [[0.0, 0.0, 0.0] for _ in range(height * width)]
    
    K = camera.intrinsic_matrix
    E = camera.extrinsic_matrix
    R = E[:3, :3]
    t_cam = E[:3, 3]
    
    # Camera center in world space: -R^T * t
    origin_world = [-sum(R[i][j] * t_cam[j] for j in range(3)) for i in range(3)]
    
    for y in range(height):
        for x in range(width):
            # 1. Generate Ray
            px = (x - K[0][2]) / K[0][0]
            py = (y - K[1][2]) / K[1][1]
            pz = 1.0
            
            # Direction in camera coordinates (homogeneous)
            dir_cam = [
                K[0][0]*px + K[0][1]*py + K[0][2]*pz,
                K[1][1]*py + K[1][2]*pz,
                pz
            ]
            # Transform direction to world coordinates
            dir_world = [sum(R[i][j] * dir_cam[j] for j in range(3)) for i in range(3)]
            # Normalize direction
            length = (dir_world[0]**2 + dir_world[1]**2 + dir_world[2]**2)**0.5
            dir_world = [d / length for d in dir_world]
            
            accumulated_color = [0.0, 0.0, 0.0]
            accumulated_opacity = 0.0
            t = 0.0
            
            # 2. Sample and 3. Shade and 4. Composite
            while accumulated_opacity < 0.99:
                point = [origin_world[i] + dir_world[i] * t for i in range(3)]
                
                if not is_inside_volume(point, volume):
                    break
                
                density = trilinear_interpolate(point, volume)
                sample_color, sample_opacity = classify(density)
                
                # Front-to-back compositing
                weight = (1.0 - accumulated_opacity) * sample_opacity
                accumulated_color = [accumulated_color[i] + weight * sample_color[i] for i in range(3)]
                accumulated_opacity += weight
                
                t += step_size
                
            image[y * width + x] = accumulated_color
            
    return image

def is_inside_volume(point, volume):
    return 0 <= point[0] < volume.width and 0 <= point[1] < volume.height and 0 <= point[2] < volume.depth

def trilinear_interpolate(point, volume):
    # Standard trilinear interpolation of grid data
    # 1. Compute voxel indices and fractional offsets
    # 2. Fetch 8 neighboring voxel values
    # 3. Interpolate along x, y, z axes
    # Returns scalar density/value
    pass

def classify(density):
    # Map density to color and opacity
    # Simplified linear mapping for demonstration
    opacity = min(density, 1.0)
    color = [density, density, density]
    return color, opacity
```

**Parameters**
*   $\Delta s$: Step size. Should be 1 (one voxel length) if frequency content is unknown [S6, unofficial].
*   Early termination threshold: Typically close to unity (e.g., 0.99) [S6, unofficial].

**Edge Cases and Pitfalls**
*   **Lens Distortion:** Lens distortion effects (e.g., modeled by polynomials up to degree five with up to 12 parameters) are not trivially invertible, which is required for raycasting [S3, unofficial].
*   **Aliasing:** If $\Delta s$ is too large, aliasing artifacts occur. Nyquist theorem suggests $\Delta s \le 1$ voxel length [S6, unofficial].
*   **Performance:** Ray casting scales with the number of pixels and primitives to intersect, which can be slower than rasterization for scenes with few visible vertices [S3, unofficial].

## Subtopics

### Parallel Ray Casting
Uses parallel viewing where the eye is at infinity and all rays are parallel. Suitable for applications that do not benefit from perspective distortion, such as biomedicine [S6, unofficial].

### Perspective Ray Casting
Supports perspective viewing, where rays converge at a focal point. Used for general volume visualization [S6, unofficial].

### Iso-surface Ray Casting
Analytically computes the iso-surface location when the ray enters a voxel, providing strict iso-surface rendering [S6, unofficial].

## Operating characteristics
*   **Time Complexity:** Scales with the number of pixels and the number of primitives (or voxels) to intersect [S3, unofficial].
*   **Memory Complexity:** Depends on the volume data size and acceleration structures (if any) [S4, unofficial].
*   **Performance:** Fast, as only a single computation is needed for every vertical line of the screen [S4, unofficial]. However, it can be slower than rasterization for simple scenes [S3, unofficial].
*   **Strengths:** Capable of visualizing details and features inside a 3D volume, such as in medical visualization, weather forecasting, and molecular data measuring [S4, unofficial]. Supports complex lighting and shading models within the volume [S4, unofficial].
*   **Limitations:** Does not support global illumination effects like reflections, shadows, and refractions directly [S6, unofficial]. Lens distortion correction can be complex [S3, unofficial].
*   **When to Use:** When visualizing internal structures of volumetric data is the primary goal, and photorealistic global illumination is not required [S6, S7, unofficial].
*   **When Not to Use:** When real-time performance is critical for scenes with simple geometry (rasterization is faster) [S3, unofficial], or when photorealistic reflections/refractions are needed (full ray tracing is required) [S6, unofficial].

## Background
Ray casting was introduced by Marc Levoy, who used the term "ray tracing of volume data" to refer to ray casting and compositing of even-spaced samples along primary viewing rays [S6, S7, unofficial]. It is a fundamental technique in volume visualization, widely applied to volumetric datasets arising in biomedical imaging and scientific visualization [S6, S7, unofficial]. Unlike traditional ray tracing which collects lighting and shading information in 3D object space using arbitrary rays per pixel, ray casting collects information on volume data using only one ray per pixel [S4, unofficial].

## Sources
[S1] Interactive volume ray tracing, https://doi.org/10.22028/d291-25931, fetched 2026-10-26 (unofficial)
[S2] Interactive Volume Rendering Techniques, https://www.scribd.com/document/479714183/Interactive-Volume-Rendering-with-Ray-Tracing, fetched 2026-10-25 (unofficial)
[S3] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S4] DIRECT VOLUME RENDERING | RAY CASTING, https://www.youtube.com/watch?v=nt1Ss34sae8, fetched 2026-10-27 (unofficial)
[S5] http://www.hugi.scene.org/online/hugi37/hugi%2037%20-%20coding%20adok%20on%20ray%20casting,%20ray%20tracing,%20ray%20marching%20and%20the%20like.htm, http://www.hugi.scene.org/online/hugi37/hugi%2037%20-%20coding%20adok%20on%20ray%20casting,%20ray%20tracing,%20ray%20marching%20and%20the%20like.htm, fetched 2026-10-26 (unofficial)
[S6] Volume Visualization and Volume Rendering Techniques, https://www.cs.unh.edu/~cs880/visualization/Meissner-VolRenderingEGTutorial-rdb.pdf, fetched 2026-10-27 (unofficial)
[S7] Volume visualization and volume rendering techniques, https://vcg.seas.harvard.edu/publications/20000101-volume-visualization-and-volume-rendering-techniques/paper, fetched 2026-10-27 (unofficial)
