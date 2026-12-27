# Backward Projection

Also called: Backward Mapping, Backward and forward texture mapping algorithms, Backward texture mapping, Forward texture mapping, image-order algorithms

## Overview
Backward Projection is a rendering paradigm in volume rendering where techniques evaluate each on-screen pixel one at a time to determine its final color [S1]. It solves the problem of mapping 3D volumetric data to a 2D image by iterating over the output image space and determining the contributions of the volume integral to the current pixel [S3, unofficial]. This method is distinguished from its siblings, such as [Front-to-Back Layer Traversal](1212-front-to-back-layer-traversal.md) and [Sort-first Parallel Rendering](20612-sort-first-parallel-rendering.md), by its image-order approach, which typically yields the best image quality but offers slower render speeds compared to object-order (forward mapping) techniques [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volumetric dataset (scalar or vector field), camera parameters (view matrix, projection matrix), and output image dimensions (width $W$, height $H$) [G].
*   **Output:** A 2D image buffer of size $W \times H$, where each pixel contains the accumulated radiance or opacity [G].

**Data Structures:**
*   **Volume Grid:** A 3D array of voxels. Access is typically via trilinear interpolation for smoothness or nearest-neighbor for speed [G].
*   **Image Buffer:** A 2D array of size $W \times H$, storing the accumulated result (e.g., color and opacity) [G].

**Algorithm Steps:**
1.  **Initialize Image Buffer:** Set all pixels in the output image to transparent (opacity 0) and black (color 0) [G].
2.  **Iterate Pixels:** Loop through each pixel $(u, v)$ in the output image, where $u \in [0, W-1]$ and $v \in [0, H-1]$ [G].
3.  **Ray Construction:** For each pixel $(u, v)$, construct a ray in world space. This involves unprojecting the pixel coordinates to view space and then to world space using the inverse of the view-projection matrix. The ray is defined by an origin $\mathbf{o}$ and a direction $\mathbf{d}$ [G].
4.  **Ray-Volume Intersection:** Determine the entry and exit points of the ray with the volume bounding box. Calculate the parametric range $[t_{min}, t_{max}]$ along the ray where the volume is sampled [G].
5.  **Sampling Loop:** Iterate along the ray from $t_{min}$ to $t_{max}$ with a fixed step size $\Delta t$ (or adaptive step size) [G].
    *   Calculate the 3D position $\mathbf{p} = \mathbf{o} + t \cdot \mathbf{d}$ [G].
    *   Sample the volume at $\mathbf{p}$ to get the scalar value $s$ and derive color $c$ and opacity $\alpha$ using transfer functions [G].
    *   Accumulate the contribution to the current pixel using the volume rendering integral [S3, unofficial]. The standard front-to-back compositing equation is:
        $$ I = \sum_{l=1}^{n} c_l \alpha_l \prod_{j=1}^{l-1} (1 - \alpha_j) $$
        where $c_l$ and $\alpha_l$ are the color and opacity at sample $l$, and the product term represents the transmittance from previous samples [S3, unofficial].
6.  **Store Result:** Write the accumulated color and opacity to the pixel $(u, v)$ in the image buffer [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def normalize(v):
    l = math.sqrt(dot(v, v))
    return [v[0]/l, v[1]/l, v[2]/l]

def sample_trilinear(vol, dims, origin, spacing, pos):
    inv_sp = 1.0 / spacing
    x = (pos[0] - origin[0]) * inv_sp
    y = (pos[1] - origin[1]) * inv_sp
    z = (pos[2] - origin[2]) * inv_sp
    # Clamp to valid grid range, leaving room for interpolation neighbors
    x = max(0.0, min(float(dims[0] - 2), x))
    y = max(0.0, min(float(dims[1] - 2), y))
    z = max(0.0, min(float(dims[2] - 2), z))
    x0, y0, z0 = int(x), int(y), int(z)
    x1, y1, z1 = x0 + 1, y0 + 1, z0 + 1
    dx, dy, dz = x - x0, y - y0, z - z0
    def v(z, y, x): return vol[z][y][x]
    c00 = v(z0, y0, x0) * (1 - dx) + v(z0, y0, x1) * dx
    c01 = v(z0, y1, x0) * (1 - dx) + v(z0, y1, x1) * dx
    c10 = v(z1, y0, x0) * (1 - dx) + v(z1, y0, x1) * dx
    c11 = v(z1, y1, x0) * (1 - dx) + v(z1, y1, x1) * dx
    return c00 * (1 - dy) + c01 * dy, c10 * (1 - dy) + c11 * dy

def backward_projection(volume_data, volume_dims, volume_origin, volume_spacing, width, height, fov, image_buffer):
    # volume_data: 3D array [z][y][x]
    # volume_dims: (dx, dy, dz)
    # volume_origin: (ox, oy, oz)
    # volume_spacing: float
    # image_buffer: 2D array [height][width] of [r, g, b, a] initialized to 0.0
    # fov: vertical field of view in radians

    aspect = width / height
    tan_half_fov = math.tan(fov / 2.0)

    for y in range(height):
        for x in range(width):
            # 1. Construct ray in view space (G)
            ndc_x = (2.0 * (x + 0.5) / width) - 1.0
            ndc_y = 1.0 - (2.0 * (y + 0.5) / height)
            ray_dir = normalize([ndc_x * tan_half_fov * aspect, ndc_y * tan_half_fov, 1.0])
            ray_origin = [0.0, 0.0, 0.0]

            # 2. Intersect with volume bounding box (G)
            t_min = -float('inf')
            t_max = float('inf')
            for axis in range(3):
                inv_ray = 1.0 / ray_dir[axis] if ray_dir[axis] != 0.0 else float('inf')
                t1 = (volume_origin[axis] - ray_origin[axis]) * inv_ray
                t2 = (volume_origin[axis] + volume_dims[axis] * volume_spacing - ray_origin[axis]) * inv_ray
                if ray_dir[axis] > 0:
                    t_min = max(t_min, t1)
                    t_max = min(t_max, t2)
                else:
                    t_min = max(t_min, t2)
                    t_max = min(t_max, t1)

            if t_max < t_min:
                continue

            # 3. Front-to-back compositing (S3, unofficial)
            acc_r, acc_g, acc_b, acc_a = 0.0, 0.0, 0.0, 0.0
            transmittance = 1.0
            t = t_min
            step = volume_spacing

            while t < t_max:
                # 4. Sample position in world space
                pos_world = [ray_origin[i] + t * ray_dir[i] for i in range(3)]
                
                # 5. Sample volume (G)
                scalar, _ = sample_trilinear(volume_data, volume_dims, volume_origin, volume_spacing, pos_world)
                
                # 6. Transfer function (G)
                color = [scalar, scalar, scalar]
                opacity = scalar * 0.1

                # 7. Composite (S3, unofficial)
                contribution = opacity * transmittance
                acc_r += color[0] * contribution
                acc_g += color[1] * contribution
                acc_b += color[2] * contribution
                acc_a += contribution
                transmittance *= (1.0 - opacity)

                if transmittance < 0.001:
                    break
                t += step

            image_buffer[y][x] = [acc_r, acc_g, acc_b, acc_a]
    return image_buffer
```

**Parameters:**
*   **Step Size ($\Delta t$):** Determines sampling density. Smaller steps increase quality but reduce performance [G].
*   **Transfer Function:** Maps scalar values to color and opacity. Specific to the dataset and visualization goal [G].

**Edge Cases and Pitfalls:**
*   **Precision:** Floating-point precision errors in ray intersection and accumulation can affect accuracy, especially for large volumes or distant cameras [G].
*   **Boundaries:** Rays may sample outside the volume grid; coordinates must be clamped or handled with appropriate boundary conditions [G].
*   **Degenerate Rays:** Zero direction components or rays parallel to grid axes require special handling to avoid division-by-zero during intersection calculations [G].

## Subtopics

### [GPU Backprojection](5843-gpu-backprojection.md)
GPU Backprojection is a rendering pass that visualizes detected scale-space blobs by mapping projection data back into a 3D reconstruction volume. It solves the problem of efficiently computing weighted contributions of scale-space features to image pixels by parallelizing the accumulation over the output space on NVIDIA GPUs. It is distinguished from its siblings by its specific application to scale-space blob visualization and its implementation as a CUDA kernel that decouples the expensive scale-space computation from the frequent backprojection step.

### [Ray Segment Projection to Image](7631-ray-segment-projection-to-image.md)
This method computes the bounding segment of a ray (defined by origin and direction) that overlaps with the canonical image frame, returning the parametric $t$-range and the 2D $xy$ coordinates at the entry and exit points.

### [Cone Beam Forward Projection with Trilinear Interpolation](8247-cone-beam-forward-projection-with-trilinear-interpolation.md)
Cone Beam Forward Projection computes the line integrals of a 3D volume along rays defined by a source and a 2D detector array, simulating the acquisition of projection data (sinograms) for cone-beam geometry. It differs from its sibling [GPU Backprojection](5843-gpu-backprojection.md) by integrating volume values along rays rather than distributing detector values into the volume, and from [Ray Segment Projection to Image](7631-ray-segment-projection-to-image.md) by explicitly handling the 3D-to-2D perspective projection geometry with trilinear interpolation. It is the primary forward operator for iterative reconstruction algorithms like [Differentiable Forward Projection (Mesh)](13343-differentiable-forward-projection-mesh.md) and [3D Siddon's Method for Intercept Matrix Calculation](14467-3d-siddon-s-method-for-intercept-matrix-calculation.md).

### [Circular Integral Convolution](8507-circular-integral-convolution.md)
Circular Integral Convolution generates a blurred image from a scan by integrating ray values across all angles for each point, effectively filtering the true image with a $1/r$-weighted kernel. It serves as a pre-processing step for deconvolution-based reconstruction rather than a full reconstruction method itself.

### [Gaussian Texture Filtering via Jacobian Back-projection](16469-gaussian-texture-filtering-via-jacobian-back-projection.md)
Gaussian Texture Filtering via Jacobian Back-projection computes the color of a screen pixel by integrating a texture signal against a Gaussian filter, where the filter is back-projected from screen space to texture space using the local affine approximation (Jacobian) of the texture mapping. It solves the problem of aliasing in texture mapping by explicitly modeling the pixel footprint as a Gaussian and adapting its shape in texture space based on the local distortion of the surface mapping. Unlike sibling methods that rely on pre-filtered mipmaps or simple box filters, this method evaluates the convolution between the screen-space filter and the projected texture directly in the texture domain.

### [Texture-Mapped Fan-Beam Backprojection](22622-texture-mapped-fan-beam-backprojection.md)
This method extends parallel beam reconstruction to divergent beam geometry by leveraging hardware-accelerated texture mapping and z-depth cueing to handle the $1/r^2$ attenuation term without additional computational cost. It differs from Parallel Beam Backprojection by using a triangular fan geometry instead of a circular strip, while maintaining similar rendering complexity.

### Visibility Thresholding for Scale Backprojection
Visibility Thresholding for Scale Backprojection is a method to prevent scale information from being backprojected to those voxels that correspond to vessels, giving a better classification of the brain [S5]. A voxel is determined to be not visible from the Laplacian of Gaussian (LoG) extrema if, at some point along the ray connecting the two positions, the intensity is below the threshold $\tau$ [S5]. Alternatively, thresholding can be based on gradient magnitude [S5]. The parameter $\tau$ (tau) is a visibility parameter used to control the sensitivity of the visibility test, based on scalar value or gradient magnitude [S5]. This is a fast approximation; more accurate results can be obtained with a region growing approach added as a post-process based on the initial size-based classification [S5].

### Rear-facing volume rendering view
This variant generates rays for the rear view by reversing the rays used for the frontal view [S6, unofficial]. For each ray, it adds a tile to the existing row of crossings rather than adding new rows of crossings, maintaining the layer hold status in the undrawn buffer [S6, unofficial]. A voxel with a neighbor outside along its column is already identified as a crossing of a frontal ray, so the rear view does not need to re-identify it as a new crossing row [S6, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(W \cdot H \cdot N)$, where $W$ and $H$ are image dimensions and $N$ is the number of samples per ray [G]. This is generally slower than object-order methods for large volumes due to the per-pixel ray casting [S1].
*   **Memory Complexity:** $O(W \cdot H)$ for the image buffer, plus $O(V)$ for the volume data, where $V$ is the number of voxels [G].
*   **Performance:** Produces the best image quality but offers slow render speed compared to object-order methods [S1].
*   **Strengths:** High visual accuracy, simple implementation, easy to parallelize on GPUs [G].
*   **Limitations:** Slow for high-resolution volumes and large viewports, prone to aliasing if sampling is insufficient [G].
*   **When to Use:** When image quality is paramount and performance constraints are manageable, or when using hardware acceleration [G].
*   **When Not to Use:** For real-time applications with very large volumes where object-order methods (like splatting) are more suitable [G].

## Background
Backward Projection, also known as image-order rendering or backward mapping, has been a fundamental technique in volume rendering since its early development [S1][S3, unofficial]. It was introduced in seminal works such as those by Levoy (1988), Sabella (1988), and Danskin and Hanrahan (1992) [S3, unofficial]. The method is based on the principle of evaluating the volume rendering integral for each pixel in the output image [S3, unofficial]. It has been widely used in medical imaging and scientific visualization due to its ability to produce high-quality images [S1]. The technique has evolved with hardware advancements, particularly with the development of algorithms designed to lend themselves to feasible hardware or parallel implementation, which have enabled interactive frame rates [S2, unofficial].

## Sources
[S1] Innovative Computing Systems in Volume Rendering for the Medical Images, https://doi.org/10.1145/3003733.3003752, fetched 2026-11-01
[S2] Image-based volume rendering, https://openalex.org/W2514442513, fetched 2026-10-26 (unofficial)
[S3] Hardware-Accelerated Volume Rendering, https://vcg.seas.harvard.edu/publications/20040101-hardware-accelerated-volume-rendering/paper, fetched 2026-10-27 (unofficial)
[S4] ApaarRaina/DiffTomo, https://github.com/ApaarRaina/DiffTomo, fetched 2026-10-27 (unofficial)
[S5] PDF Size-based Transfer Functions: A New Volume Exploration Technique, http://carloscorrea.com/docs/vis08.pdf, fetched 2026-10-29
[S6] Render surfaces from behind too, and at 2 mm however long the volume, https://github.com/pymedphys/pymedphys/pull/2434, fetched 2026-10-26 (unofficial)
