# Backward Projection

Also called: Backward Mapping, Backward and forward texture mapping algorithms, Backward texture mapping, Forward texture mapping, image-order algorithms

## Overview
Backward Projection is a rendering paradigm in volume rendering where techniques evaluate each on-screen pixel one at a time to determine its final color [S1]. It solves the problem of mapping 3D volumetric data to a 2D image by iterating over the output image space (pixels) and determining the contributions of the volume integral to the current pixel [S3, unofficial]. This method is distinguished from its siblings, such as [Front-to-Back Layer Traversal](1212-front-to-back-layer-traversal.md) and [Sort-first Parallel Rendering](20612-sort-first-parallel-rendering.md), by its image-order nature: it casts rays into the volume for every pixel, yielding simple and visually accurate mechanisms for volume rendering, often referred to as ray casting [S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume dataset (scalar or vector field), a camera model (view and projection matrices), and an output image buffer (width $W$, height $H$, channels $C$) [G].
*   **Output:** A 2D image where each pixel $(i, j)$ contains the accumulated radiance or opacity [G].

**Data Structures:**
*   **Volume:** Stored as a 3D array or grid. Access is typically via trilinear interpolation [G].
*   **Image Buffer:** A 1D array or 2D array of size $W \times H \times C$ [G].
*   **Ray State:** For each pixel, the ray origin $\mathbf{o}$ and direction $\mathbf{d}$ in world or camera space [G].

**Steps:**
1.  **Initialize Image Buffer:** Set all pixel values to zero (or background color) [G].
2.  **Iterate Pixels:** Loop over every pixel $(i, j)$ in the output image [G].
3.  **Ray Generation:** Compute the ray origin $\mathbf{o}_{i,j}$ and direction $\mathbf{d}_{i,j}$ for the current pixel based on the camera parameters [G].
4.  **Ray-Volume Intersection:** Determine the entry and exit points of the ray within the volume bounds [G].
5.  **Sampling Loop:** Advance along the ray from entry to exit. For each sample point $\mathbf{x}$:
    *   Sample the volume value $c(\mathbf{x})$ (color/density) and opacity $\alpha(\mathbf{x})$ using interpolation [G].
    *   Accumulate the contribution using the volume rendering integral. A common approximation (Riemann sum) uses the equation:
        $$ I(\hat{x}) = \sum_{l=1}^{L} c(x_l) \alpha_l \prod_{j=1}^{l-1} (1 - \alpha_j) $$
        where $L$ is the number of samples, $c(x_l)$ is the color at sample $l$, and $\alpha_l$ is the opacity [S3, unofficial].
6.  **Write to Buffer:** Store the accumulated result for pixel $(i, j)$ in the image buffer [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def backward_projection(volume_data, volume_bounds, camera_matrix, image_width, image_height, channels, samples_per_ray):
    # Initialize output buffer
    image_buffer = [0.0] * (image_height * image_width * channels)

    # Precompute ray origins and directions for all pixels
    ray_origins = []
    ray_directions = []
    for j in range(image_height):
        for i in range(image_width):
            # Map pixel coordinates to normalized device coordinates
            u = (2.0 * i / image_width) - 1.0
            v = (2.0 * j / image_height) - 1.0
            # Transform to world space using camera matrix [G]
            origin = [0.0, 0.0, 0.0]
            direction = [u, v, 1.0]
            ray_origins.append(origin)
            ray_directions.append(direction)

    for j in range(image_height):
        for i in range(image_width):
            idx = j * image_width + i
            origin = ray_origins[idx]
            direction = ray_directions[idx]

            # Ray-AABB intersection (Slab method)
            t_min = -float('inf')
            t_max = float('inf')
            hit = True
            for axis in range(3):
                if abs(direction[axis]) < 1e-8:
                    if origin[axis] < volume_bounds[axis * 2] or origin[axis] > volume_bounds[axis * 2 + 1]:
                        hit = False
                        break
                    continue
                t1 = (volume_bounds[axis * 2] - origin[axis]) / direction[axis]
                t2 = (volume_bounds[axis * 2 + 1] - origin[axis]) / direction[axis]
                t_enter = min(t1, t2)
                t_exit = max(t1, t2)
                t_min = max(t_min, t_enter)
                t_max = min(t_max, t_exit)

            if not hit or t_max < t_min or t_max < 0.0:
                continue

            accumulated_color = [0.0] * channels
            accumulated_opacity = 0.0
            step_size = (t_max - t_min) / samples_per_ray

            for k in range(samples_per_ray):
                t = t_min + k * step_size
                sample_point = [origin[d] + t * direction[d] for d in range(3)]

                # Trilinear interpolation (standard graphics operation) [G]
                c, alpha = sample_volume_trilinear(volume_data, sample_point, volume_bounds)

                # Front-to-back compositing
                weight = alpha * (1.0 - accumulated_opacity)
                for ch in range(channels):
                    accumulated_color[ch] += c[ch] * weight
                accumulated_opacity += weight

                if accumulated_opacity >= 1.0:
                    break

            for ch in range(channels):
                image_buffer[(j * image_width + i) * channels + ch] = accumulated_color[ch]

    return image_buffer

def sample_volume_trilinear(volume_data, point, bounds):
    # Normalize point to [0,1] range based on bounds
    # Perform trilinear interpolation across volume_data
    # Return color array and scalar alpha
    # Standard graphics operation [G]
    return [0.0, 0.0, 0.0], 0.0
```

**Parameters:**
*   `samples_per_ray`: Number of samples along each ray. Not given in the sources.
*   `volume_bounds`: The 3D bounding box of the volume data [G].

**Edge Cases and Pitfalls:**
*   **Precision:** Floating-point precision errors can accumulate during the integration step, especially with many samples [G].
*   **Boundaries:** Rays missing the volume entirely must be handled to avoid out-of-bounds memory access [G].
*   **Degenerate Input:** If the volume has zero opacity everywhere, the result is the background color [G].

## Subtopics

### [GPU Backprojection](5843-gpu-backprojection.md)
GPU Backprojection is a rendering pass that visualizes detected scale-space blobs by mapping projection data back into a 3D reconstruction volume. It solves the problem of efficiently computing weighted contributions of scale-space features to image pixels by parallelizing the accumulation over the output space (voxels or pixels) on NVIDIA GPUs. It is distinguished from its siblings by its specific application to scale-space blob visualization and its implementation as a CUDA kernel that decouples the expensive scale-space computation from the frequent backprojection step, unlike [Ray Segment Projection to Image](7631-ray-segment-projection-to-image.md) which projects geometric primitives, or [Cone Beam Forward Projection with Trilinear Interpolation](8247-cone-beam-forward-projection-with-trilinear-interpolation.md) which performs the forward mapping.

### [Ray Segment Projection to Image](7631-ray-segment-projection-to-image.md)
This method computes the bounding segment of a ray (defined by origin and direction) that overlaps with the canonical image frame, returning the parametric $t$-range and the 2D $xy$ coordinates at the entry and exit points. It solves the problem of determining which parts of a 3D ray are visible within the 2D image plane boundaries, which is a prerequisite for subsequent rasterization or sampling in backward projection pipelines. It differs from [GPU Backprojection](5843-gpu-backprojection.md) by explicitly computing geometric bounds rather than relying on hardware rasterization, and from [Cone Beam Forward Projection with Trilinear Interpolation](8247-cone-beam-forward-projection-with-trilinear-interpolation.md) by operating on individual rays rather than volumetric integration.

### [Cone Beam Forward Projection with Trilinear Interpolation](8247-cone-beam-forward-projection-with-trilinear-interpolation.md)
Cone Beam Forward Projection computes the line integrals of a 3D volume along rays defined by a source and a 2D detector array, simulating the acquisition of projection data (sinograms) for cone-beam geometry. It differs from its sibling [GPU Backprojection](5843-gpu-backprojection.md) by integrating volume values along rays rather than distributing detector values into the volume, and from [Ray Segment Projection to Image](7631-ray-segment-projection-to-image.md) by explicitly handling the 3D-to-2D perspective projection geometry with trilinear interpolation. It is the primary forward operator for iterative reconstruction algorithms like [Differentiable Forward Projection (Mesh)](13343-differentiable-forward-projection-mesh.md) and [3D Siddon's Method for Intercept Matrix Calculation](14467-3d-siddon-s-method-for-intercept-matrix-calculation.md).

### [Circular Integral Convolution](8507-circular-integral-convolution.md)
Circular Integral Convolution generates a blurred image from a scan by integrating ray values across all angles for each point, effectively filtering the true image with a $1/r$-weighted kernel. It serves as a pre-processing step for deconvolution-based reconstruction rather than a full reconstruction method itself.

### [Gaussian Texture Filtering via Jacobian Back-projection](16469-gaussian-texture-filtering-via-jacobian-back-projection.md)
Gaussian Texture Filtering via Jacobian Back-projection computes the color of a screen pixel by integrating a texture signal against a Gaussian filter, where the filter is back-projected from screen space to texture space using the local affine approximation (Jacobian) of the texture mapping. It solves the problem of aliasing in texture mapping by explicitly modeling the pixel footprint as a Gaussian and adapting its shape in texture space based on the local distortion of the surface mapping. Unlike sibling methods that rely on pre-filtered mipmaps or simple box filters, this method evaluates the convolution between the screen-space filter and the projected texture directly in the texture domain.

### [Texture-Mapped Fan-Beam Backprojection](22622-texture-mapped-fan-beam-backprojection.md)
This method extends parallel beam reconstruction to divergent beam geometry by leveraging hardware-accelerated texture mapping and z-depth cueing to handle the $1/r^2$ attenuation term without additional computational cost. It differs from Parallel Beam Backprojection by using a triangular fan geometry instead of a circular strip, while maintaining similar rendering complexity.

### Visibility Thresholding for Scale Backprojection
A method to prevent scale information from being backprojected to voxels that do not correspond to the target feature (e.g., vessels), improving classification accuracy by using a visibility parameter [S5]. A voxel is determined to be not visible from the Laplacian of Gaussian (LoG) extrema if, at some point along the ray connecting the two positions, the intensity is below the threshold $\tau$. Alternatively, thresholding can be based on gradient magnitude [S5]. The parameter $\tau$ (tau) is a visibility parameter used to control the sensitivity of the visibility test, based on scalar value or gradient magnitude [S5]. This is a fast approximation; more accurate results can be obtained with a region growing approach added as a post-process based on the initial size-based classification [S5].

### Rear-facing volume rendering view
Generate rays for the rear view by reversing the rays used for the frontal view [S6, unofficial]. For each ray, add a tile to the existing row of crossings rather than adding new rows of crossings, maintaining the layer hold status in the undrawn buffer [S6, unofficial]. A voxel with a neighbor outside along its column is already identified as a crossing of a frontal ray, so the rear view does not need to re-identify it as a new crossing row [S6, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
*   **Time:** Not given in the sources.
*   **Memory:** Not given in the sources.

**Measured Performance:**
*   Produces the best image quality but offers slow render speed compared to object-order methods [S1].

**Strengths and Limitations:**
*   **Strengths:** High visual accuracy, simple implementation [S3, unofficial].
*   **Limitations:** Computationally expensive for high-resolution volumes or large images due to the per-pixel ray casting [S1].

**When to Use:**
*   When image quality is paramount and computational resources are sufficient [G].

**When Not to Use:**
*   When real-time performance is critical and the volume is large [G].
*   When object-order methods (like splatting) can provide acceptable quality with significantly lower computational cost [G].

## Background
Backward Projection, also known as backward mapping or image-order rendering, has been a fundamental paradigm in volume rendering since the late 1980s. Key early works include Levoy (1988), Sabella (1988), and Danskin and Hanrahan (1992) [S3, unofficial]. It is often contrasted with forward mapping (object-order) techniques, which project data from the volume to the image space [S1].

## Sources
[S1] Innovative Computing Systems in Volume Rendering for the Medical Images, https://doi.org/10.1145/3003733.3003752, fetched 2026-11-01
[S2] Image-based volume rendering, https://openalex.org/W2514442513, fetched 2026-10-26 (unofficial)
[S3] Hardware-Accelerated Volume Rendering, https://vcg.seas.harvard.edu/publications/20040101-hardware-accelerated-volume-rendering/paper, fetched 2026-10-27 (unofficial)
[S4] ApaarRaina/DiffTomo, https://github.com/ApaarRaina/DiffTomo, fetched 2026-10-27 (unofficial)
[S5] PDF Size-based Transfer Functions: A New Volume Exploration Technique, http://carloscorrea.com/docs/vis08.pdf, fetched 2026-10-29
[S6] Render surfaces from behind too, and at 2 mm however long the volume, https://github.com/pymedphys/pymedphys/pull/2434, fetched 2026-10-26 (unofficial)
