# Backward Projection

Also called: Backward Mapping, Backward and forward texture mapping algorithms, Backward texture mapping, Forward texture mapping, image-order algorithms

## Overview
Backward Projection is a rendering paradigm in volume rendering where techniques evaluate each on-screen pixel one at a time to determine its final color and opacity [S1][S3, unofficial]. It solves the problem of mapping 3D volumetric data to a 2D image by iterating over the output image space (pixels) and determining the contributions of the volume integral to the current pixel [S3, unofficial]. This method is distinguished from its siblings, such as [Front-to-Back Layer Traversal](1212-front-to-back-layer-traversal.md) and [Sort-first Parallel Rendering](20612-sort-first-parallel-rendering.md), by its image-order nature: it casts rays from the camera through the volume for each pixel, yielding simple and visually accurate mechanisms for volume rendering [S3, unofficial]. While it produces the best image quality among the paradigms, it offers slower render speed compared to object-order (forward mapping) techniques [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume dataset (scalar or vector field), camera parameters (position, orientation, field of view), and image resolution (width $W$, height $H$) [G].
*   **Output:** A 2D image buffer of size $W \times H$ containing color and opacity values [G].

**Data Structures:**
*   **Image Buffer:** A 1D array or 2D matrix of size $W \times H$. Each element stores the accumulated color $C$ and opacity $\alpha$ [G].
*   **Volume Data:** A 3D array $V(x, y, z)$ storing scalar or vector values [G].
*   **Ray Parameters:** For each pixel $(i, j)$, a ray origin $\mathbf{o}_{i,j}$ and direction $\mathbf{d}_{i,j}$ are computed from camera projection matrices [G].

**Steps:**
1.  **Initialize Image Buffer:** Set all color values $C(i, j) = (0, 0, 0)$ and opacity $\alpha(i, j) = 0$ for all $0 \le i < W, 0 \le j < H$ [G].
2.  **Iterate Over Pixels:** For each pixel $(i, j)$ in the image:
    a.  **Compute Ray:** Determine the ray origin $\mathbf{o}_{i,j}$ and direction $\mathbf{d}_{i,j}$ based on camera projection matrices [G].
    b.  **Initialize Ray State:** Set accumulated color $C_{ray} = (0, 0, 0)$ and accumulated opacity $\alpha_{ray} = 0$ [G].
    c.  **Sample Volume:** Traverse the volume along the ray. For each sample point $\mathbf{p}_k$ along the ray:
        i.  **Sample Value:** Retrieve the volume value $v_k = V(\mathbf{p}_k)$ using interpolation (e.g., trilinear) [G].
        ii. **Compute Transfer Function:** Map $v_k$ to color $c_k$ and opacity $\alpha_k$ using transfer functions [G].
        iii. **Composite:** Update the ray state using the front-to-back compositing equation:
        $$ C_{ray} = C_{ray} + c_k \cdot \alpha_k \cdot \prod_{m=0}^{k-1} (1 - \alpha_m) $$
        $$ \alpha_{ray} = \alpha_{ray} + \alpha_k \cdot \prod_{m=0}^{k-1} (1 - \alpha_m) $$
        *Note: The product term represents the transmittance $T_k = \prod_{m=0}^{k-1} (1 - \alpha_m)$.*
    d.  **Store Result:** Set $C(i, j) = C_{ray}$ and $\alpha(i, j) = \alpha_{ray}$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def backward_projection(volume_data, volume_bounds, camera_origin, camera_directions, image_width, image_height, step_size):
    # volume_data: 3D array of scalars
    # volume_bounds: [min_x, max_x, min_y, max_y, min_z, max_z]
    # camera_origin: 3D vector [G]
    # camera_directions: 2D array of shape (height, width, 3) [G]
    # step_size: distance between samples [G]
    
    # Initialize buffers [G]
    image_color = [[0.0, 0.0, 0.0] for _ in range(image_height * image_width)]
    image_alpha = [0.0] * (image_height * image_width)
    
    for y in range(image_height):
        for x in range(image_width):
            o = camera_origin
            d = camera_directions[y, x]
            
            acc_color = [0.0, 0.0, 0.0]
            acc_alpha = 0.0
            transmittance = 1.0
            t = 0.0
            
            while True:
                pos = [o[0] + t * d[0], o[1] + t * d[1], o[2] + t * d[2]]
                
                # Check bounds
                if not (volume_bounds[0] <= pos[0] <= volume_bounds[1] and
                        volume_bounds[2] <= pos[1] <= volume_bounds[3] and
                        volume_bounds[4] <= pos[2] <= volume_bounds[5]):
                    break
                
                # Sample volume value (e.g., trilinear interpolation) [G]
                v = sample_volume(volume_data, pos)
                
                # Transfer function: map v to color c and opacity alpha [G]
                c, alpha = apply_transfer_function(v)
                
                # Front-to-back compositing
                acc_color[0] += c[0] * alpha * transmittance
                acc_color[1] += c[1] * alpha * transmittance
                acc_color[2] += c[2] * alpha * transmittance
                acc_alpha += alpha * transmittance
                transmittance *= (1.0 - alpha)
                
                if acc_alpha >= 1.0:
                    break
                    
                t += step_size
            
            image_color[y * image_width + x] = acc_color
            image_alpha[y * image_width + x] = acc_alpha
            
    return image_color, image_alpha
```

**Parameters:**
*   `step_size`: Distance between samples. Often set to the voxel size or a fraction thereof [G].
*   `transfer_function`: Maps volume values to color and opacity [G].

**Edge Cases and Pitfalls:**
*   **Precision:** Accumulating small opacity values can lead to precision issues. Using higher precision (e.g., float64) for intermediate calculations may be necessary [G].
*   **Boundaries:** Rays may miss the volume entirely or only partially intersect it. Proper boundary checks are required [G].
*   **Degenerate Input:** If the volume is empty or has no opacity, the image should be black [G].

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
Visibility Thresholding for Scale Backprojection prevents scale information from being backprojected to voxels that correspond to non-target features (e.g., vessels), improving classification accuracy by using a visibility parameter [S5]. A voxel is determined to be not visible from the Laplacian of Gaussian (LoG) extrema if, at some point along the ray connecting the two positions, the intensity is below the threshold $\tau$ [S5]. Alternatively, thresholding can be based on gradient magnitude [S5]. The parameter $\tau$ (tau) is a visibility parameter used to control the sensitivity of the visibility test [S5]. This is a fast approximation; more accurate results can be obtained with a region growing approach added as a post-process based on the initial size-based classification [S5].

### Rear-facing volume rendering view
Rear-facing volume rendering view generates rays for the rear view by reversing the rays used for the frontal view [S6, unofficial]. For each ray, it adds a tile to the existing row of crossings rather than adding new rows of crossings, maintaining the layer hold status in the undrawn buffer [S6, unofficial]. A voxel with a neighbor outside along its column is already identified as a crossing of a frontal ray, so the rear view does not need to re-identify it as a new crossing row [S6, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(W \cdot H \cdot N)$, where $W$ and $H$ are image dimensions and $N$ is the number of samples per ray. This is generally slower than object-order methods for large volumes [G].
*   **Memory Complexity:** $O(W \cdot H)$ for the image buffer, plus $O(V)$ for the volume data [G].
*   **Performance:** Produces the best image quality but offers slow render speed [S1].
*   **Strengths:** High visual accuracy, simple implementation, easy to parallelize on GPUs (each pixel is independent) [G].
*   **Limitations:** Slow for high-resolution images and large volumes, requires careful handling of ray traversal [G].
*   **When to Use:** When image quality is paramount and performance is less critical, or when using hardware acceleration (GPUs) to mitigate speed issues [G].
*   **When Not to Use:** When real-time performance is required for large volumes and object-order methods (like splatting) are more suitable [G].

## Background
Backward Projection, also known as image-order rendering or backward mapping, is a fundamental technique in volume rendering [S1][S3, unofficial]. It was proposed in the late 1980s and early 1990s, with key contributions from Levoy (1988), Sabella (1988), and Danskin and Hanrahan (1992) [S3, unofficial]. The method is based on the principle of casting rays from the camera through the volume for each pixel and accumulating the contributions along the ray [S3, unofficial]. The technique is often implemented using ray casting, which simulates optical projections of light rays through the dataset [S3, unofficial].

## Sources
[S1] Innovative Computing Systems in Volume Rendering for the Medical Images, https://doi.org/10.1145/3003733.3003752, fetched 2026-11-01
[S2] Image-based volume rendering, https://openalex.org/W2514442513, fetched 2026-10-26 (unofficial)
[S3] Hardware-Accelerated Volume Rendering, https://vcg.seas.harvard.edu/publications/20040101-hardware-accelerated-volume-rendering/paper, fetched 2026-10-27 (unofficial)
[S4] ApaarRaina/DiffTomo, https://github.com/ApaarRaina/DiffTomo, fetched 2026-10-27 (unofficial)
[S5] PDF Size-based Transfer Functions: A New Volume Exploration Technique, http://carloscorrea.com/docs/vis08.pdf, fetched 2026-10-29
[S6] Render surfaces from behind too, and at 2 mm however long the volume, https://github.com/pymedphys/pymedphys/pull/2434, fetched 2026-10-26 (unofficial)
