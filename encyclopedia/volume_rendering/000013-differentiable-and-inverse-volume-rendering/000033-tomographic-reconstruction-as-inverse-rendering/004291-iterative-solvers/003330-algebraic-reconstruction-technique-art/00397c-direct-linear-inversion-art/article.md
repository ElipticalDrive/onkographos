# Direct Linear Inversion (ART)

Also called: Algebraic Reconstruction Technique (ART) - Matrix Inversion Variant, Image reconstruction via matrix inversion, Matrix Inversion, Matrix Inversion Tomography, Pseudo-inverse Reconstruction

## Overview
Direct Linear Inversion treats the discrete Radon transform as a linear matrix multiplication, solving for the original image by computing the pseudo-inverse of the projection matrix [S1, unofficial]. Unlike iterative solvers such as [Simultaneous Algebraic Reconstruction Technique (SART)](10119-simultaneous-algebraic-reconstruction-technique-sart.md) which minimize residuals over multiple steps, this method computes the solution in a single matrix operation [S1, unofficial]. It is distinguished by its computational simplicity for small images but suffers from high time complexity, making it unsuitable for large-scale tomography [S1, unofficial].

## How it works
**Inputs:**
- Image dimensions: width $w$, height $h$ [S1, unofficial].
- Scan parameters: number of angles $N_\theta$, number of rays per angle $N_r$ [S1, unofficial].
- Sinogram data: vector $V$ of size $N_\theta \times N_r$ containing line integrals [S1, unofficial].

**Outputs:**
- Reconstructed image: vector $R$ of size $w \times h$, reshaped into a $w \times h$ image [S1, unofficial].

**Data Structures:**
- Projection Matrix $M$: A dense matrix of size $(angles \times rays) \times (width \times height)$ [S1, unofficial].
  - Rows correspond to specific rays at specific angles [S1, unofficial].
  - Columns correspond to pixels in the image, indexed by $y \cdot width + x$ [S1, unofficial].
  - Entries $M_{ij}$ are weights representing the intersection length of the $i$-th ray with the $j$-th pixel [S1, unofficial].

**Steps:**

1.  **Build the Projection Matrix $M$:**
    For each angle index $angle\_num \in [0, angles)$ and each ray index $ray\_num \in [0, rays)$:
    a.  Calculate the ray geometry. In parallel-beam geometry, rays are defined by their angle $\theta_{angle\_num}$ and offset [S1, unofficial].
    b.  Calculate the ray start and end points in normalized coordinates $(-1..1)$ [S1, unofficial].
    c.  For each pixel $(x, y)$ in the image:
        i.  Model the pixel as a solid square.
        ii. Model the ray as a zero-width line.
        iii. Calculate the intersection length $wt$ between the ray segment and the pixel square [S1, unofficial].
        iv. Set $M[angle\_num \cdot rays + ray\_num, y \cdot width + x] = wt$ [S1, unofficial].

2.  **Compute the Pseudo-Inverse $M^+$:**
    Compute the Moore-Penrose pseudo-inverse of $M$ [S1, unofficial]. To handle non-square or ill-conditioned matrices, a regularization threshold $\lambda$ is applied to small singular values [S1, unofficial].
    -   Typical threshold: $\lambda = 10^{-6}$ [S1, unofficial].
    -   If using Cholesky-based stabilization (see Subtopics), solve the normal equations $F^T F x = F^T y$ [S2, unofficial].

3.  **Reconstruct the Image:**
    a.  Construct the input vector $V$ from the sinogram data, where $V$ has length $angles \times rays$ [S1, unofficial].
    b.  Compute the reconstruction vector $R = M^+ V$ [S1, unofficial].
    c.  Reshape $R$ into an image of dimensions $width \times height$ [S1, unofficial].

**Parameters:**
-   **Angle Step Size:** $\Delta \theta = \pi / angles$ [S1, unofficial].
-   **Ray Offset (Half-width of scan range):** $\sqrt{2}$ [S1, unofficial].
-   **Ray Step Size:** $\Delta r = 2\sqrt{2} / (rays - 1)$ [S1, unofficial].
-   **Regularization Threshold:** $10^{-6}$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def clip_line_to_rect(x1, y1, x2, y2, xmin, xmax, ymin, ymax):
    """[G] Standard Liang-Barsky line clipping against an axis-aligned rectangle."""
    dx = x2 - x1
    dy = y2 - y1
    t_min, t_max = 0.0, 1.0

    # Left
    if dx != 0:
        t = (xmin - x1) / dx
        if dx < 0:
            if t > t_max: return None, None
            if t > t_min: t_min = t
        else:
            if t < t_min: return None, None
            if t < t_max: t_max = t
    # Right
    if dx != 0:
        t = (xmax - x1) / dx
        if dx < 0:
            if t < t_min: return None, None
            if t < t_max: t_max = t
        else:
            if t > t_max: return None, None
            if t > t_min: t_min = t
    # Bottom
    if dy != 0:
        t = (ymin - y1) / dy
        if dy < 0:
            if t > t_max: return None, None
            if t > t_min: t_min = t
        else:
            if t < t_min: return None, None
            if t < t_max: t_max = t
    # Top
    if dy != 0:
        t = (ymax - y1) / dy
        if dy < 0:
            if t < t_min: return None, None
            if t < t_max: t_max = t
        else:
            if t > t_max: return None, None
            if t > t_min: t_min = t

    if t_min > t_max: return None, None
    return (x1 + t_min * dx, y1 + t_min * dy), (x1 + t_max * dx, y1 + t_max * dy)

def calculate_scan_weights(ray_start, ray_end, pixel_x, pixel_y, pixel_size):
    """[G] Calculate intersection length of a ray with a pixel square."""
    x_min = pixel_x - pixel_size / 2
    x_max = pixel_x + pixel_size / 2
    y_min = pixel_y - pixel_size / 2
    y_max = pixel_y + pixel_size / 2
    clipped_start, clipped_end = clip_line_to_rect(
        ray_start[0], ray_start[1], ray_end[0], ray_end[1],
        x_min, x_max, y_min, y_max
    )
    if clipped_start is None or clipped_end is None:
        return 0.0
    dx = clipped_end[0] - clipped_start[0]
    dy = clipped_end[1] - clipped_start[1]
    return np.sqrt(dx**2 + dy**2)

def compute_pseudo_inverse(M, threshold=1e-6):
    """[G] Standard SVD-based pseudo-inverse with regularization threshold."""
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    s_inv = np.where(s > threshold, 1.0 / s, 0.0)
    return (Vt.T * s_inv) @ U.T

def direct_linear_inversion(width, height, angles, rays, sinogram_data):
    """[S1, unofficial] Reconstructs an image using Direct Linear Inversion."""
    # 1. Build Projection Matrix M
    num_measurements = angles * rays
    num_pixels = width * height
    M = np.zeros((num_measurements, num_pixels))

    ray_offset_max = np.sqrt(2)
    ray_step = 2 * ray_offset_max / (rays - 1)
    angle_step = np.pi / angles
    pixel_size = 1.0 / width

    for angle_num in range(angles):
        theta = angle_num * angle_step
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)
        for ray_num in range(rays):
            offset = -ray_offset_max + ray_num * ray_step
            dx = -sin_t
            dy = cos_t
            ray_center_x = offset * cos_t
            ray_center_y = offset * sin_t
            # Calculate ray start and end points in normalized coordinates (-1..1)
            ray_start = np.array([ray_center_x - 2.0 * dx, ray_center_y - 2.0 * dy])
            ray_end = np.array([ray_center_x + 2.0 * dx, ray_center_y + 2.0 * dy])
            row_idx = angle_num * rays + ray_num
            for y in range(height):
                for x in range(width):
                    px = (x + 0.5) / width - 0.5
                    py = (y + 0.5) / height - 0.5
                    wt = calculate_scan_weights(ray_start, ray_end, px, py, pixel_size)
                    M[row_idx, y * width + x] = wt

    # 2. Compute Pseudo-Inverse
    # Compute the pseudo-inverse of the forward matrix M using a regularization threshold of 1e-6
    M_pseudo = compute_pseudo_inverse(M, threshold=1e-6)

    # 3. Reconstruct
    # Construct the input vector V from the scan data, where V has length angles * rays
    V = sinogram_data.flatten()
    # Compute the reconstruction vector R = M_pseudo * V and reshape into an Image of dimensions width x height
    R = M_pseudo @ V
    reconstructed_image = R.reshape((width, height))
    return reconstructed_image
```

**Edge Cases and Pitfalls:**
- The 180-degree case is avoided because it is identical to the 0-degree case in parallel-beam geometry [S1, unofficial].
- Discretization effects, particularly with odd/even ray counts, cause error variation in small images [S1, unofficial].
- The matrix does not need to be square ($wh \neq angles \times rays$) because the pseudo-inverse is used [S1, unofficial].

## Subtopics

### Direct Inversion with Cholesky Factorization
A variant that solves the linear inverse problem $y = Fx$ by computing the inverse of the forward operator $F$, stabilized using Cholesky factorization [S2, unofficial]. It forms the normal equation $F^T y = F^T F x = B x$ and factorizes the symmetric matrix $B$ into $L_c L_c^T$ [S2, unofficial]. This approach is computationally straightforward but highly vulnerable to noise, failing to reconstruct noisy phantom data with even small perturbations (e.g., 0.3% noise level) [S2, unofficial]. Unlike iterative methods which may show semi-convergence, this direct method lacks stability under noisy conditions [S2, unofficial].

## Operating characteristics
-   **Time Complexity:** $O((wh)^3)$ for a naive implementation, where $w$ and $h$ are image dimensions [S1, unofficial]. In terms of image edge length $L$, this is roughly $O(L^6)$ [S1, unofficial].
-   **Performance:** For a 35x40 scan reconstruction, RMS error $< 1.0 \times 10^{-7}$ was measured on an old MacBook, taking 20 seconds [S1, unofficial]. For an 8x8 synthetic image with 10x10 scan, RMS error $< 1.0 \times 10^{-10}$ [S1, unofficial].
-   **Strengths:** Simple to implement; does not require iterative convergence checks; provides a direct solution [S1, unofficial].
-   **Limitations:** Extremely slow for large images (images $> 30 \times 30$ become slow on typical laptops) [S1, unofficial]; highly sensitive to noise and discretization errors [S1, S2, unofficial].
-   **When to use:** Small-scale problems, educational demonstrations, or when noise levels are negligible and image size is very small [S1, S2, unofficial].
-   **When not to use:** Noisy data, where direct inversion fails to reconstruct phantom data with even small perturbations (e.g., 0.3% noise level) [S2, unofficial].

## Background
The method originates from the observation that the Radon transform in the discrete domain is a linear matrix multiplication [S1, unofficial]. The implementation uses the `nalgebra` crate for matrix inversion and the `image` crate for PNG I/O [S1, unofficial].

## Sources
[S1] simon-frankau/rediscovering-tomography, https://github.com/simon-frankau/rediscovering-tomography, fetched 2026-10-26 (unofficial)
[S2] Tomographic Reconstruction of Infrared Radiance from Axisymmetric Sprays in a Hot Environment Using Multi-Parameter Regularization, https://doi.org/10.21203/rs.3.rs-10907544/v1, fetched 2026-10-26 (unofficial)
