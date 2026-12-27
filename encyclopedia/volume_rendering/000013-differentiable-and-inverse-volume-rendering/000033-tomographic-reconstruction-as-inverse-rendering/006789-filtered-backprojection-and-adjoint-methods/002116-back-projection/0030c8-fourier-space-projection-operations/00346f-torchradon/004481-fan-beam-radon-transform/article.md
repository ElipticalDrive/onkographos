# Fan-Beam Radon Transform

Also called: Fan Beam, Fan Beam Geometry (2D), Fan-beam projection, Géométrie en éventail, RadonFanbeam

## Overview
The Fan-Beam Radon Transform computes projections for a geometry where X-rays originate from a single fixed point source and are captured by a linear detector array [S1, unofficial]. This configuration eliminates the linear source-detector translation required in parallel geometries, enabling faster angular-only scanning [S1, unofficial]. Unlike the [Radon Transform](11306-radon-transform.md) which assumes parallel rays, this method models the divergent ray paths inherent to fan-beam acquisition [S1, unofficial]. It allows for direct reconstruction or rebinning to parallel geometry [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A 2D image $f(x,y)$ of size $N \times N$ [S2, unofficial].
- **Output:** A sinogram representing the line integrals of the image along the fan-beam rays [S2, unofficial].

**Data Structures:**
The implementation uses 2D arrays for the image and sinogram, where the sinogram dimensions correspond to the number of sampling angles and detector bins [S2, unofficial].

**Numbered Steps:**
1. Place a single point source at a fixed position relative to a linear detector array [S1, unofficial].
2. Acquire projections by rotating the source-detector assembly angularly, skipping the linear translation step required in parallel geometries [S1, unofficial].
3. For each angle $\beta$, compute the line integrals through the image along divergent rays originating from the source and passing through each detector bin [S1, unofficial].
4. Distribute the sinogram values back into the image space along the corresponding ray paths for backward projection [S2, unofficial].

**Formulas:**
For regular spatial sampling, reconstruction in polar coordinates $(r, \phi)$ follows [S1, unofficial]:

$$
f(r, \phi) = \frac{1}{2} \int_0^{2\pi} \int_{-S_m}^{S_m} R_\beta(s) h\left(r \cos\left(\beta + \tan^{-1}\frac{s}{D}\right) - \phi\right) \frac{D^3}{D^2 + s^2} \frac{1}{(D + \sqrt{D^2 + s^2})^{3/2}} \, ds \, d\beta
$$

Where:
- $R_\beta(s)$ is the fan-beam projection at angle $\beta$ and curvilinear coordinate $s$ [S1, unofficial].
- $h$ is the inverse Fourier transform of the ramp filter [S1, unofficial].
- $D$ is the distance from the source to the origin [S1, unofficial].
- $s$ is the curvilinear coordinate on the projection line, with the origin at the bin corresponding to the line integral passing through the origin [S1, unofficial].
- $S_m$ is the maximum coordinate value on the projection line [S1, unofficial].
- $\beta$ is the angle the source $S$ makes with the reference y-axis [S1, unofficial].

**Parameters:**
- `angles`: Array of sampling angles $\beta$, equally spaced in $[0, 2\pi)$ [S2, unofficial].
- `source_distance` ($D$): Distance from the X-ray source to the center of the object. Default is 512 [S2, unofficial].
- `det_distance`: Distance from the detector to the center of the object. Default equals `source_distance` [S2, unofficial].
- `det_count`: Number of detector pixels [S2, unofficial].
- `det_spacing`: Distance between detector pixels [S2, unofficial].

**Edge Cases and Pitfalls:**
- The sampling of the equivalent parallel projection in rebinning methods is not uniform, requiring interpolation [S1, unofficial].
- Precision and boundary conditions require careful handling when rays exit the image domain or when detector spacing does not align with the image grid [G].

**Pseudocode:**
The following Python-like pseudocode demonstrates the forward and backward projection logic without external library dependencies.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def fan_beam_forward_projection(image, angles, source_distance, det_count, det_spacing):
    """Compute fan-beam sinogram from a 2D image."""
    N = len(image)
    num_angles = len(angles)
    sinogram = [[0.0] * det_count for _ in range(num_angles)]
    for i, beta in enumerate(angles):
        sx = source_distance * math.cos(beta)
        sy = source_distance * math.sin(beta)
        for j in range(det_count):
            det_offset = (j - det_count // 2) * det_spacing
            dx = -math.sin(beta) * det_offset
            dy = math.cos(beta) * det_offset
            det_x = sx + dx
            det_y = sy + dy
            ray_dir_x = det_x - sx
            ray_dir_y = det_y - sy
            ray_len = math.sqrt(ray_dir_x**2 + ray_dir_y**2)
            if ray_len == 0:
                continue
            norm_x = ray_dir_x / ray_len
            norm_y = ray_dir_y / ray_len
            integral = 0.0
            num_samples = 2 * N
            step = (2.0 * source_distance) / num_samples
            for k in range(num_samples):
                t = k * step
                px = sx + t * norm_x
                py = sy + t * norm_y
                val = bilinear_sample(image, px, py)
                integral += val
            sinogram[i][j] = integral * step
    return sinogram

def fan_beam_backward_projection(sinogram, angles, source_distance, det_count, det_spacing, image_shape):
    """Distribute sinogram values back into image space."""
    H, W = image_shape
    image = [[0.0] * W for _ in range(H)]
    for i, beta in enumerate(angles):
        sx = source_distance * math.cos(beta)
        sy = source_distance * math.sin(beta)
        for j in range(det_count):
            det_offset = (j - det_count // 2) * det_spacing
            dx = -math.sin(beta) * det_offset
            dy = math.cos(beta) * det_offset
            det_x = sx + dx
            det_y = sy + dy
            ray_dir_x = det_x - sx
            ray_dir_y = det_y - sy
            ray_len = math.sqrt(ray_dir_x**2 + ray_dir_y**2)
            if ray_len == 0:
                continue
            norm_x = ray_dir_x / ray_len
            norm_y = ray_dir_y / ray_len
            value = sinogram[i][j]
            num_samples = 2 * source_distance
            step = (2.0 * source_distance) / num_samples
            for k in range(num_samples):
                t = k * step
                px = sx + t * norm_x
                py = sy + t * norm_y
                ix, iy = int(px), int(py)
                if 0 <= ix < W and 0 <= iy < H:
                    image[iy][ix] += value
    return image

def bilinear_sample(image, x, y):
    """Standard bilinear interpolation implementation [G]."""
    H, W = len(image), len(image[0])
    x0, y0 = int(math.floor(x)), int(math.floor(y))
    x1, y1 = min(x0 + 1, W - 1), min(y0 + 1, H - 1)
    x0, y0 = max(0, x0), max(0, y0)
    dx, dy = x - x0, y - y0
    top = image[y0][x0] * (1 - dx) + image[y0][x1] * dx
    bottom = image[y1][x0] * (1 - dx) + image[y1][x1] * dx
    return top * (1 - dy) + bottom * dy
```

## Subtopics

### [2D Fan-beam Reconstruction](22883-2d-fan-beam-reconstruction.md)
2D Fan-beam Reconstruction is an analytic algorithm for reconstructing a 2D density field from projection data acquired with a diverging X-ray beam. It solves the inverse problem for fan-beam geometry by mapping the diverging ray paths to equivalent parallel-beam line integrals via a geometric Jacobian, then applying standard filtered backprojection. It differs from parallel-beam FBP by explicitly accounting for the source-to-detector divergence and the resulting non-uniform sampling density in the projection space [G].

### Fan-beam to Parallel-beam Rebinning
A preprocessing step that converts fan-beam projection data into parallel-beam geometry to allow the use of standard parallel-beam reconstruction algorithms (like FBP) [S1, unofficial]. It involves resampling the fan-beam rays onto a uniform parallel grid [S1, unofficial].

**Steps:**
1. For each fan-beam angle index $m$ and ray index $n$, calculate the equivalent parallel-beam angle $\theta$ and curvilinear coordinate $t$ using the source-to-origin distance $D_{SO}$ and the ray index $n$ with angular step $\alpha$ [S1, unofficial].
2. For each fixed parallel view index $v$ (where $0 \le v \le V-1$), interpolate the irregularly spaced values to estimate the uniformly spaced parallel projection values $P_v^\Gamma(uh)$, where $h$ is the detector spacing [S1, unofficial].

**Formulas:**
The equivalent parallel coordinate $t$ is given by [S1, unofficial]:
$$
t = D \sin \gamma
$$
where $D$ is the source-to-origin distance and $\gamma$ is the fan angle [S1, unofficial].

For uniform angular sampling with step $\alpha$, where $\beta = m\alpha$ and $\gamma = n\alpha$, the relationship is [S1, unofficial]:
$$
R_{m\alpha}(n\alpha) = P_{(m+n)\alpha}(D \sin n\alpha)
$$

**Pitfalls:**
The sampling of the equivalent parallel projection $\sin n\alpha$ is not uniform, requiring interpolation to use standard parallel algorithms [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
Not given in the sources.

**Measured Performance:**
On a $512 \times 512$ Shepp-Logan phantom with 512 sampling angles equally spaced in $[0, 2\pi)$, source distance 512, and detector distance 512:
- Relative error of forward projection compared to Astra Toolbox: $8.34 \cdot 10^{-4}$ [S2, unofficial].
- Relative error of backprojection compared to Astra Toolbox: $4.84 \cdot 10^{-5}$ [S2, unofficial].

**Strengths and Limitations:**
- **Strengths:** Significantly speeds up data acquisition by eliminating the linear translation step required in parallel geometries, keeping only angular rotation [S1, unofficial].
- **Limitations:** Reconstruction is more complex than parallel geometry due to the divergent rays and non-uniform sampling in rebinning approaches [S1, unofficial].

**When to Use:**
Use when acquiring data from a system with a point source and linear detector array (e.g., 3rd or 4th generation scanners) where speed of acquisition is prioritized over the simplicity of parallel geometry [S1, unofficial].

## Background
The fan-beam geometry, also known as *géométrie en éventail*, was developed to improve the speed of tomographic data acquisition [S1, unofficial]. Unlike parallel geometry, which requires the source-detector pair to translate linearly across the object before rotating, fan-beam geometry allows for angular-only scanning [S1, unofficial]. This corresponds to the 3rd and 4th generations of CT scanners [S1, unofficial]. The method is implemented in libraries such as TorchRadon for differentiable rendering and reconstruction [S2, unofficial].

## Sources
[S1] Reconstruction Tomographique Mojette, https://theses.hal.science/tel-00426920v1, fetched 2026-10-26 (unofficial)
[S2] TorchRadon: Fast Differentiable Routines for Computed Tomography, https://doi.org/10.48550/arxiv.2009.14788, fetched 2026-10-26 (unofficial)
