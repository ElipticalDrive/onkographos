# Radon Transform

Also called: Projection intégrale continue, Sinogram Generation, Transformée de Radon

## Overview
The Radon transform is a linear, translation-invariant mathematical operation that projects a 2D spatial function $f(x,y)$ onto line integrals along a direction $\theta$, forming the theoretical foundation for tomographic data acquisition [S1, unofficial][S2, unofficial]. It models the forward acquisition process by transforming a continuous 2D function into a 1D projection $R_\theta(\rho)$ for a specific angle $\theta$ and radial distance $\rho$ [S6, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 2D spatial function $f(x,y)$ representing the attenuation coefficient or contrast of an object [S2, unofficial][S6, unofficial]. In discrete implementations, it operates on a 2D image [S6, unofficial].
*   **Output:** A sinogram, which is a collection of 1D projection profiles $R_\theta(\rho)$ for a set of angles $\theta$ [S7, unofficial]. The sinogram is typically represented as a 2D array where one axis corresponds to the detector position (radial coordinate $\rho$ or $t$) and the other to the projection angle $\theta$ [S3, unofficial][S4, unofficial].

**Data Structures:**
*   **Continuous Domain:** The function $f: \mathbb{R}^2 \to \mathbb{R}$ is defined over Cartesian coordinates $(x,y)$ [S2, unofficial].
*   **Discrete Domain:** The image is represented as a grid of pixels with intensity values $I(i,j)$ [S6, unofficial].
*   **Sinogram:** A tensor or array of shape `(num_detectors, num_angles)` or `(num_angles, num_detectors)` depending on implementation conventions [S3, unofficial][S4, unofficial].

**Mathematical Formulation:**
The continuous Radon transform is defined as the line integral of $f(x,y)$ along a straight line $L$ [S2, unofficial]. The line $L$ is parameterized by the angle $\theta$ (with the x-axis) and the perpendicular distance $\rho$ from the origin [S6, unofficial].

The integral is expressed using the Dirac delta function $\delta(\cdot)$ [S6, unofficial]:
$$ R_\theta(\rho) = \int_{-\infty}^{\infty} \int_{-\infty}^{\infty} f(x,y) \delta(\rho - x \cos \theta - y \sin \theta) \, dx \, dy $$
where $\theta \in [0, \pi]$ and $\rho \in \mathbb{R}$ [S6, unofficial].

Alternatively, using a rotated coordinate system $(t, s)$ where $t$ is the coordinate along the projection direction (detector position) and $s$ is the integration variable along the ray [S2, unofficial]:
$$ t = x \cos \theta + y \sin \theta $$
$$ s = -x \sin \theta + y \cos \theta $$
The projection is the integral along $s$ for a fixed $t$:
$$ R_\theta(t) = \int_{-\infty}^{\infty} f(x(t,s), y(t,s)) \, ds $$
where $x = t \cos \theta - s \sin \theta$ and $y = t \sin \theta + s \cos \theta$ [S2, unofficial].

For 3D volumes, the transform is often applied slice-by-slice [S5, unofficial]. For a slice at $y=y_s$, the projection $p_{\phi_0}(x_D, y_s)$ is computed by integrating along the parameter $v$ perpendicular to the detector position $x_D$ [S5, unofficial]:
$$ p_{\phi_0}(x_D, y_s) = \int dv \, f(x_D \cos \phi_0 - v \sin \phi_0, y_s, x_D \sin \phi_0 + v \cos \phi_0) $$
where $\phi_0$ is the rotation angle along the y-axis [S5, unofficial].

**Discrete Implementation Steps:**
1.  **Preprocessing:** Convert the input image to a floating-point format. If `preserve_range` is False, scale values according to standard conventions (e.g., uint8 to [0,1]) [S4, unofficial].
2.  **Angle Generation:** Define an array of projection angles $\theta$. A common default is `torch.arange(180)` or `np.linspace(0, 180, num_angles, endpoint=False)` [S3, unofficial][S4, unofficial][S7, unofficial].
3.  **Coordinate Transformation/Grid Generation:** For each angle $\theta$, construct a 2x3 affine transformation matrix representing the rotation and translation required to map image coordinates to the detector axis [S4, unofficial].
4.  **Sampling:**
    *   *Affine Grid Method:* Generate a sampling grid using `F.affine_grid` based on the rotation matrix and image size [S4, unofficial]. Sample the image values at these grid coordinates using `F.grid_sample` with `align_corners=False` [S4, unofficial].
    *   *Rotation Method:* Rotate the input image by $\theta$ using interpolation (e.g., `scipy.ndimage.rotate` or `skimage.transform.rotate`) [S3, unofficial].
5.  **Integration (Summation):**
    *   *Affine Grid Method:* The sampled values directly yield the projection profile for the current angle [S4, unofficial].
    *   *Rotation Method:* Sum the pixel values along the vertical axis (axis 0) of the rotated image to obtain the 1D projection profile [S3, unofficial].
6.  **Scaling:** Multiply each projection profile by the detector spacing `dr` (the difference between consecutive detector positions) to approximate the integral [S3, unofficial].
7.  **Sinogram Assembly:** Accumulate the projection profiles for all angles. Transpose the resulting array if necessary to match the convention `(detectors, angles)` [S7, unofficial].
8.  **Circle Padding (Optional):** If the `circle` flag is True, pad the sinogram dimensions to square by assuming the image is zero outside the inscribed circle. The sinogram width becomes `min(image.shape[-2:])` [S4, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def radon_transform(image: torch.Tensor, theta: torch.Tensor = None, circle: bool = False) -> torch.Tensor:
    """
    Computes the Radon transform (sinogram) of a batch of images.
    
    Args:
        image: Input batch of multi-channel images (torch.Tensor) of shape (N, C, H, W).
        theta: Projection angles in degrees (torch.Tensor). Default is arange(180).
        circle: If True, assumes image is zero outside inscribed circle.
        
    Returns:
        radon_image: Batch of multi-channel sinograms.
    """
    # 1. Preprocessing
    image = image.float()
    N, C, H, W = image.shape
    device = image.device
    
    # 2. Angle Generation
    if theta is None:
        theta = torch.arange(180, dtype=torch.float32, device=device)
    num_angles = theta.shape[0]
    
    # 3. Detector positions and spacing
    num_detectors = H
    rs = torch.linspace(-1.0, 1.0, num_detectors, device=device)
    dr = rs[1] - rs[0] if num_detectors > 1 else 1.0
    
    # 4. Circle Padding (Optional)
    if circle:
        y, x = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing='ij')
        center = torch.tensor([H // 2, W // 2], device=device)
        dist_sq = (x - center[1])**2 + (y - center[0])**2
        radius_sq = (min(H, W) // 2)**2
        mask = (dist_sq <= radius_sq).float().unsqueeze(0).unsqueeze(0)
        image = image * mask
        
    # 5. Initialize Sinogram
    radon_image = torch.zeros((N, C, num_detectors, num_angles), device=device, dtype=image.dtype)
    
    # 6. Loop over angles
    for i, angle_deg in enumerate(theta):
        angle_rad = angle_deg * torch.pi / 180.0
        cos_a = torch.cos(angle_rad)
        sin_a = torch.sin(angle_rad)
        
        # Construct 2x3 affine transformation matrix for rotation
        rot_matrix = torch.tensor([
            [cos_a, -sin_a, 0.0],
            [sin_a, cos_a, 0.0]
        ], dtype=torch.float32, device=device).unsqueeze(0)
        
        # Generate sampling grid
        grid = F.affine_grid(rot_matrix, (N, C, H, W))
        
        # Sample image values at rotated coordinates using bilinear interpolation
        rotated_image = F.grid_sample(image, grid, align_corners=False, padding_mode='zeros')
        
        # Sum along the vertical axis (height, dim=2) to get projection profile
        projection = rotated_image.sum(dim=2)
        
        # Scale by detector spacing
        projection = projection * dr
        
        # Accumulate into sinogram
        radon_image[:, :, :, i] = projection
        
    return radon_image
```

**Parameters:**
*   `theta`: Projection angles in degrees. Typically `np.linspace(0.0, 180.0, max(image.shape), endpoint=False)` to provide approximately as many projections as pixels across the object [S7, unofficial]. Default in some libraries is `torch.arange(180)` [S4, unofficial].
*   `circle`: Boolean flag. If True, assumes the image is zero outside the inscribed circle, handling boundary effects [S4, unofficial].
*   `preserve_range`: Boolean flag. If True, preserves original value range; otherwise converts input (e.g., uint8 to [0,1]) [S4, unofficial].
*   `dr`: Detector spacing. Calculated as the difference between consecutive detector positions `rs` [S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Boundary Effects:** Pixels near the edge of the image contribute to fewer projections or require interpolation. Using `align_corners=False` and zero-padding in `grid_sample` handles this but may introduce artifacts [S4, unofficial].
*   **Aliasing:** If the number of angles is too low relative to the image resolution, reconstruction quality degrades. The number of angles should be at least equal to the image width/height [S7, unofficial].
*   **Precision:** Floating-point precision is critical for the integration step. Using `float32` or `float64` is recommended [S4, unofficial].

## Subtopics

### [Filtered Back-Projection (FBP)](11308-filtered-back-projection-fbp.md)
Filtered Back-Projection (FBP) is the most widely used direct, analytic method for reconstructing a 2D image or 3D volume from its Radon transform (sinogram). It solves the tomographic inverse problem by compensating for the inherent low-pass blurring of simple back-projection through high-pass frequency-domain filtering of the projection data. Unlike iterative solvers that model noise statistics or system geometry, FBP provides a closed-form reconstruction based on the [Fourier Slice Theorem](14376-fourier-slice-theorem.md), trading noise robustness for deterministic speed.

### Single quadrant Radon transform
A tomographic reconstruction technique that utilizes Radon projections taken at an angle, exploiting a redundancy of four by using projections from only one quadrant to reduce computational overheads [S8, unofficial]. It computes individual back-projections in two parts separately: 1) considering them as real and imaginary parts of a complex number, and 2) considering the average of the individual back-projections [S8, unofficial]. Using projections at an angle without the quadrature approach yields very poor tomographic reconstruction results, despite not introducing redundancy [S8, unofficial]. The quadrature Radon transform yields better results numerically and/or visually compared to the conventional Radon transform [S8, unofficial].

### Differentiable Radon Transform for Analysis-by-Synthesis
A differentiable 3D Radon transform used to project LAC (Linear Attenuation Coefficient) volumes into sinogram space, synthesizing CT measurements [S9]. This allows backpropagation of gradients through the projection operation to update the INR (Implicit Neural Representation) and motion field parameters [S9]. The optimization updates INR weights ($\phi$) and motion field coefficients ($C$) via gradient descent (ADAM optimizer, learning rate 0.001) to minimize the loss function [S9]. The loss function is:
$$ \min_{\phi, C} \lambda_1 \| R_{\theta(t)}(\sigma(x, y, z, t)) - R_{\theta(t)}(GT) \|_1 + \lambda_2 TV(C) $$
where $t \in [0, 1]$. The first term is L1 loss between synthesized and ground truth sinograms; the second term is Total Variation (TV) regularization on the motion coefficients [S9]. The TV Regularization Weight $\lambda_2$ is typically set to 0.001 [S9]. Higher values create smoother warp fields but may underfit complex motion; low values allow complex motion but are prone to noise [S9].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Not given in the sources. [G]
*   **Measured Performance:** Not given in the sources. [G]
*   **Strengths:** Differentiable in deep learning frameworks [S9].
*   **Limitations:** Not given in the sources. [G]
*   **When to use:** Not given in the sources. [G]
*   **When not to use:** Not given in the sources. [G]

## Background
The Radon transform was introduced by Austrian mathematician Johann Radon in 1917 [S2, unofficial] (some sources cite 1919 [S6, unofficial]). It provided the foundational link between projections and pixel values in tomographic reconstruction, demonstrating that a function could be reconstructed from its line integrals [S2, unofficial][S6, unofficial]. This theoretical result laid the groundwork for computed tomography (CT) decades later [S1, unofficial].

## Sources
[S1] Reconstruction Tomographique Mojette, https://theses.hal.science/tel-00426920v1, fetched 2026-10-26 (unofficial)
[S2] Élaboration d'une méthode tomographique de reconstruction 3D en vélocimétrie par image de particules basée sur les processus ponctuels marqués, https://hal.science/tel-01292656v3, fetched 2026-10-26 (unofficial)
[S3] guibo-tech/Tomographic-Reconstruction, https://github.com/guibo-tech/Tomographic-Reconstruction, fetched 2026-10-26 (unofficial)
[S4] tomluetjen/torchskradon, https://github.com/tomluetjen/torchskradon, fetched 2026-10-27 (unofficial)
[S5] The Theory of Diffraction Tomography, https://doi.org/10.48550/arxiv.1507.00466, fetched 2026-10-29 (unofficial)
[S6] Précision et qualité en reconstruction tomographique : algorithmes et applications, https://doi.org/10.70675/d2bc4875z6a5az46afz9289z2fe16b3a43f3, fetched 2026-10-30 (unofficial)
[S7] plot_radon_transform.rst.txt, https://scikit-image.org/docs/stable/_sources/auto_examples/transform/plot_radon_transform.rst.txt, fetched 2026-10-30 (unofficial)
[S8] Quadrature Radon Transform for Smoother Tomographic Reconstruction, https://core.ac.uk/download/234644432.pdf, fetched 2026-10-27 (unofficial)
[S9] Dynamic CT Reconstruction from Limited Views with Implicit Neural Representations and Parametric Motion Fields, https://doi.org/10.1109/iccv48922.2021.00226, fetched 2026-10-26
