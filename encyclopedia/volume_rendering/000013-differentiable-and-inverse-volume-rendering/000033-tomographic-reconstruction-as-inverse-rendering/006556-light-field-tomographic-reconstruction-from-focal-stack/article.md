# Light Field Tomographic Reconstruction from Focal Stack

Also called: Epipolar Image Reconstruction, Masked Back-projection, Partial light field tomographic reconstruction, Partial light field tomographic reconstruction from a focal stack

## Overview
This method reconstructs a 2D epipolar image (a slice of the 4D light field) from a focal stack, which is a set of 2D images of the same scene captured at different focus distances by a fixed camera [S1, unofficial]. It treats each photograph as a 1D projection of the light field and uses tomographic back-projection restricted to in-focus regions to recover the 2D structure [S1, unofficial]. Unlike spectral averaging approaches that operate in the frequency domain, this method operates in the spatial domain by back-projecting focused regions [S1, unofficial]. Unlike plenoptic cameras that trade spatial for angular resolution, this method preserves the full native resolution of the conventional 2D camera [S1, unofficial].

## How it works
**Inputs:** A focal stack $\{I_k\}_{k=1}^K$ consisting of $K$ images captured by a fixed camera at different focus distances, and camera calibration parameters (focal length $f_0$ and reference distance $D_{ref}$) [S1, unofficial].
**Outputs:** A reconstructed epipolar image $LF(x, y, u, 0)$, representing the light field subset sufficient for refocusing and perspective shifts [S1, unofficial].

**Data Structures:**
1.  **Focal Stack:** Array of $K$ images $I_k$ of size $W \times H$ [S1, unofficial].
2.  **Focus Map:** A dense label map $l$ of size $W \times H$, where $l(x,y) \in \{1, \dots, K\}$ indicates the index of the image $I_k$ in which pixel $(x,y)$ is in focus [S1, unofficial].
3.  **Depth Map:** A dense map $D$ of size $W \times H$, where $D(x,y)$ is the physical distance to the object at pixel $(x,y)$ [S1, unofficial].
4.  **Masks:** A set of $K$ binary masks $M_k$ of size $W \times H$, where $M_k(x,y) = 1$ if pixel $(x,y)$ is in-focus in image $I_k$, and $0$ otherwise [S1, unofficial].
5.  **Epipolar Image:** A 2D array representing the reconstructed epipolar plane, initialized to empty or background [S1, unofficial].

**Steps:**

1.  **Compute Sharpness Scores:** For each image $I_k$ in the focal stack, compute a sharpness score layer $F_k(x,y)$ by summing weighted unit step functions of the image intensity gradient magnitude against increasing thresholds [S1, unofficial].
    $$
    F_k(x,y) = \sum_{m=1}^{M} \alpha_m u(|\nabla I_k(x,y)| - m\delta_k)
    $$
    where $u(\cdot)$ is the unit step function, $\nabla I_k(x,y)$ is the image intensity gradient, $\delta_k$ is the gradient threshold for image $I_k$ (selected automatically by a standard edge detection algorithm), and $\alpha_m$ are weighting coefficients [S1, unofficial].

2.  **Estimate Focus Map:** Compute the focus map $l$ by minimizing the objective function $E(l)$ using a graph cut algorithm [S1, unofficial]. The objective function is:
    $$
    E(l) = \sum_{X} D(X, l_X) + \sum_{X \sim X'} S(l_X, l_{X'})
    $$
    where $X=(x,y)$ denotes a pixel, $X \sim X'$ denotes neighboring pixels, $D(X, l_X)$ is the data term, and $S(l_X, l_{X'})$ is the smoothness term [S1, unofficial].
    
    The data cost $D$ is determined by the sharpness scores:
    $$
    D(X, l_X) = \sum_{m=1}^{M} \alpha_m \left( 1 - F_{l_X}(x,y) \right)
    $$
    [S1, unofficial].
    
    The smoothness cost $S$ is:
    $$
    S(l_X, l_{X'}) = 
    \begin{cases} 
    0 & \text{if } l_X = l_{X'} \\
    0.5 + \log(|l_X - l_{X'}|) & \text{if } l_X \neq l_{X'}
    \end{cases}
    $$
    This logarithmic cost avoids over-penalizing depth discontinuities [S1, unofficial]. The result $l_X$ gives the index of the focal stack image where pixel $X$ is in focus [S1, unofficial].

3.  **Convert to Depth Map:** Convert the focus map $l$ into a depth map $D$ using pre-calibrated camera parameters and image capture metadata [S1, unofficial]. The precision of the depth map is limited to the discrete number of focal stack images, but it is dense due to the graph cut diffusion [S1, unofficial].

4.  **Derive Masks:** For each image $I_k$, determine the in-focus regions [S1, unofficial]. Create a mask $M_k$ such that $M_k(x,y) = 1$ if $l(x,y) = k$, and $0$ otherwise [S1, unofficial]. These masks prevent out-of-focus parts of the images from being back-projected, except for the background which is back-projected entirely [S1, unofficial].

5.  **Calculate Back-projection Angles:** For each pixel $(x,y)$ in the epipolar image, estimate the back-projection angle $\theta$ based on the depth value $D(x,y)$ of the corresponding pixel in the scene [S1, unofficial]. The angle is calculated as:
    $$
    \theta = \arctan \left( \frac{1/D_{ref} - 1/D}{1/f_0 - 1/D_{ref}} \right)
    $$
    where $D$ is the distance to the focused object, $D_{ref}$ is the distance to the reference object (chosen at the reference focal distance, corresponding to vertical lines in the epipolar image), and $f_0$ is the focal length of the lens [S1, unofficial].

6.  **Masked Back-projection:** Reconstruct the epipolar image $LF(x, y, u, 0)$ by back-projecting the focal stack projections [S1, unofficial].
    *   **Background:** Back-project background pixels entirely from each image in the focal stack using the determined angles [S1, unofficial].
    *   **Foreground/Objects:** For non-background regions, back-project only the in-focus parts of the projections (where $M_k(x,y)=1$) [S1, unofficial].
    *   **Ordering:** Process the back-projection from the second farthest depth to the foreground (decreasing depth order) [S1, unofficial].
    *   **Overwriting:** Overwrite the reconstructed epipolar image pixels during back-projection instead of summing them. This ensures that closer objects occlude distant ones, consistent with physical reality [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from scipy.ndimage import sobel

def reconstruct_light_field(focal_stack, camera_params, alpha_m, delta_k, M):
    """
    Reconstructs an epipolar image from a focal stack using masked back-projection.
    
    Args:
        focal_stack: List of K images I_k.
        camera_params: Dictionary containing 'f0' (focal length) and 'D_ref' (reference distance).
        alpha_m: Array of weighting coefficients for thresholds.
        delta_k: Gradient threshold for images.
        M: Number of thresholds.
        
    Returns:
        epipolar_image: The reconstructed 2D epipolar image.
    """
    K = len(focal_stack)
    H, W = focal_stack[0].shape
    
    # Step 1: Compute Sharpness Scores
    sharpness_scores = []
    for k in range(K):
        I_k = focal_stack[k]
        grad_x = sobel(I_k, axis=1)
        grad_y = sobel(I_k, axis=0)
        grad_mag = np.sqrt(grad_x**2 + grad_y**2)
        
        F_k = np.zeros_like(I_k, dtype=float)
        for m in range(1, M + 1):
            threshold = m * delta_k
            F_k += alpha_m[m - 1] * (grad_mag > threshold).astype(float)
        sharpness_scores.append(F_k)
        
    # Step 2: Estimate Focus Map
    # Minimize E(l) using standard graph cut optimization [G]
    l = np.zeros((H, W), dtype=int) 
    
    # Step 3: Convert Focus Map to Depth Map
    # Convert focus indices to physical depths using camera calibration metadata [S1, unofficial]
    depth_map = np.zeros((H, W), dtype=float)
    
    # Step 4: Derive Masks
    masks = []
    for k in range(K):
        mask = (l == k).astype(float)
        masks.append(mask)
        
    # Step 5 & 6: Masked Back-projection
    epipolar_image = np.zeros((H, W))
    
    # Back-project background entirely from all images [S1, unofficial]
    # (Assuming background mask is provided or derived from depth_map == infinity)
    
    unique_depths = np.unique(depth_map)
    sorted_depths = np.sort(unique_depths)[::-1]
    
    for d in sorted_depths:
        depth_mask = (depth_map == d)
        
        for k in range(K):
            in_focus_mask = masks[k]
            pixels_to_project = in_focus_mask * depth_mask
            
            if np.any(pixels_to_project):
                theta = calculate_angle(d, camera_params['f0'], camera_params['D_ref'])
                tan_theta = np.tan(theta)
                
                ys, xs = np.where(pixels_to_project > 0)
                us = xs * tan_theta 
                
                for y, x, u in zip(ys, xs, us):
                    u_idx = int(round(u))
                    if 0 <= u_idx < epipolar_image.shape[1]:
                        epipolar_image[y, u_idx] = focal_stack[k][y, x]
                        
    return epipolar_image

def calculate_angle(D, f0, D_ref):
    """
    Calculate back-projection angle theta.
    """
    return np.arctan((1/D_ref - 1/D) / (1/f0 - 1/D_ref))
```

**Edge Cases and Pitfalls:**
*   **Texture-poor regions:** Gradient-based focus detection fails in low-texture areas [S1, unofficial]. The graph cut diffusion is essential to propagate focus information from high-texture regions [S1, unofficial].
*   **Occlusion:** Traditional back-projection sums projections, which fails with limited projections and occlusion [S1, unofficial]. Overwriting in decreasing depth order correctly handles occlusion [S1, unofficial].
*   **Depth Precision:** The depth map is discrete, limited by the number of focal stack images [S1, unofficial]. This limits the precision of the back-projection angles [S1, unofficial].
*   **Background:** The background is typically at infinity or a fixed far distance [S1, unofficial]. It must be back-projected entirely from all images to ensure completeness, as it may not be "in focus" in the same way foreground objects are, or may be in focus across all images [S1, unofficial].

## Subtopics

### [3D Backpropagation (Uniaxially Rotated Samples)](24144-3d-backpropagation-uniaxially-rotated-samples.md)
3D Backpropagation is a reconstruction algorithm for uniaxially rotated samples in diffraction tomography that inverts the scattering model by integrating measured scattered field data over projection angles and detector Fourier coordinates. It solves for the object function $f(\mathbf{r})$ by leveraging the Fourier Diffraction Theorem, which maps recorded data positions to a semi-sphere in Fourier space, thereby avoiding interpolation in Fourier space through a specific coordinate change. Unlike standard filtered backprojection, this method incorporates a phase factor dependent on the optical distance from the center of the object, derived from the Born or Rytov approximations, to account for wave propagation effects. It is the three-dimensional extension of the 2D Backpropagation algorithm, differing by using a 2D Fourier transform of scattered waves and integrating over $dk_{Dx}dk_{Dy}$ instead of $dk_{Dx}$.

## Operating characteristics
*   **Time Complexity:** Dominated by the graph cut optimization for the focus map and the back-projection loop [S1, unofficial]. Graph cut complexity depends on the number of pixels and labels [G]. Back-projection is $O(K \cdot W \cdot H)$ if implemented efficiently with rasterization [G].
*   **Memory Complexity:** $O(K \cdot W \cdot H)$ to store the focal stack, focus map, depth map, and masks [G].
*   **Performance:** Achieves high angular resolution for perspective shifts by exploiting a large interval of focus distances [S1, unofficial]. A small number of projections is sufficient for satisfactory reconstructions [S1, unofficial].
*   **Strengths:** Preserves full native resolution of the 2D camera; does not require specially devised cameras (like plenoptic cameras); robust to variations in capturing conditions compared to spectral methods [S1, unofficial].
*   **Limitations:** Requires a fixed camera position; depth map precision is limited by the number of focal stack images; relies on accurate focus detection and camera calibration [S1, unofficial].
*   **When to use:** When high-resolution light field rendering (refocusing, perspective shifts) is needed from a conventional camera setup [S1, unofficial].
*   **When not to use:** When the camera cannot be fixed, or when continuous focus sweeping is not possible [S1, unofficial].

## Background
The method was proposed in "Partial light field tomographic reconstruction from a fixed-camera focal stack" [S1, unofficial]. It addresses the problem of reconstructing a 4D light field from a focal stack, treating photographs as 2D projections of the light field [S1, unofficial]. It differs from spectral averaging approaches [11] and plenoptic camera methods [S1, unofficial]. It is used for rendering perspective shifts, extended depth of field photographs, and click-and-refocus features [S1, unofficial].

## Sources
[S1] Partial light field tomographic reconstruction from a fixed-camera focal stack, https://arxiv.org/abs/1503.01903v1, fetched 2026-10-26 (unofficial)
