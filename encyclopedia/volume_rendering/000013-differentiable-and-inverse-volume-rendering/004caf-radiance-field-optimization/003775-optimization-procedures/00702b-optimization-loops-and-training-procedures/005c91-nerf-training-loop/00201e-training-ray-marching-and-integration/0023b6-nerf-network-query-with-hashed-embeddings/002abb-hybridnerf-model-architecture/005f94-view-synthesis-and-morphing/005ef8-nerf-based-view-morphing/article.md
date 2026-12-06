# NeRF-based View Morphing

Also called: VM-NeRF

## Overview
NeRF-based View Morphing (VM-NeRF) synthesizes intermediate training views from sparse input camera pairs using geometric constraints and disparity-based warping [S1]. It addresses the challenge of sparse training data in Neural Radiance Fields by generating photometrically consistent intermediate views, improving reconstruction quality over semantic-based augmentation methods like DietNeRF [S1].

## How it works
VM-NeRF generates a set of morphed views $M = \{M_{(k,k'),\alpha}\}$ from a pair of input views $k$ and $k'$ with a mixing parameter $\alpha$ [S1]. The process consists of rectification, disparity computation, image morphing, and coalescence, followed by integration into the training loop [S1].

### Inputs and Outputs
*   **Inputs:** Two input views $k$ and $k'$, each consisting of an image $I$, a predicted depth map $D$, and a camera pose $P$ (containing rotation $R$ and translation $t$) [S1]. Camera intrinsics include focal lengths $f_k, f_{k'}$ and principal points $o_k, o_{k'}$ [S1].
*   **Outputs:** A set of morphed images $\hat{I}_{k,\alpha}$ and $\hat{I}_{k',\alpha}$ which are fused into a single new training view [S1].

### Data Structures
*   **Camera Pose:** $P = [R, t]$, where $R$ is a $3 \times 3$ rotation matrix and $t$ is a $3 \times 1$ translation vector [S1].
*   **Rectification Matrix:** $\tilde{R} = [a_x, a_y, a_z]$, a $3 \times 3$ rotation matrix representing the common coplanar image plane [S1].
*   **Disparity Map:** $E$, a 2D array of the same spatial dimensions as the input image, storing disparity values [S1].
*   **Baseline Direction:** $\tilde{\beta}_k$, a 3D vector [S1].

### Parameters
*   $\gamma$: Threshold for discarding camera pairs. Pairs with distance $> \gamma$ are discarded to prevent morphing across invisible regions [S1]. Typical value: 6 [S1].
*   $\sigma$: Standard deviation for the Gaussian distribution sampling $\alpha$ [S1]. Chosen such that $3\sigma$ reaches the optic center positions [S1]. Typical value: 0.2 [S1].
*   $M$: Number of new views regenerated every $\eta$ iterations for each valid camera pair [S1]. Typical value: 1 [S1].
*   $\eta$: Interval in training iterations after warm-up to regenerate VM-NeRF views [S1]. Typical value: 5 [S1].
*   $\lambda$: Number of iterations NeRF warms up on known views before synthesizing VM-NeRF views [S1]. Typical value: 500 [S1].

### Steps

1.  **Rectification:** Rotate known camera poses $P_k$ and $P_{k'}$ around their optical centers until their image planes become coplanar [S1].
    *   Compute the common image plane rotation matrix $\tilde{R} = [a_x, a_y, a_z]$ using a stereo rectification algorithm [S1].
    *   Apply $\tilde{R}$ to the original images $\{I_k, I_{k'}\}$ and depth maps $\{D_k, D_{k'}\}$ to generate rectified images $\{\tilde{I}_k, \tilde{I}_{k'}\}$ and rectified depth maps $\{\tilde{D}_k, \tilde{D}_{k'}\}$ [S1].
    *   *Pitfall:* Conventional rectification assumes horizontal alignment [S1]. If the angle between $a_z$ and the z-component of the original view poses $P_k, P_{k'}$ is greater than $45^\circ$, rotate the warping matrices and poses by $90^\circ$ or $180^\circ$ to mitigate rectification error [S1].

2.  **Disparity Computation:** Compute disparity maps $E_k$ and $E_{k'}$ as functions of the rectified estimated depths [S1].
    *   Compute the baseline direction $\tilde{\beta}_k$:
        $$ \tilde{\beta}_k = a_z \times ((o_k - o_{k'}) \times a_z) $$
        where $\times$ denotes the cross product [S1].
    *   Compute disparity maps:
        $$ E_k = \frac{f_k}{\tilde{D}_k} \frac{1}{\|\tilde{\beta}_k\|} $$
        $$ E_{k'} = \frac{f_{k'}}{\tilde{D}_{k'}} \frac{1}{\|\tilde{\beta}_k\|} $$
        where $f_k, f_{k'}$ are focal lengths and $\tilde{D}_k, \tilde{D}_{k'}$ are rectified depths [S1].

3.  **Pixel Correspondences:** Determine the pixel correspondences $q_k(\tilde{I}_k)$ using the disparity maps and baseline direction [S1].
    *   Compute correspondences:
        $$ q_k(\tilde{I}_k) = \tilde{I}_k + \frac{\tilde{\beta}_k}{\|\tilde{\beta}_k\|^2} (1 \odot E_k) $$
        where $1$ is a matrix of ones matching $E_k$'s dimensions, $\odot$ indicates the Hadamard product, and the operation yields a displacement field [S1].
    *   Perform the same operation for $k'$ to get $q_{k'}(\tilde{I}_{k'})$ [S1].

4.  **Image Morphing:** Compute the position of each pixel on the morphed camera using warp functions parameterized by $\alpha$ to obtain $\hat{I}_{k,\alpha}$ and $\hat{I}_{k',\alpha}$ [S1].

5.  **Coalescence:** Fuse pixels from the two views $k$ and $k'$ that fall in the same position [S1].
    *   Concatenate the coordinates and pixel values from both warped views.
    *   For pixels occupying the same position, preserve only the pixel value of the point nearest to the camera.
    *   Use the rectified depth maps $\{\tilde{D}_k, \tilde{D}_{k'}\}$ to determine the distance of the points [S1].

6.  **View Sampling:** Randomly sample new views for training [S1].
    *   Sample $\alpha$ from a Gaussian distribution centered halfway through the camera pair: $\alpha \sim \mathcal{N}(0.5, \sigma)$ with $0 \le \alpha \le 1$ [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from scipy.ndimage import map_coordinates

def compute_baseline_direction(a_z, o_k, o_k_prime):
    """Computes the baseline direction beta_tilde_k."""
    o_k_3d = np.array([o_k[0], o_k[1], 0.0])
    o_k_prime_3d = np.array([o_k_prime[0], o_k_prime[1], 0.0])
    diff = o_k_3d - o_k_prime_3d
    return np.cross(a_z, np.cross(diff, a_z))

def compute_disparity(f, D_tilde, beta_tilde_k):
    """Computes disparity map E."""
    norm_beta = np.linalg.norm(beta_tilde_k)
    if norm_beta < 1e-8:
        return np.zeros_like(D_tilde)
    return (f / D_tilde) * (1.0 / norm_beta)

def compute_displacement_field(beta_tilde_k, E):
    """Computes the pixel displacement field q_k - I_tilde."""
    norm_beta_sq = np.dot(beta_tilde_k, beta_tilde_k)
    if norm_beta_sq < 1e-8:
        return np.zeros_like(E)
    ones_matrix = np.ones_like(E)
    displacement = (beta_tilde_k / norm_beta_sq) * (ones_matrix * E)
    return displacement

def warp_image(I_tilde, displacement):
    """Warps an image using the computed displacement field."""
    H, W = I_tilde.shape[:2]
    y, x = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    disp_x = displacement[..., 0]
    disp_y = displacement[..., 1]
    new_x = x + disp_x
    new_y = y + disp_y
    coords = np.stack([new_y, new_x], axis=0)
    coords[0] = np.clip(coords[0], 0, H - 1)
    coords[1] = np.clip(coords[1], 0, W - 1)
    return map_coordinates(I_tilde, coords, order=1, mode='nearest')

def coalesce(I1, I2, D1, D2):
    """Fuses two warped views, keeping the nearest pixel to the camera."""
    flat_I1 = I1.reshape(-1, I1.shape[-1])
    flat_I2 = I2.reshape(-1, I2.shape[-1])
    flat_D1 = D1.flatten()
    flat_D2 = D2.flatten()
    mask = flat_D1 <= flat_D2
    result = np.where(mask[:, None], flat_I1, flat_I2)
    return result.reshape(I1.shape)

def vm_nerf_morph(I_k, D_k, P_k, I_k_prime, D_k_prime, P_k_prime, 
                  f_k, f_k_prime, o_k, o_k_prime):
    """Executes one VM-NeRF morphing step."""
    # 1. Rectification
    R_tilde = stereo_rectification(P_k, P_k_prime)
    a_z = R_tilde[:, 2]
    I_tilde_k = apply_rotation(I_k, R_tilde)
    D_tilde_k = apply_rotation(D_k, R_tilde)
    I_tilde_k_prime = apply_rotation(I_k_prime, R_tilde)
    D_tilde_k_prime = apply_rotation(D_k_prime, R_tilde)
    
    # 2. Disparity
    beta_tilde_k = compute_baseline_direction(a_z, o_k, o_k_prime)
    E_k = compute_disparity(f_k, D_tilde_k, beta_tilde_k)
    E_k_prime = compute_disparity(f_k_prime, D_tilde_k_prime, beta_tilde_k)
    
    # 3. Correspondences & 4. Image Morphing
    disp_k = compute_displacement_field(beta_tilde_k, E_k)
    disp_k_prime = compute_displacement_field(beta_tilde_k, E_k_prime)
    I_hat_k = warp_image(I_tilde_k, disp_k)
    I_hat_k_prime = warp_image(I_tilde_k_prime, disp_k_prime)
    
    # 5. Coalescence
    return coalesce(I_hat_k, I_hat_k_prime, D_tilde_k, D_tilde_k_prime)

def stereo_rectification(P_k, P_k_prime):
    """Computes coplanar rotation matrix R_tilde = [ax, ay, az]."""
    # Standard stereo rectification aligns optical axes horizontally.
    # Returns a 3x3 rotation matrix.
    pass

def apply_rotation(image, R):
    """Applies rotation R to image coordinates."""
    # Standard coordinate transformation for rectification.
    pass
```

### Edge Cases and Pitfalls
*   **Rectification Error:** If the angle between $a_z$ and the z-component of the original view poses is $> 45^\circ$, rotate warping matrices and poses by $90^\circ$ or $180^\circ$ [S1].
*   **Singular Configurations:** Discard camera pairs where the optical center of one camera is within the field of view of another, as these violate geometric constraints [S1].
*   **Distance Threshold:** Discard camera pairs with distance $> \gamma$ (Typical: 6) to avoid morphing across invisible regions [S1].
*   **Noisy Depth:** The depth NeRF renders at early iterations is noisy [S1]. A warm-up period of $\lambda$ iterations (Typical: 500) is required before synthesizing VM-NeRF views [S1].

## Operating characteristics
*   **Time Complexity:** The method adds overhead to the training loop for rectification, warping, and coalescence [S1]. New views are regenerated every $\eta$ iterations (Typical: 5) [S1].
*   **Memory Complexity:** Requires storing rectified images, depth maps, and disparity maps for the camera pairs [S1].
*   **Performance:** On the 8-view DietNeRF setup, VM-NeRF achieved a PSNR of 24.14 compared to DietNeRF's 23.59 [S1]. On the 4-view setup, VM-NeRF improved PSNR by +1.02 on average compared to the baseline [S1].
*   **Strengths:** Interpolates original photometric information without losing detail through low-dimensional encoding, unlike CLIP-based methods [S1].
*   **Limitations:** Relies on accurate depth estimation; noisy depth in early training requires warm-up [S1].

## Background
VM-NeRF was introduced by Matteo Bortolon, Alessio Del Bue, and Fabio Poiesi in the paper "VM-NeRF: Tackling Sparsity in NeRF with View Morphing" [S1]. It adapts the classical view morphing technique to a learning-based NeRF pipeline to address sparse training data [S1].

## Sources
[S1] VM-NeRF: Tackling Sparsity in NeRF with View Morphing, https://doi.org/10.1007/978-3-031-43153-1_6, fetched 2026-10-26
