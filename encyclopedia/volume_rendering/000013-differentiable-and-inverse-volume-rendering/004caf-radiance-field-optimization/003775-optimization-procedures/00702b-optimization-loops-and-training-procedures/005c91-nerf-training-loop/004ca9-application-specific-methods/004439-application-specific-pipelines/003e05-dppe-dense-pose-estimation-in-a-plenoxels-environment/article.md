# DPPE (Dense Pose Estimation in a Plenoxels Environment)

Also called: DPPE-1%, DPPE-full, Render-Based Plenoxels Pose Estimation

## Overview
DPPE is a 6-DoF monocular RGB-only pose estimation procedure for Plenoxels environments that recovers the ground truth camera pose after a perturbation by minimizing errors in re-rendering using stochastic gradient descent and numerical gradient approximation [S1, unofficial]. Unlike analytical derivative methods tied to specific representations, DPPE uses a numerical approximation of the image gradient, making it generalizable to any scene representation where re-renderings are not prohibitively expensive [S1, unofficial]. It sets itself apart from siblings like iNeRF by leveraging the rapid rendering speed of Plenoxels to re-render the full image at each optimization step, rather than relying on subsampled rays [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A pre-trained Plenoxels grid, a ground truth image $I_{gt}$, a perturbed initial camera pose $\pi_c$ (derived from ground truth $\pi_{gt}$ and perturbation $\Delta\pi$), and optimization hyperparameters (learning rates, thresholds) [S1, unofficial].
*   **Outputs:** The optimized final camera pose $\pi_{final}$ [S1, unofficial].

**Data Structures:**
*   **Plenoxels Grid:** A 3D voxel grid storing Plenoptic volume elements. Default resolution is $[256]^3$ [S1, unofficial].
*   **Pose $\pi$:** A 6-DoF vector $[x, y, z, \omega_1, \omega_2, \omega_3]$ representing 3D translation and 3D orientation [S1, unofficial].
*   **Image $I$:** RGB image of dimensions $W \times H$ [S1, unofficial].

**Rendering Formulas:**
For a ray $r$ with origin $o_r$ and direction $d_r$, the rendered color $\hat{C}(r)$ is computed via volume rendering [S1, unofficial]:
$$ \hat{C}(r) = \sum_{i=1}^{N} T_i (1 - \exp(-\sigma_i \delta_i)) c_i $$
where:
*   $N$ is the number of samples along the ray [S1, unofficial].
*   $\sigma_i$ is the opacity of sample $i$ [S1, unofficial].
*   $\delta_i$ is the distance between sample $i$ and $i+1$ [S1, unofficial].
*   $c_i$ is the color of sample $i$ determined by trilinear interpolation of the 8 nearest voxels [S1, unofficial].
*   $T_i = \exp(-\sum_{j=1}^{i-1} \sigma_j \delta_j)$ is the transmittance to sample $i$ [S1, unofficial].

Ray parameters are derived from the camera pose $\pi = [\pi_R | \pi_t]$ and pixel coordinates $(u, v)$ [S1, unofficial]:
$$ o_r = \pi_t $$
$$ d_r = \pi_R \begin{bmatrix} \frac{u - W/2}{f} \\ \frac{-v - H/2}{f} \\ -1 \end{bmatrix} $$
where $f$ is the focal length [S1, unofficial].

**Algorithm Steps:**
The optimization minimizes the photometric error between the rendered image $\hat{I}$ and ground truth $I_{gt}$ [S1, unofficial]:
$$ \pi_{final} = \min_{\pi_i} \sum_{p} || \hat{I}(p, \pi_i) - I_{gt}(p) ||_2^2 $$

The iterative process uses central differencing to approximate the image gradient with respect to the pose [S1, unofficial].

1.  **Initialize:** Set current pose $\pi_c = \pi_{gt} + \Delta\pi$, where $\Delta\pi$ is the perturbation vector [S1, unofficial].
2.  **Loop:** While the squared L2 norm of the difference $||\hat{I}_{\pi_c} - I_{gt}||_2^2 > \epsilon$ AND the number of epochs is less than the maximum allowed epochs:
    a.  **Render Current:** Cast rays $r$ from current pose $\pi_c$ and render image $\hat{I}_{\pi_c}(r)$ using the Plenoxels volume renderer [S1, unofficial].
    b.  **Compute Photometric Error:** Calculate $\Delta I(r) \leftarrow \hat{I}_{\pi_c}(r) - I_{gt}(r)$ [S1, unofficial].
    c.  **Gradient Approximation:** For each of the 6 camera degrees of freedom $i \in [x, y, z, \omega_1, \omega_2, \omega_3]$:
        i.  Perturb the pose by $+1$ step to get $\pi_{i+1}$ and render $\hat{I}_{\pi_c}(R(i+1))$.
        ii. Perturb the pose by $-1$ step to get $\pi_{i-1}$ and render $\hat{I}_{\pi_c}(R(i-1))$.
        iii. Compute the gradient component $J_i(r)$ using central differencing:
        $$ J_i(r) \leftarrow \frac{\hat{I}_{\pi_c}(R(i+1)) - \hat{I}_{\pi_c}(R(i-1))}{2} $$
        *Note:* For translation, the step size is 1 voxel. For rotation, the step size is 0.001 radians [S1, unofficial].
    d.  **Pose Update:** Update the pose using Stochastic Gradient Descent (SGD):
    $$ \pi_c \leftarrow \pi_c + \alpha (J(r) \cdot \Delta I(r)) $$
    where $J(r)$ is the steepest descent image (concatenated gradient components) and $\alpha$ is the learning rate [S1, unofficial].
    e.  **Alternation Strategy:** The optimization alternates between a single rotation step (updating 3 DoF) and a single translation step (updating 3 DoF) per epoch [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dppe_pose_estimation(plenoxels_grid, I_gt, pi_gt, delta_pi,
                         max_epochs=1000, epsilon=2000,
                         alpha_trans_init=4.0, alpha_rot_init=5.0):
    pi_c = pi_gt + delta_pi
    epoch = 0
    while epoch < max_epochs:
        I_curr = render_plenoxels(plenoxels_grid, pi_c)
        delta_I = [I_curr[p] - I_gt[p] for p in range(len(I_gt))]
        error_norm = sum(d**2 for d in delta_I)
        if error_norm <= epsilon:
            break

        is_rotation_step = (epoch % 2 == 0)
        if is_rotation_step:
            dof_indices = [3, 4, 5]
            step_size = 0.001
            alpha = alpha_rot_init
        else:
            dof_indices = [0, 1, 2]
            step_size = 1.0
            alpha = alpha_trans_init

        gradient = [0.0] * 6
        for i in dof_indices:
            pi_plus = pi_c.copy()
            pi_plus[i] += step_size
            I_plus = render_plenoxels(plenoxels_grid, pi_plus)

            pi_minus = pi_c.copy()
            pi_minus[i] -= step_size
            I_minus = render_plenoxels(plenoxels_grid, pi_minus)

            grad_component = [(I_plus[p] - I_minus[p]) / 2.0 * delta_I[p] for p in range(len(I_gt))]
            gradient[i] = sum(grad_component)

        pi_c = [pi_c[i] + alpha * gradient[i] for i in range(6)]

        if (epoch + 1) % 100 == 0:
            alpha_trans_init *= 0.75
            alpha_rot_init *= 0.75
        epoch += 1
    return pi_c

def render_plenoxels(grid, pi, W=800, H=800, f=500.0, N=128, step=0.05):
    pi_t = pi[0:3]
    pi_R = pose_to_rotation_matrix(pi[3:6])
    image = []
    for v in range(H):
        for u in range(W):
            o_r = pi_t
            dx = (u - W/2) / f
            dy = (-v - H/2) / f
            dz = -1.0
            d_r = [
                pi_R[0][0]*dx + pi_R[0][1]*dy + pi_R[0][2]*dz,
                pi_R[1][0]*dx + pi_R[1][1]*dy + pi_R[1][2]*dz,
                pi_R[2][0]*dx + pi_R[2][1]*dy + pi_R[2][2]*dz
            ]
            norm = math.sqrt(d_r[0]**2 + d_r[1]**2 + d_r[2]**2)
            d_r = [d/norm for d in d_r]

            T = 1.0
            color = [0.0, 0.0, 0.0]
            for k in range(N):
                pos = [o_r[j] + k * step * d_r[j] for j in range(3)]
                sigma = grid.sample_opacity(pos)
                c = grid.sample_color(pos)
                delta = step
                T_i = T
                alpha_k = 1.0 - math.exp(-sigma * delta)
                color = [color[j] + T_i * alpha_k * c[j] for j in range(3)]
                T = T * math.exp(-sigma * delta)
            image.append(color)
    return image

def pose_to_rotation_matrix(angles):
    # Standard axis-angle to 3x3 rotation matrix conversion [G]
    # Returns pi_R as a list of 3 lists
    pass

def trilinear_interpolate(grid, pos):
    # Standard trilinear interpolation of 8 nearest voxels [G]
    pass
```

**Parameters:**
*   **$\epsilon$ (Convergence Threshold):** Set to 2000 for full image usage; set to 0 for 1% image usage [S1, unofficial].
*   **$\alpha$ (Learning Rate):** Translation $\alpha$ initialized at 4, decayed by 25% every 100 epochs. Rotation $\alpha$ initialized at 5, decayed by 25% every 100 epochs [S1, unofficial].
*   **Max Epochs:** 1000 [S1, unofficial].
*   **Step Sizes:** Translation: 1 voxel (variable size depending on grid resolution). Rotation: 0.001 radians [S1, unofficial].
*   **Grid Resolution:** Typically $[256]^3$ for default configurations [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Local Minima:** The method may get stuck in local minima, particularly in scenes with grid patterns (e.g., Materials), depending on pose initialization [S1, unofficial].
*   **Uniform Texture:** Uniform texture regions (e.g., water, bun) cause the algorithm to struggle because DPPE relies on image gradients [S1, unofficial].
*   **Coarse Gradient Approximation:** If the pose error becomes smaller than the resampling step size, the gradient approximation becomes too coarse to capture information, limiting convergence to small errors [S1, unofficial].
*   **Translation Step Variability:** The translation step size (1 voxel) changes magnitude based on the Plenoxels grid resolution [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The method requires rendering the full image (or subsampled pixels) for each DoF perturbation. Since rendering must be performed for $\pm 1$ DoF for every 2 epochs (alternating rotation and translation), the cost per epoch is proportional to the number of DoFs (6) times the rendering cost [S1, unofficial].
*   **Memory Complexity:** Depends on the Plenoxels grid resolution [S1, unofficial].
*   **Measured Performance:**
    *   **DPPE-full (100% pixels):** Average runtime 73.1 seconds. Average Rotation Error 2.82°, Translation Error 0.20 units [S1, unofficial].
    *   **DPPE-1% (1% pixels):** Average runtime 11.0 seconds. Average Rotation Error 2.97°, Translation Error 0.20 units [S1, unofficial].
    *   **DPPE-50% (50% pixels):** Average runtime 45.4 seconds. Average Rotation Error 2.94°, Translation Error 0.19 units [S1, unofficial].
    *   **Grid Resolution Impact:** Increasing resolution from $[256]^3$ to $[512]^3$ increases runtime from 73.1s to 77.8s, with Average Rotation Error 2.85° and Translation Error 0.18 units [S1, unofficial].
    *   **Per-Scene Baseline:** On the Chair scene, DPPE-full achieved Average Rotation Error 2.36° and Translation Error 0.17 units. Across 8 synthetic scenes, DPPE-full achieved Average Rotation Error 2.95° and Translation Error 0.21 units [S1, unofficial].
*   **Scaling:** Rendering speed allows more than 6 image renders in the time it takes a single NeRF render, enabling full-image re-rendering at each step [S1, unofficial].
*   **Strengths:** Rapid initial convergence towards the goal; graceful failure (stuck in local minimum vs. diverging); generalizable to any scene representation with fast rendering; effective with only 1% of image pixels [S1, unofficial].
*   **Limitations:** Struggles with uniform textures; limited convergence precision due to fixed step size; sensitive to initialization in scenes with local minima [S1, unofficial].
*   **When to use:** When a pre-trained Plenoxels (or similar fast-rendering) scene representation is available, and monocular RGB pose estimation is required with a need for rapid convergence [S1, unofficial].
*   **When not to use:** When the scene has large uniform texture regions, or when extremely high precision is required beyond the limit imposed by the fixed gradient step size [S1, unofficial].

## Background
DPPE was introduced by Christopher Kolios, Yeganeh Bahoo, and Sajad Saeedi in March 2024 [S1, unofficial]. It builds on the Plenoxels technique, which uses Plenoptic volume elements for fast, fully-differentiable radiance field rendering without neural network components [S1, unofficial]. The method adapts classical template-matching approaches by using numerical central differencing to approximate image gradients, leveraging the speed of Plenoxels to avoid the ray-subsampling limitations of earlier NeRF-based pose estimation methods like iNeRF [S1, unofficial]. It is used for pose estimation on synthetic scenes including Chair, Lego, Materials, Ship, and Hotdog [S1, unofficial].

## Sources
[S1] DPPE: Dense Pose Estimation in a Plenoxels Environment using Gradient Approximation, https://doi.org/10.48550/arxiv.2403.10773, fetched 2026-10-26 (unofficial)
