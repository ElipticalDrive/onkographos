# VoxGRAF

Also called: Sparse Voxel Grid GAN, VoxGRAF Sparse Voxel Grid Generation

## Overview
VoxGRAF is a 3D-aware Generative Adversarial Network that replaces the coordinate-based Multi-Layer Perceptron (MLP) scene representation with a sparse voxel grid generator [S1]. It solves the problem of slow rendering and viewpoint/content entanglement inherent in previous 3D-aware GANs by enabling fast, 3D-consistent image synthesis via a single forward pass [S1]. Unlike its siblings [FastNeRF](7183-fastnerf.md) and [C-NeRF](7275-c-nerf.md) which optimize MLPs for reconstruction, VoxGRAF generates the entire 3D scene in one pass, allowing efficient rendering from arbitrary viewpoints without the computational overhead of per-ray neural queries [S1].

## How it works
VoxGRAF generates a radiance field on a sparse voxel grid using a 3D Convolutional Neural Network (CNN) instead of a coordinate-based MLP [S1]. The scene is disentangled into a 3D foreground object and a 2D background [S1].

### Inputs and Outputs
*   **Inputs:**
    *   Latent code $z \in \mathbb{R}^M$, sampled from $\mathcal{N}(0, 1)$, representing the scene identity [S1].
    *   Camera pose $\xi$ (extrinsics), used to condition the generator [S1].
    *   Camera intrinsics $K$ [S1].
*   **Outputs:**
    *   Generated image $\hat{I}$ [S1].
    *   Implicitly, a sparse voxel grid containing color $c$ and density $\sigma$ [S1].

### Data Structures
**Sparse Voxel Grid:**
The foreground generator $G_{\theta_{fg}}$ outputs color values $c \in \mathbb{R}^{3 \times R_G \times R_G \times R_G}$ and densities $\sigma \in \mathbb{R}^{1 \times R_G \times R_G \times R_G}$ on a voxel grid of resolution $R_G$ [S1].
*   **Sparsity:** Voxels are pruned based on rendering visibility [S1]. A voxel is retained if its transmittance $T_i > \tau_T$ and density $\sigma_i > \tau_\sigma$ along the viewing ray [S1]. The pruning operator is defined as $\rho : V_r \mapsto V_{rp}$ where $V_{rp} = \{i \in V_r \mid (T_i > \tau_T) \land (\sigma_i > \tau_\sigma)\}$ [S1].
*   **Storage:** The implementation uses dense convolutions with zeroed pruned voxels to prioritize training speed over memory efficiency, though sparse convolutions are an alternative [S1].

### Numbered Steps
1.  **Foreground Generation:** The generator $G_{\theta_{fg}}$ takes $z$ and $\xi$ as input [S1]. It produces the color tensor $c$ and density tensor $\sigma$ on the sparse voxel grid of resolution $R_G$ [S1].
2.  **Background Generation:** A separate 2D GAN $G_{\theta_{bg}}$ generates the background image conditioned on $\xi$ [S1].
3.  **Ray Sampling:** For each pixel in the target image, a camera ray $\mathbf{r}$ is defined by $K$ and the pixel coordinates [S1]. $N$ sampling points $\mathbf{x}_i$ are distributed along the ray within the grid bounds [S1].
4.  **Interpolation:** For each sampling point $\mathbf{x}_i$, the color $\mathbf{c}_i$ and density $\sigma_i$ are retrieved by trilinearly interpolating the values stored at the nearest eight vertices of the voxel grid [S1].
5.  **Alpha Composition:** The transmittance $T_i$ and alpha $\alpha_i$ are computed for each sample [S1]. The final foreground color $\mathbf{c}_r$ and alpha mask $a_r$ for the ray are computed via volume rendering [S1]:
    $$
    \mathbf{c}_r = \sum_{i=1}^N T_i \alpha_i \mathbf{c}_i, \quad a_r = \sum_{i=1}^N T_i \alpha_i
    $$
    where:
    $$
    T_i = \prod_{j=1}^{i-1} (1 - \alpha_j), \quad \alpha_i = 1 - \exp(-\sigma_i \delta_i)
    $$
    and $\delta_i = \|\mathbf{x}_{i+1} - \mathbf{x}_i\|_2$ is the distance between neighboring sample points [S1].
6.  **Composition:** The foreground image (composed from all rays) is combined with the background image generated in Step 2 using alpha composition [S1].
7.  **Refinement (Optional):** The rendered image may be refined by a shallow 2D CNN with 2 hidden layers of dimension 16 and kernel size 3, operating on 3 channels at full resolution [S1].
8.  **Discrimination:** The discriminator $D_\phi$ compares the generated image $\hat{I}$ to the real image $I_{real}$, conditioned on the camera pose [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def voxgraf_forward(z, camera_pose, camera_intrinsics, grid_resolution, num_samples):
    """Generates an image from a latent code and camera pose using VoxGRAF."""
    # 1. Generate Foreground Voxel Grid [G]
    color_grid, density_grid = generate_foreground_grid(z, camera_pose)
    # 2. Generate Background Image [G]
    H, W = camera_intrinsics['height'], camera_intrinsics['width']
    background_image = generate_background_image(camera_pose, H, W)
    final_color = [[[0.0, 0.0, 0.0] for _ in range(W)] for _ in range(H)]
    final_alpha = [[0.0 for _ in range(W)] for _ in range(H)]

    for y in range(H):
        for x in range(W):
            # 3. Ray Sampling [G]
            ray_origin, ray_direction = get_ray_from_pixel(camera_intrinsics, camera_pose, x, y)
            points = sample_points_along_ray(ray_origin, ray_direction, num_samples)
            T = 1.0
            acc_color = [0.0, 0.0, 0.0]
            acc_alpha = 0.0
            for i in range(len(points)):
                # 4. Interpolation [G]
                c_i, sigma_i = trilinear_interpolate(color_grid, density_grid, points[i])
                # 5. Alpha Composition
                if i < len(points) - 1:
                    delta = math.sqrt(sum((points[i][k] - points[i+1][k])**2 for k in range(3)))
                else:
                    delta = 0.0
                alpha_i = 1.0 - math.exp(-sigma_i * delta)
                weight = T * alpha_i
                for k in range(3):
                    acc_color[k] += weight * c_i[k]
                acc_alpha += weight
                T *= (1.0 - alpha_i)
                if acc_alpha > 0.99:
                    break
            final_color[y][x] = acc_color
            final_alpha[y][x] = acc_alpha

    # 6. Composition
    generated_image = [[[0.0, 0.0, 0.0] for _ in range(W)] for _ in range(H)]
    for y in range(H):
        for x in range(W):
            alpha = final_alpha[y][x]
            for k in range(3):
                generated_image[y][x][k] = final_color[y][x][k] * alpha + background_image[y][x][k] * (1.0 - alpha)
    return generated_image

def voxgraf_train_step(real_images, z_samples, camera_poses, camera_intrinsics, optimizer_g, optimizer_d, lambda_r1):
    """Performs one training step for VoxGRAF."""
    # Generator Update
    optimizer_g.zero_grad()
    generated_images = [voxgraf_forward(z, pose, camera_intrinsics, 128, 48) for z, pose in zip(z_samples, camera_poses)]
    disc_output = discriminator(generated_images, camera_poses)
    # GAN Objective: E[f(-D(G))] where f(t) = -log(1+exp(-t))
    g_loss = sum(-math.log(1 + math.exp(-t)) for t in disc_output) / len(disc_output)
    reg_loss = compute_regularization(generated_images, real_images)
    total_g_loss = g_loss + reg_loss
    total_g_loss.backward()
    optimizer_g.step()

    # Discriminator Update
    optimizer_d.zero_grad()
    disc_real = discriminator(real_images, camera_poses)
    disc_fake = discriminator([img.detach() for img in generated_images], camera_poses)
    # GAN Objective: E[f(D(I))] - lambda * ||grad D(I)||^2
    loss_real = sum(-math.log(1 + math.exp(-t)) for t in disc_real) / len(disc_real)
    loss_fake = sum(-math.log(1 + math.exp(t)) for t in disc_fake) / len(disc_fake)
    r1_reg = compute_r1_regularization(discriminator, real_images, camera_poses)
    d_loss = loss_real + loss_fake - lambda_r1 * r1_reg
    d_loss.backward()
    optimizer_d.step()
    return total_g_loss, d_loss

# Standard graphics and GAN helpers [G]
def generate_foreground_grid(z, camera_pose):
    # Returns color_grid (R^3xRxRxR) and density_grid (R^1xRxRxR) [G]
    return [[[[[0.0]*3 for _ in range(32)] for _ in range(32)] for _ in range(32)] for _ in range(3)], \
           [[[[[0.0] for _ in range(32)] for _ in range(32)] for _ in range(32)] for _ in range(1)]

def generate_background_image(pose, H, W):
    # Returns a 2D image tensor of shape (H, W, 3) [G]
    return [[[[0.0]*3 for _ in range(W)] for _ in range(H)]]

def get_ray_from_pixel(K, pose, x, y):
    # Computes ray origin and direction from camera intrinsics and pose [G]
    return [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]

def sample_points_along_ray(origin, direction, num_samples):
    # Returns list of 3D points along the ray [G]
    return [[origin[k] + direction[k] * i for k in range(3)] for i in range(num_samples)]

def trilinear_interpolate(color_grid, density_grid, point):
    # Returns interpolated color (R^3) and density (R) at point [G]
    return [0.0, 0.0, 0.0], 0.0

def discriminator(images, poses):
    # Returns list of scalar outputs for each image [G]
    return [0.0] * len(images)

def compute_regularization(generated, real):
    # Returns regularization loss value [G]
    return 0.0

def compute_r1_regularization(D, images, poses):
    # Returns R1 regularization value [G]
    return 0.0
```

### Parameters
*   **$R_G$ (Grid Resolution):** Resolution of the sparse voxel grid. Typical values: 32, 64, or 128 [S1].
*   **$N$ (Sampling Points):** Number of sampling points along each camera ray. Typical value: 48 [S1].
*   **$\tau_T$ (Transmittance Threshold):** Threshold for pruning occluded voxels. Value not explicitly given [S1].
*   **$\tau_\sigma$ (Density Threshold):** Threshold for pruning empty voxels. Value not explicitly given [S1].
*   **$\tau$ (Depth Variance Loss Threshold):** Hyperparameter defining the thickness of the surface to avoid an empty foreground. Value not explicitly given [S1].
*   **$\lambda$ (R1 Regularization Strength):** Controls the strength of the R1-regularizer. Value not explicitly given [S1].
*   **Learning Rates:** Generator LR: 0.0025; Discriminator LR: 0.002 [S1].
*   **Batch Size:** 64 [S1].
*   **GAN Objective:** $V(\theta, \phi) = E_{z,\xi,\xi'} [f(-D_\phi(G_\theta(z, \xi, \xi', K), \xi'))] + E_I [f(D_\phi(I, \xi_I)) - \lambda \|\nabla D_\phi(I, \xi_I)\|^2]$ where $f(t) = -\log(1 + \exp(-t))$ [S1].

### Edge Cases and Pitfalls
*   **Empty Foreground:** Without the Depth Variance Loss ($L_{DV}$), the generator may produce an empty foreground [S1]. Thresholding the loss is important to avoid an empty foreground [S1].
*   **Pose Correlation Handling:** Pose conditioning alone is not always sufficient to account for strong correlations in the data, so a shallow 2D CNN refinement is optionally applied depending on the dataset [S1].
*   **Sparsity vs. Runtime:** Using sparse convolutions reduces memory consumption but increases runtime due to coordinate management overhead [S1].

## Operating characteristics
*   **Time Complexity:** Rendering time is dominated by the single forward pass of the generator [S1]. Once the scene is generated, rendering images takes milliseconds [S1]. For a 256x256 image with 48 samples per ray, this avoids ~3 million MLP queries required by coordinate-based methods [S1].
*   **Memory Complexity:** Sparsity is key to scaling [S1]. With $L_{DV}$, sparsity reaches 95%, reducing memory usage to 0.9 GB for $R_G=128$ [S1]. Without $L_{DV}$, sparsity is 74% and memory is 1.4 GB [S1].
*   **Performance:** On FFHQ ($R_G=128, R_I=128$), generation time is 198 ms and rendering time is 4 ms with $L_{DV}$ [S1]. Inference is two orders of magnitude faster than existing approaches that require another forward pass per view [S1].
*   **Strengths:** Fast, 3D-consistent image synthesis; single forward pass generation; high visual fidelity; scalable to high resolutions via sparsity [S1].
*   **Limitations:** Requires careful regularization to prevent empty foregrounds; pose conditioning alone may not suffice for all datasets (requiring refinement layers); sparse convolutions have higher runtime overhead [S1].

## Background
VoxGRAF was introduced as a 3D-aware GAN that investigates the utility of sparse voxel grid representations for fast and 3D-consistent generative modeling [S1]. It builds on the paradigm of 3D-aware GANs like GRAF but replaces the monolithic MLP with a 3D CNN operating on sparse voxel grids [S1]. The method combines sparse voxel grids with progressive growing, free space pruning, and appropriate regularization to overcome the cubic memory growth of dense voxel grids [S1]. It is used for generating photorealistic renderings of scenes at high resolution, disentangling foreground objects from backgrounds [S1].

## Sources
[S1] VoxGRAF: Fast 3D-Aware Image Synthesis with Sparse Voxel Grids, https://doi.org/10.52202/068431-2464, fetched 2026-10-26
