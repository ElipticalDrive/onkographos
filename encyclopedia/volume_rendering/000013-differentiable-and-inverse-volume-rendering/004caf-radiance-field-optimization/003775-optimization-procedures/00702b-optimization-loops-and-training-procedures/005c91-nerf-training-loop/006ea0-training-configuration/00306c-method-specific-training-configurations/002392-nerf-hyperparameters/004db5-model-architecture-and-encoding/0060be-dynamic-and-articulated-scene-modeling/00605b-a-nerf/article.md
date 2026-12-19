# A-NeRF
Also called: Articulated Neural Radiance Fields

## Overview
A-NeRF is a method for learning actor-specific volumetric neural body models from monocular footage in a self-supervised manner [S1, unofficial][S2, unofficial]. It solves the ill-posed inverse problem of reconstructing 3D human shape, appearance, and pose from 2D images by combining a dynamic NeRF volume with explicit controllability of an articulated human skeleton embedding [S1, unofficial][S2, unofficial]. Unlike explicit surface models that deform via forward kinematics, A-NeRF uses implicit networks and resolves the ambiguity of mapping 3D world coordinates to body parts by overparameterizing with one spatial latent embedding per bone [S2, unofficial]. This approach enables joint refinement of pose and radiance field without ground truth labels for appearance, pose, or 3D shape [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A sequence of $N$ images $[I_k]_{k=1}^N$ from one or several videos of the same person [S2, unofficial]. Initial estimates of camera intrinsics, bone lengths, and skeleton pose $\hat{\theta}_k$ are obtained from an off-the-shelf estimator (e.g., SPIN) [S2, unofficial].
*   **Outputs:** A neural body model $C_\phi$ parameterized by $\phi$ (volumetric shape and color) and time-varying skeleton poses $\theta_k$ [S2, unofficial]. The model renders images $C_\phi(\theta_k)$ via ray-marching [S2, unofficial].

**Data Structures:**
*   **Skeleton Representation:** The skeleton encodes connectivity and static bone lengths via a rest pose of 3D joint locations $\tilde{a}_m$ for $m=1..24$, with the root at 0, connected via $B$ bones [S2, unofficial]. Dynamics are modeled with per-frame skeleton poses $\theta_k = [\tilde{\theta}_{k,0}, \dots, \tilde{\theta}_{k,24}]$, including the relative rotation of 24 joints $\tilde{\theta}_{k,m}$ to their parents and the global position $\tilde{\theta}_{k,0}$ [S2, unofficial].
*   **Network Architecture:** Follows the original NeRF architecture with an additional appearance code [S2, unofficial].
    *   **Inputs:** Position $q$, view direction $d$, appearance code, and "Rel. Ray." encoding [S2, unofficial].
    *   **Intermediate Features:** 10 layers of size 256, followed by a layer of size 128 [S2, unofficial].
    *   **Outputs:** Density $\sigma \in \mathbb{R}$ and color $c \in \mathbb{R}^3$ [S2, unofficial].
    *   **Activations:** ReLU for intermediate layers, sigmoid for output, no activation for specific connections [S2, unofficial].
    *   **Integration:** The appearance code and Rel. Ray. encoding are fed into the network in the second last fully-connected layer so that these representations do not affect human body geometry [S2, unofficial].

**Positional Encoding:**
The Positional Encoding (PE) $\Gamma$ maps input scene point $q$ and view direction $d$ to a higher dimensional space [S2, unofficial].
*   Frequencies for input ($L_{input}$): 7 [S2, unofficial].
*   Frequencies for view ($L_{view}$): 4 [S2, unofficial].

**Skeleton-Relative Encoding:**
To overcome the ill-posed inverse operation where a single 3D query location cannot uniquely be associated with a body part, A-NeRF defines spatial latent variables relative to the pose of body parts [S2, unofficial]. A single 3D query location maps to an overcomplete reparametrization represented relative to each skeleton bone [S2, unofficial]. The full model uses the "Rel. Ray." encoding, which computes the angle between the ray direction and the vector from the query point to each joint [S2, unofficial].

**Rendering:**
The implicitly described scene is rendered via classical ray-marching [S2, unofficial].
*   **Sampling:** Coarse-to-fine importance sampling strategy [S2, unofficial].
*   **Samples:** Coarse samples: 64; Fine samples: 16 [S2, unofficial].
*   **Silhouette Restriction:** Samples are restricted to be within a coarse human silhouette estimated with [10] unless the background is monochrome [S2, unofficial].

**Training Objective:**
The method minimizes the following loss function [S2, unofficial]:
$$ L_{SV}(\theta, \phi) = \sum_k \|C_\phi(\theta_k) - I_k\|_1 + \lambda_\theta \sum_k d(\theta_k - \hat{\theta}_k) + \lambda_t \sum_k \left\|\frac{\partial^2 \theta_k}{\partial t^2}\right\|^2 $$
Where:
*   **Data term:** $\sum_k \|C_\phi(\theta_k) - I_k\|_1$ measures the L1 distance between generated images and input images [S2, unofficial].
*   **Pose regularizer:** $\lambda_\theta \sum_k d(\theta_k - \hat{\theta}_k)$ encourages the solution to stay close to the initial pose estimate $\hat{\theta}_k$ [S2, unofficial].
*   **Smoothness prior:** $\lambda_t \sum_k \|\frac{\partial^2 \theta_k}{\partial t^2}\|^2$ penalizes acceleration between poses of consecutive frames [S2, unofficial].
*   **Function $d(x)$:** $d(x) = \min(\|x\|_2 - \epsilon, 0)$ where $\epsilon = 0.01$ [S2, unofficial].

**Parameters:**
*   $\lambda_t$: Hyperparameter balancing the smoothness prior term [S2, unofficial].
*   $\lambda_\theta$: Hyperparameter balancing the pose regularizer term [S2, unofficial].
*   $\epsilon$: Tolerance for small shifts in the pose regularizer, value 0.01 [S2, unofficial].
*   Cutoff distance $t$: 500mm, with exponential decay over 250k iterations [S2, unofficial].
*   Cutoff temperature $\tau$: Starts at -20, decays exponentially to -200 over 500k iterations [S2, unofficial].
*   Learning rate for $\phi$: Starts at 5e-4, decays exponentially over 200k iterations [S2, unofficial].
*   Learning rate for $\phi$ (finetune): 2e-4 decaying to 5e-5 [S2, unofficial].
*   Gradient accumulation steps $G$: 20 for Mixamo, 50 for Human 3.6M, 10 for MonoPerfCap [S2, unofficial].

**Algorithm:**
1.  **Initialization:** Initialize camera intrinsics, bone lengths $a_m$, and pose $\theta_k$ using SPIN [26] for every frame $k$ [S2, unofficial].
2.  **Joint Optimization:** Optimize poses $\theta_k$ and neural parameters $\phi$ (shape/appearance) for 500k iterations on objective $L_{SV}$ [S2, unofficial].
3.  **Finetuning:** Stop optimizing pose and continue training $\phi$ with only the data term for additional 200k iterations [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def positional_encoding(x, num_frequencies):
    scales = np.array([2.0 ** (i * np.pi) for i in range(num_frequencies)])
    return np.concatenate([np.sin(scales * x), np.cos(scales * x)], axis=-1)

class MLP:
    def __init__(self, layer_sizes):
        self.weights = [np.random.randn(layer_sizes[i], layer_sizes[i+1]) for i in range(len(layer_sizes)-1)]
        self.biases = [np.zeros(layer_sizes[i+1]) for i in range(len(layer_sizes)-1)]
    def forward(self, x):
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            x = x @ W + b
            if i < len(self.weights) - 1:
                x = np.maximum(0, x)
            else:
                x = 1.0 / (1.0 + np.exp(-x))
        return x

def compute_skeleton_relative_encoding(query_points, poses, bone_rest_positions):
    rel_dists, rel_dirs = [], []
    for m in range(24):
        vec = query_points - bone_rest_positions[m]
        dist = np.linalg.norm(vec, axis=-1, keepdims=True)
        rel_dists.append(dist)
        rel_dirs.append(vec / (dist + 1e-8))
    return np.concatenate(rel_dists, axis=-1), np.concatenate(rel_dirs, axis=-1)

def ray_march(ray, sigma, color):
    alphas = 1.0 - np.exp(-sigma * ray.step_size)
    Ts = np.cumprod(1.0 - alphas, axis=0)
    Ts = np.concatenate([np.ones_like(Ts[:1]), Ts[:-1]], axis=0)
    weights = alphas * Ts
    return np.sum(weights[..., np.newaxis] * color, axis=0)

def compute_gradients(loss, phi, theta):
    # Standard automatic differentiation step
    return phi.backward(loss), theta.backward(loss)

def train_aneRF(images, initial_poses, camera_intrinsics, bone_lengths):
    phi = MLP([256]*10 + [128] + [4])
    theta = initial_poses.copy()
    theta_hat = estimate_pose_off_the_shelf(images)
    coarse_silhouette = estimate_coarse_silhouette(images)

    L_input, L_view = 7, 4
    N_batch = 3072
    G = 50
    lambda_theta, lambda_t = 2.0, 0.05
    epsilon = 0.01
    lr_phi_start, lr_phi_finetune_start = 5e-4, 2e-4
    lr_phi_finetune_end = 5e-5

    for iteration in range(700000):
        lr_phi = lr_phi_start * np.exp(-iteration / 200000)
        if iteration >= 500000:
            progress = (iteration - 500000) / 200000.0
            lr_phi = lr_phi_finetune_start * (1 - progress) + lr_phi_finetune_end * progress

        grad_phi_accum = np.zeros_like(phi.weights)
        grad_theta_accum = np.zeros_like(theta)

        for _ in range(G):
            rays = sample_rays(images, N_batch, coarse_silhouette)
            rendered_images = []
            for ray in rays:
                t_samples = np.linspace(ray.near, ray.far, 80)
                q_samples = ray.origin + ray.direction * t_samples[:, np.newaxis]
                d_samples = ray.direction
                rel_dist, rel_dir = compute_skeleton_relative_encoding(q_samples, theta, bone_lengths)
                q_enc = positional_encoding(q_samples, L_input)
                d_enc = positional_encoding(d_samples, L_view)
                features = np.concatenate([q_enc, d_enc, rel_dist, rel_dir], axis=-1)
                sigma, color = phi.forward(features)[:, :1], phi.forward(features)[:, 1:]
                img_color = ray_march(ray, sigma, color)
                rendered_images.append(img_color)

            data_loss = np.mean([np.sum(np.abs(r - i)) for r, i in zip(rendered_images, images)])
            pose_loss = 0.0
            smoothness_loss = 0.0
            if iteration < 500000:
                for k in range(len(theta)):
                    diff = theta[k] - theta_hat[k]
                    pose_loss += max(np.linalg.norm(diff) - epsilon, 0.0)
                for k in range(1, len(theta)-1):
                    acc = theta[k+1] - 2*theta[k] + theta[k-1]
                    smoothness_loss += np.sum(acc**2)
            total_loss = data_loss + lambda_theta * pose_loss + lambda_t * smoothness_loss
            g_phi, g_theta = compute_gradients(total_loss, phi, theta)
            grad_phi_accum += g_phi
            grad_theta_accum += g_theta

        if iteration < 500000:
            theta -= lr_phi * grad_theta_accum / G
        phi.weights = [w - lr_phi * g / G for w, g in zip(phi.weights, grad_phi_accum)]
        phi.biases = [b - lr_phi * g / G for b, g in zip(phi.biases, grad_phi_accum[10:])]
    return phi, theta
```

## Subtopics

### Animatable Neural Radiance Fields (ANRF)
A skeleton-driven approach for human model reconstruction from multi-view videos [S1, unofficial]. It maintains a canonical space and estimates two-way correspondences between multi-view inputs and the canonical frame [S1, unofficial]. Its core component is a new motion representation, the neural blend weight field, combined with 3D human skeletons for deformation field generation [S1, unofficial]. Unlike A-NeRF which learns from monocular footage, ANRF requires multi-view videos [S1, unofficial]. Human meshes can be extracted by running marching cubes on volume densities at discretized canonical space points [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Training takes approximately 60 hours on 2 Nvidia Tesla V100 32GB GPUs [S2, unofficial]. Rendering time is 1-4 seconds per 512x512x3 image on a single Nvidia Tesla V100 GPU [S2, unofficial].
*   **Memory Complexity:** Encoding world coordinates directly fails on motions and has large memory consumption [S2, unofficial]. Encoding positions relative to the skeleton has high dimensionality, but the proposed embedding choices keep the dimensionality moderate while improving on or matching the PSNR of higher-dimensional variants [S2, unofficial].
*   **Performance:** On Human 3.6M S9 Protocol II, A-NeRF achieves PSNR 26.64, SSIM 0.9192, PA-MPJPE 41.00 with per-image code and Rel. Ray [S2, unofficial]. On SURREAL, A-NeRF achieves PSNR 29.10, SSIM 0.9655, compared to NeuralBody PSNR 23.86, SSIM 0.9304 [S2, unofficial].
*   **Strengths:** Works better than NeuralBody for longer sequences and retargeting to diverse poses [S2, unofficial]. Can be trained with only a single view; adding more views does not help if poses are not diverse enough [S2, unofficial]. One long video with diverse poses is comparable to multiple shorter multi-view recordings [S2, unofficial].
*   **Limitations:** Using World Ray direction causes overfitting in static/estimated camera settings, leading to flickering results for novel view rendering (e.g., bullet-time effect) [S2, unofficial]. Straightforward baselines conditioning directly on pose perform worst, achieving 0.7 SSIM by simply rendering background colors [S2, unofficial].

## Background
A-NeRF builds on NeRF [42] and uses appearance code design from [36, 49] [S2, unofficial]. It was proposed to learn a generative neural body model from unlabelled monocular videos by extending Neural Radiance Fields to work with single videos and articulated motion [S2, unofficial]. The method addresses the difficulty of integrating skeletons into implicit networks, which require the inverse transformation from 3D world coordinates to the reference skeleton [S2, unofficial].

## Sources
[S1] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S2] A-NeRF: Articulated Neural Radiance Fields for Learning Human Shape, Appearance, and Pose, https://doi.org/10.48550/arxiv.2102.06199, fetched 2026-10-30 (unofficial)
