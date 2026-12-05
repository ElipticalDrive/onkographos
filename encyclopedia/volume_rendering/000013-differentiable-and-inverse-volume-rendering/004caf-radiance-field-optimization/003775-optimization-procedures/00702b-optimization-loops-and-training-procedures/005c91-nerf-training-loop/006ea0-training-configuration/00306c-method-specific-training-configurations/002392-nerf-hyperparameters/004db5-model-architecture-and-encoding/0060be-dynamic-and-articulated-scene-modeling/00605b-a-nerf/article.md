# A-NeRF

Also called: Articulated Neural Radiance Fields

## Overview
A-NeRF is a method for learning actor-specific volumetric neural body models from monocular footage in a self-supervised manner [S1, unofficial][S2, unofficial]. It solves the problem of reconstructing 3D human shape, appearance, and pose from unlabelled video by combining a dynamic NeRF volume with explicit controllability of an articulated human skeleton embedding [S1, unofficial][S2, unofficial]. Unlike sibling methods that rely on explicit surface models (like SMPL) or require multi-view calibration, A-NeRF uses implicit conditioning relative to a skeleton to overcome ill-posed inverse operations, enabling novel view synthesis and motion retargeting from single videos [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A sequence of $N$ images $I_k \in \mathbb{R}^{H \times W \times 3}$ of the same person [S2, unofficial].
*   **Outputs:** Neural network parameters $\phi$ defining the radiance field, and time-varying skeleton poses $\theta_k$ [S2, unofficial]. The model renders images $C_\phi(\theta_k)$ given a pose [S2, unofficial].

**Data Structures:**
*   **Skeleton Representation:**
    *   Rest pose: 3D joint locations $\tilde{a}_m$ for $m=1..24$, root at 0, connected via $B$ bones [S2, unofficial].
    *   Pose $\theta_k$: Per-frame skeleton pose including relative rotation of 24 joints $\tilde{\theta}_{k,m}$ to parents and global position $\tilde{\theta}_{k,0}$ [S2, unofficial].
*   **Network Architecture:**
    *   Follows original NeRF [42] [S2, unofficial].
    *   Inputs: Position, direction, appearance code, and "Rel. Ray" encoding [S2, unofficial].
    *   Intermediate features: 10 layers of size 256, followed by 1 layer of size 128 [S2, unofficial].
    *   Outputs: Density $\sigma \in \mathbb{R}$ and color $\mathbf{c} \in \mathbb{R}^3$ [S2, unofficial].
    *   Activations: ReLU for intermediate layers, sigmoid for output color, no activation for density [S2, unofficial].
    *   Specifics: Appearance code and Rel. Ray encoding are fed into the network in the second last fully-connected layer [S2, unofficial].

**Formulas:**
The radiance field is defined as:
$$ F_\phi(\Gamma(q), \Gamma(\mathbf{d})) \rightarrow (\sigma, \mathbf{c}) $$
where $q \in \mathbb{R}^3$ is the scene point, $\mathbf{d} \in \mathbb{R}^3$ is the view direction, and $\Gamma$ is Positional Encoding [S2, unofficial].

The training objective is:
$$ L_{SV}(\theta, \phi) = \sum_k \| C_\phi(\theta_k) - I_k \|_1 + \lambda_\theta \sum_k d(\theta_k - \hat{\theta}_k) + \lambda_t \sum_k \left\| \frac{\partial^2 \theta_k}{\partial t^2} \right\|^2 $$
where:
*   Data term: L1 distance between generated and input images [S2, unofficial].
*   Pose regularizer: $d(\mathbf{x}) = \min(\|\mathbf{x}\|_2 - \epsilon, 0)$ with $\epsilon = 0.01$, encouraging pose $\theta_k$ to stay close to initial estimate $\hat{\theta}_k$ [S2, unofficial].
*   Smoothness prior: Penalizes acceleration between consecutive frames [S2, unofficial].

**Parameters:**
*   $\lambda_t$: Hyperparameter for smoothness prior [S2, unofficial].
*   $\lambda_\theta$: Hyperparameter for pose regularizer [S2, unofficial].
*   Coarse samples: 64 [S2, unofficial].
*   Fine samples: 16 [S2, unofficial].
*   $L_{input}$ (PE frequencies): 7 [S2, unofficial].
*   $L_{view}$ (PE frequencies): 4 [S2, unofficial].
*   Cutoff distance $t$: 500mm, decaying exponentially over 250k iterations [S2, unofficial].
*   Cutoff temperature $\tau$: Starts at -20, decays exponentially to -200 over 500k iterations [S2, unofficial].
*   Learning rate for $\phi$: Starts at $5 \times 10^{-4}$, decays exponentially over 200k iterations [S2, unofficial].
*   Learning rate for $\phi$ (finetune): $2 \times 10^{-4}$ decaying to $5 \times 10^{-5}$ [S2, unofficial].
*   Gradient accumulation steps $G$: 20 for Mixamo, 50 for Human 3.6M, 10 for MonoPerfCap [S2, unofficial].

**Steps:**
1.  **Initialization:** Initialize camera intrinsics, bone lengths $a_m$, and pose $\theta_k$ using an off-the-shelf estimator (e.g., SPIN) for every frame $k$ [S2, unofficial].
2.  **Encoding:** Map input scene point $q$ and view direction $\mathbf{d}$ to higher dimensions using Positional Encoding $\Gamma$ [S2, unofficial].
3.  **Skeleton-Relative Encoding:** Resolve the ill-posed inverse problem by overparameterizing with one embedding per bone, so that a single 3D query location maps to an overcomplete reparametrization represented relative to each skeleton bone [S2, unofficial]. The full model combines relative distance and relative direction encodings (Rel. Ray.) to balance dimensionality and rendering quality [S2, unofficial].
4.  **Rendering:** Render the implicitly described scene via classical ray-marching [S2, unofficial]. Use coarse-to-fine importance sampling. Restrict samples to be within a coarse human silhouette estimated from the input unless the background is monochrome [S2, unofficial].
5.  **Optimization (Phase 1):** Form a training batch by randomly sampling $N_{batch} = 3072$ rays from all available images [S2, unofficial]. Accumulate gradient update $\nabla \theta$ for $G \times (30 \times N_{batch}) / N$ iterations so that each $\theta_k$ is expected to be sampled 30 times before update [S2, unofficial]. Optimize poses $\theta_k$ and neural parameters $\phi$ for 500k iterations on objective $L_{SV}$ [S2, unofficial].
6.  **Optimization (Phase 2):** Stop optimizing pose and continue training $\phi$ with only the data term for additional 200k iterations [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_aneRF(images, initial_poses, num_iterations=700000):
    # 1. Initialization
    poses = copy(initial_poses)
    phi = init_mlp() # Follows original NeRF architecture
    optimizer = Adam([phi, poses], lr=5e-4)
    N = len(images)

    # 2. Hyperparameters
    N_batch = 3072
    G = ceil(30 * N_batch / N) # Gradient accumulation steps
    lambda_theta = 2.0
    lambda_t = 0.05
    epsilon = 0.01

    # 3. Training Loop
    for iteration in range(num_iterations):
        # Sample rays
        rays = sample_random_rays(images, N_batch)

        # Render via ray-marching with coarse-to-fine sampling
        # Restrict samples to coarse human silhouette unless monochrome background
        rendered_images = ray_march(phi, rays, poses)

        # Compute Loss
        # Data term: L1 distance
        data_loss = sum(l1_norm(rendered_images[k] - images[k]) for k in range(N))

        if iteration < 500000:
            # Phase 1: Optimize poses and neural parameters
            # Pose regularizer: d(x) = min(||x||_2 - epsilon, 0)
            pose_reg = sum(min(norm(poses[k] - initial_poses[k]) - epsilon, 0) for k in range(N))
            # Smoothness prior: penalize acceleration
            smooth_prior = sum(norm(compute_acceleration(poses[k]))**2 for k in range(N))
            loss = data_loss + lambda_theta * pose_reg + lambda_t * smooth_prior
        else:
            # Phase 2: Optimize only neural parameters with data term
            loss = data_loss

        # Backpropagate and Update
        # Accumulate gradients for G steps
        if iteration % G == 0:
            optimizer.step()
            optimizer.zero_grad()

    return phi, poses

def compute_acceleration(poses_k):
    # Approximates second derivative d^2 theta_k / dt^2
    if len(poses_k) < 3:
        return 0.0
    return poses_k[-1] - 2 * poses_k[-2] + poses_k[-3]

def ray_march(phi, rays, poses):
    # Standard volume rendering integration along rays
    return [render_ray(phi, ray, pose) for ray, pose in zip(rays, poses)]

def sample_random_rays(images, N_batch):
    # Randomly samples N_batch rays from all available images
    return [random_ray(img) for img in images]
```

## Subtopics

### Animatable Neural Radiance Fields (ANRF)
A skeleton-driven approach for human model reconstruction from multi-view videos, maintaining a canonical space and estimating two-way correspondences [S1, unofficial]. It uses a new motion representation, the neural blend weight field, combined with 3D human skeletons for deformation field generation [S1, unofficial]. Human meshes can be extracted by running marching cubes on volume densities at discretized canonical space points [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Training takes approximately 60 hours on 2 Nvidia Tesla V100 32GB GPUs [S2, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** On Human 3.6M S9 Protocol II, A-NeRF achieves PSNR 26.64, SSIM 0.9192, PA-MPJPE 41.00 [S2, unofficial]. On SURREAL, it achieves PSNR 29.10, SSIM 0.9655 [S2, unofficial].
*   **Rendering Time:** 1-4 seconds per 512x512x3 image on a single Nvidia Tesla V100 GPU [S2, unofficial].
*   **Strengths:** Does not require surface supervision or initialization; conditions pose differently compared to NeuralBody; enables learning from single videos in unconstrained environments; works better than NeuralBody for longer sequences and retargeting to diverse poses [S2, unofficial].
*   **Limitations:** Straightforward baselines conditioning directly on pose perform worst; encoding world coordinates directly fails on motions and has large memory consumption; using World Ray direction causes overfitting in static/estimated camera settings, leading to flickering results [S2, unofficial].
*   **When to use:** When only monocular video is available and ground truth pose/shape labels are missing [S2, unofficial].
*   **When not to use:** When multi-view data with diverse poses is available and explicit surface models are preferred for real-time applications [S2, unofficial].

## Background
A-NeRF builds on NeRF [42] and uses appearance code design from [36, 49] [S2, unofficial]. It was proposed to learn a generative neural body model from unlabelled monocular videos by extending NeRFs with a skeleton to apply to time-varying and articulated motion [S2, unofficial]. The core insight is that implicit models require the inverse of the forward kinematics used in explicit surface models, and A-NeRF resolves this by defining spatial latent variables relative to the pose of body parts [S2, unofficial].

## Sources
[S1] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S2] A-NeRF: Articulated Neural Radiance Fields for Learning Human Shape, Appearance, and Pose, https://doi.org/10.48550/arxiv.2102.06199, fetched 2026-10-30 (unofficial)
