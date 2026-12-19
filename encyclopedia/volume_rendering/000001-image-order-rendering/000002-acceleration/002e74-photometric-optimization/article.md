# Photometric Optimization

Also called: Albedo/Emission/Extinction optimization, EgoNeRF Training, Property reconstruction, Volume Optimization

## Overview
Photometric optimization is an inverse rendering technique that adjusts volume properties (albedo, emission, extinction) or environmental lighting to minimize the difference between rendered images and target observations [S1, S2]. It sets itself apart from sibling methods by directly optimizing scene parameters (e.g., optical properties, camera poses, or geometry tokens) rather than merely accelerating the forward pass [S1, S2][S5, unofficial]. Unlike [NeRFLiX](9385-nerflix.md), which refines output artifacts via a degradation simulator, photometric optimization directly optimizes scene parameters or learned representations to match input imagery [G].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A volumetric representation (e.g., voxel grid, feature grid), target images (ground truth colors $C$), and camera poses [S1, S2].
*   **Outputs:** Optimized volume properties (albedo $a$, emission $e$, extinction $\sigma$), environment map $E$, and potentially camera poses or geometry tokens [S1, S2][S5, unofficial].

**Data Structures:**
*   **Feature Grids:** For methods like EgoNeRF, balanced spherical grids $G_\sigma$ (extinction) and $G_a$ (albedo) store features decoded by an MLP $f_{\text{MLP}}$ [S2].
*   **Voxel Grid:** For traditional volume optimization, a 3D array of voxels storing optical properties [S1].
*   **Environment Map:** A spherical harmonic or latitudinal-longitudinal representation of lighting [S1, S2].

**Optimization Objective:**
The core objective is minimizing the photometric loss [S2]:
$$ \mathcal{L} = \frac{1}{|\mathcal{R}|} \sum_{\mathbf{r} \in \mathcal{R}} \| \hat{C}(\mathbf{r}) - C(\mathbf{r}) \|_2^2 $$
where $\mathcal{R}$ is a batch of randomly sampled rays, $\hat{C}(\mathbf{r})$ is the rendered color, and $C(\mathbf{r})$ is the ground-truth color [S2].

**Algorithm Steps:**
1.  **Initialization:** Initialize volume properties (albedo, emission, extinction) and environment map [S1]. For EgoNeRF, initialize balanced feature grids [S2].
2.  **Sampling:** Randomly sample a batch of rays $\mathcal{R}$ from the target views [S2].
3.  **Rendering:** Render the current batch of rays using ray marching to obtain $\hat{C}(\mathbf{r})$ [S1, S2].
4.  **Loss Calculation:** Compute the photometric loss $\mathcal{L}$ [S2].
5.  **Regularization (Optional):**
    *   Apply a weak Laplacian regularizer to introduce diffusion between neighboring voxels, reducing stripe and edge artifacts without smoothing intricate detail [S1].
    *   For real-world datasets with imperfect poses, optimize a Total Variation (TV) loss on the feature grid to reduce noise [S2].
6.  **Update:** Update parameters using a solver (e.g., Conjugate Gradient for volume optimization [S1], or Adam/SGD for neural representations [S2]).
7.  **Constraints:**
    *   **Emission:** Constrained to be non-negative; can only lighten the appearance [S1].
    *   **Albedo:** Constrained to be non-negative; can only darken the appearance [S1].
    *   **Extinction:** Constrained to be non-negative [S1].
8.  **Convergence:** Repeat steps 2–7 until convergence. For conjugate gradient volume optimization, convergence typically occurs in 3–5 steps [S1].

**Pseudocode (Volume Optimization with Conjugate Gradient):**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def photometric_optimization(volume_grid, target_images, camera_poses, num_views):
    # Initialize volume properties
    albedo = np.zeros_like(volume_grid)
    emission = np.zeros_like(volume_grid)
    extinction = np.zeros_like(volume_grid)
    
    # Parameters
    # Twice the diagonal length in voxels is a good choice for ray marching steps [S1]
    num_steps = 2 * int(volume_grid.shape[0] * (3**0.5))
    max_cg_steps = 5
    lambda_lap = 0.1
    lr = 1e-3
    
    for iteration in range(max_cg_steps):
        loss = 0.0
        gradients = {
            'albedo': np.zeros_like(albedo),
            'emission': np.zeros_like(emission),
            'extinction': np.zeros_like(extinction)
        }
        
        # Sample rays from target views
        rays = sample_rays(target_images, camera_poses, num_views)
        
        for ray in rays:
            # Render ray through current volume using front-to-back compositing
            rendered_color, transmittance_history, alpha_history = render_ray(
                ray, albedo, emission, extinction, num_steps
            )
            target_color = get_target_color(ray, target_images)
            
            # Compute photometric loss
            pixel_loss = np.square(rendered_color - target_color)
            loss += pixel_loss
            
            # Compute gradients via backpropagation through the differentiable renderer [G]
            grad_albedo, grad_emission, grad_extinction = compute_gradients(
                ray, albedo, emission, extinction, rendered_color, target_color,
                transmittance_history, alpha_history
            )
            
            # Accumulate gradients
            gradients['albedo'] += grad_albedo
            gradients['emission'] += grad_emission
            gradients['extinction'] += grad_extinction
            
        # Average gradients
        num_rays = len(rays)
        for key in gradients:
            gradients[key] /= num_rays
            
        # Apply Laplacian regularization to gradients [S1]
        gradients['albedo'] += lambda_lap * laplacian(gradients['albedo'])
        gradients['emission'] += lambda_lap * laplacian(gradients['emission'])
        gradients['extinction'] += lambda_lap * laplacian(gradients['extinction'])
        
        # Update volume properties using a conjugate gradient step [S1]
        albedo = albedo - lr * gradients['albedo']
        emission = emission - lr * gradients['emission']
        extinction = extinction - lr * gradients['extinction']
        
        # Apply physical constraints [S1]
        albedo = np.maximum(albedo, 0.0)
        emission = np.maximum(emission, 0.0)
        extinction = np.maximum(extinction, 0.0)
        
    return albedo, emission, extinction

def sample_rays(target_images, camera_poses, num_views):
    # Select random rays from the provided target views
    indices = np.random.choice(num_views, size=100, replace=False)
    return [(camera_poses[i], target_images[i]) for i in indices]

def render_ray(ray, albedo, emission, extinction, num_steps):
    # Standard front-to-back compositing loop [G]
    color = np.zeros(3)
    transmittance = 1.0
    transmittance_history = []
    alpha_history = []
    step_size = 1.0
    
    for t in range(num_steps):
        # Discretize ray position to voxel grid indices
        pos_float = ray.origin + t * step_size * ray.direction
        # Clamp to grid bounds to prevent out-of-bounds access
        pos_int = np.clip(pos_float, 0, np.array(albedo.shape) - 1).astype(int)
        
        sigma = extinction[pos_int[0], pos_int[1], pos_int[2]]
        a = albedo[pos_int[0], pos_int[1], pos_int[2]]
        e = emission[pos_int[0], pos_int[1], pos_int[2]]
        
        # Opacity for this step: alpha = 1 - exp(-sigma * delta)
        alpha = 1.0 - np.exp(-sigma * step_size)
        
        # Color contribution: c = e + a * sigma
        contribution = e + a * sigma
        
        color += transmittance * contribution * alpha
        transmittance *= (1.0 - alpha)
        
        transmittance_history.append(transmittance)
        alpha_history.append(alpha)
        
    return color, transmittance_history, alpha_history

def get_target_color(ray, target_images):
    # Map ray to pixel coordinates and fetch ground truth color
    # Implementation depends on projection matrix; returns RGB value [G]
    return np.zeros(3)

def compute_gradients(ray, albedo, emission, extinction, rendered_color, target_color, transmittance_history, alpha_history):
    # Backpropagate photometric loss through the renderer [G]
    # Standard chain rule: dL/dparam = sum over steps of (dL/dC * dC/dparam)
    dL_dC = 2.0 * (rendered_color - target_color)
    grad_albedo = np.zeros_like(albedo)
    grad_emission = np.zeros_like(emission)
    grad_extinction = np.zeros_like(extinction)
    
    for t in range(len(alpha_history)):
        alpha = alpha_history[t]
        T_prev = 1.0 if t == 0 else transmittance_history[t-1]
        sigma = extinction[ray.pos_int[t]]
        a = albedo[ray.pos_int[t]]
        e = emission[ray.pos_int[t]]
        
        # dC/dE = T_prev * alpha
        # dC/dA = T_prev * alpha * sigma
        # dC/dS = T_prev * alpha * (A - C_contrib) + T_prev * (1-alpha) * ... (simplified)
        # Using standard differentiable volume rendering gradients [G]
        grad_emission[ray.pos_int[t]] += T_prev * alpha * dL_dC
        grad_albedo[ray.pos_int[t]] += T_prev * alpha * sigma * dL_dC
        grad_extinction[ray.pos_int[t]] += T_prev * alpha * (a - (e + a * sigma)) * dL_dC
        
    return grad_albedo, grad_emission, grad_extinction

def laplacian(grid):
    # 3D discrete Laplacian kernel convolution [G]
    lap = np.zeros_like(grid)
    for d in range(3):
        shift = [0, 0, 0]
        shift[d] = 1
        # Add neighbor in +d direction
        pad = [(0,0)]*3
        pad[d] = (0,1)
        neighbor_plus = np.pad(grid, pad, mode='constant')
        # Add neighbor in -d direction
        pad[d] = (1,0)
        neighbor_minus = np.pad(grid, pad, mode='constant')
        lap += neighbor_plus + neighbor_minus
    lap -= 6 * np.pad(grid, [(1,1)]*3, mode='constant')
    return lap
```

**Parameters:**
*   **Ray Marching Steps:** Twice the number of ray marching steps for the length of the diagonal as the number of voxels along an axis is a good choice [S1].
*   **Convergence:** The process converges after three to five conjugate gradient steps [S1].
*   **Light Coefficients:** For light optimization, a low number of coefficients (e.g., 16) is often sufficient [S1].

**Edge Cases and Pitfalls:**
*   **Insufficient Views:** May induce stripe patterns into the volume because constraint pixels affect only voxels along their corresponding ray [S1].
*   **Partial Constraints:** Edges can appear between constrained and unconstrained regions if only parts of the object are specified in target images [S1].
*   **Single Property Optimization:** If only emission is optimized, the result cannot fully match desired appearance as light is only added. If only albedo is optimized, light is only removed, preventing perfect matching [S1].

## Subtopics

### [Image-based reconstruction optimization](6677-image-based-reconstruction-optimization.md)
Image-based reconstruction optimization is an inverse rendering technique that solves for object shapes, poses, textures, and lighting by minimizing the difference between a target image and a rendered image generated by a differentiable renderer. It sets itself apart from its siblings by explicitly treating the renderer as a differentiable function that maps scene parameters to pixels, enabling gradient-based optimization of latent shape vectors, pose, and material properties. Unlike [NeRFLiX](9385-nerflix.md) which refines NeRF outputs, or [Joint Optimization of Scene and Renderer](11490-joint-optimization-of-scene-and-renderer.md) which updates renderer parameters, this method focuses on recovering the latent scene representation $\pi$ that best explains the observed imagery.

### NeRFLiX
NeRFLiX is a method for improving novel view synthesis quality by learning degradation-driven multiview blending to remove native rendering artifacts from Neural Radiance Fields (NeRFs) [G]. It distinguishes itself from standard photometric optimization by explicitly modeling the degradation process via a NeRF-style degradation simulator (NDS) and a multiview mixer (IVM), rather than solely optimizing scene parameters [G].

### [Joint Optimization of Scene and Renderer](11490-joint-optimization-of-scene-and-renderer.md)
Joint optimization of scene and renderer simultaneously refines per-view scene attributes and neural renderer weights rather than optimizing them in separate, sequential stages. It employs a leave-one-out strategy to maintain view consistency across training views. Training requires 12–14 hours for 100,000 iterations on an RTX8000 GPU.

### [Histogram Matching for Parameter Optimization](12791-histogram-matching-for-parameter-optimization.md)
Histogram Matching for Parameter Optimization is a technique used in volume rendering to determine physical parameters (such as incident sunlight intensity $L_0$ and extinction coefficient $La$) by minimizing the difference between the histogram of an input photograph and the histogram of rendered example cloud volumes. It is distinguished from sibling methods like [Image-based reconstruction optimization](6677-image-based-reconstruction-optimization.md) by its specific reliance on global intensity distribution statistics (histograms) rather than pixel-wise photometric errors or structural similarity, and from [NeRFLiX](9385-nerflix.md) by its use of explicit physical parameter optimization via quasi-Newton methods rather than neural network refinement.

### [Adaptive IOR Optimization](13856-adaptive-ior-optimization.md)
Adaptive IOR Optimization is a training procedure for neural radiance fields that iteratively searches for the optimal Index of Refraction (IOR) to minimize the reconstruction error of transparent foreground objects. It solves the problem of unknown or inaccurate IOR values in refractive scene reconstruction by decoupling background training from foreground IOR selection.

### [Extinction-Optimized Volume Illumination](16448-extinction-optimized-volume-illumination.md)
Extinction-Optimized Volume Illumination is a photometric optimization method for volume rendering that enhances the visibility of user-defined important features by optimizing both incoming illumination and outgoing extinction along each ray. It solves the problem where important features are occluded by surrounding structures and receive insufficient light in standard single scattering models. Unlike its siblings, it formulates an optimization problem per ray that is solved analytically, requiring no precomputation and enabling interactive performance.

### [Photometric Loss Optimization](16507-photometric-loss-optimization.md)
Photometric Loss Optimization is a differentiable inverse rendering technique that refines scene parameters, camera poses, or geometry by minimizing the pixel-wise difference between rendered images and ground-truth observations [G]. It sets itself apart from joint optimization methods by isolating specific variables (e.g., poses or rigid transformations) while keeping the radiance field fixed, or by employing specialized regularization to handle dynamic or sparse representations, as detailed in its variants [7526-gradient-based-se-3-optimization.md][12699-test-time-photometric-optimization.md][16983-point-cloud-optimization-via-pointersect.md][19691-ray-based-photometric-loss-for-heat-kernel-textures.md].

### Exploitation Stage Optimization Vectors
Optimization parameters used during the explicit mesh shading pass to refine geometry and scene elements (materials, lighting) [S3]. Removing the per-vertex deformation vector $\Delta v$ causes floating noisy points in the reconstructed mesh, which degrades lighting quality [S3]. Both $\Delta v$ and $\Delta m$ are crucial for high-quality reconstruction; ablation results show full model PSNR/SSIM/LPIPS significantly outperforms variants without $\Delta v$ or $\Delta m$ on both NeRF-synthetic and RefNeRF-synthetic datasets [S3].

### Combined Light and Volume Optimization
Apply volume optimization on the result of light optimization to better match desired appearance using the same target images [S1]. Light optimization is theoretically redundant if emission is allowed, but useful when volume properties must not change or emission is to be avoided [S1]. Light optimization has a more global character as each light source affects the entire volume, connecting appearance to the rest of the scene [S1]. Used for rapid preview with a single view without introducing high-frequency artifacts from low input image counts [S1].

### Noise by example
Methods to find noise parameters from an example image, often by analyzing the Fourier transform or power spectrum [S4]. Approaches that set parameters of existing procedural shaders from an example image to make the shader produce an image resembling the example [S4]. Steps include: 1. Compute the Fourier transform of the example image [S4]. 2. Threshold the magnitude to select a set of sine waves (Ghazanfarpour and Dischler [GD95]) [S4]. 3. Extend the 2D function to 3D [S4]. 4. Refine to support different aspects along different directions [GD96] [S4]. 1. Identify main frequencies in 1D noise profiles [S4]. 2. Perform histogram matching between example and generated noise [S4]. 3. Extend to 2D and 3D (Dischler and Ghazanfarpour [DG97]) [S4]. 1. Automatically compute weights of a sum of band-pass isotropic noise octaves to resemble an example image (Lagae et al. [LVLD10]) [S4]. 1. Randomize the phase spectrum of a given texture [S4]. 2. Obtain a homogeneous, featureless noise with the same power spectrum (Galerne et al. [GGM09]) [S4]. 1. Search for closest matches in a database of images generated by sampling the parameter space of many shaders (Bourque and Dudek [BD04]) [S4]. 2. Or, optimize shader parameters using a genetic algorithm (Qin et al. [QY02]) [S4].

### TokenBA: Alternating Optimization
Alternate between camera correction (improving rendering gradient consistency) and token refinement (improving geometry for subsequent camera updates) [S5, unofficial]. Conclude with a short joint photometric refinement of tokens and poses [S5, unofficial]. TokenBA iterations: Uses up to four alternating rounds followed by at most 96 joint refinement steps [S5, unofficial]. Joint refinement objective: L1 [S5, unofficial]. TokenBA adds approximately 1.6 s per scene at 16 views on an RTX 4090 [S5, unofficial].

## Operating characteristics
*   **Time Complexity:** For volume optimization, execution time scales with the number of voxels, ray marching steps, and constraint pixels [S1]. For 128^3 voxels, 256 ray marching steps, and 460K constraint pixels (2 views), the result is computed in less than two seconds [S1]. With 2.3M constraint pixels (10 views), computation takes seven seconds [S1]. For light optimization, cost scales linearly with the number of light coefficients; optimizing 16 coefficients on a 128^3 volume with 2.3M constraint pixels takes around three seconds [S1].
*   **Memory Complexity:** Depends on the volume resolution and the number of properties stored per voxel (albedo, emission, extinction) [S1]. Feature grid methods (e.g., EgoNeRF) store features in balanced spherical grids [S2].
*   **Strengths:** Can reconstruct higher frequencies than light optimization because it modifies the volume locally [S1]. EgoNeRF does not need a coarse-to-fine reconstruction approach for robust optimization because the balanced feature grid guarantees a nearly uniform ray-grid hitting rate [S2].
*   **Limitations:** Insufficient views may induce stripe patterns [S1]. Edges can appear between constrained and unconstrained regions [S1]. Single-property optimization cannot perfectly match arbitrary appearances [S1].
*   **When to Use:** Adding imprinted logos to smoke volumes, modifying volcano smoke appearance, reconstructing extinction for refractive volumes, or rapid preview with single views [S1].
*   **When Not to Use:** When volume properties must not change and emission is to be avoided (use light optimization instead) [S1].

## Background
Photometric optimization for volume rendering was introduced to allow artists and users to stylize static volumes by manipulating their optical properties and lighting [S1]. Target images guide the optimization of albedo, emission, and extinction [S1]. It has been applied to smoke, clouds, and refractive volumes [S1]. The technique relies on conjugate gradient solvers for efficient convergence [S1]. Recent extensions include EgoNeRF, which applies photometric optimization to large-scale egocentric scenes using balanced spherical grids [S2], and TokenBA, which applies alternating photometric optimization to 3D Gaussian splatting tokens [S5, unofficial].

## Sources
[S1] Property and Lighting Manipulations for Static Volume Stylization Using a Painting Metaphor, https://doi.org/10.1109/TVCG.2014.13, fetched 2026-10-26
[S2] Balanced Spherical Grid for Egocentric View Synthesis, https://doi.org/10.1109/cvpr52729.2023.01592, fetched 2026-10-29
[S3] IRCasTRF: Inverse Rendering by Optimizing Cascaded Tensorial Radiance Fields, Lighting, and Materials From Multi-view Images, https://doi.org/10.1145/3581783.3612010, fetched 2026-10-27
[S4] PDF A Survey of Procedural Noise Functions, https://www.cs.umd.edu/~zwicker/publications/SurveyProceduralNoise-CGF10.pdf, fetched 2026-10-27
[S5] ZipSplat: Fewer Gaussians, Better Splats, https://doi.org/10.48550/arXiv.2606.05102, fetched 2026-10-29 (unofficial)
