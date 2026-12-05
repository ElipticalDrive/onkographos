# Neural Network and Feed-Forward Approaches

Also called: Feed-Forward 3DGS, Neural 3DGS Priors

## Overview
This family encompasses methods that replace or augment the iterative per-scene gradient descent optimization of standard 3D Gaussian Splatting with neural network inference [G]. These approaches either directly regress Gaussian parameters from images in a single forward pass (feed-forward) or use neural fields to provide geometric and appearance priors during optimization [G]. They are distinguished from sibling methods like [Base 3DGS Optimization](7549-base-3dgs-optimization.md) by their reliance on learned generalizable representations or implicit field constraints rather than purely explicit primitive optimization [G].

## Shared principles
All methods in this family utilize differentiable rendering to compute gradients between rendered outputs and target supervision signals [G]. They replace or supplement the explicit parameter update loop with neural network predictions [G]. Common architectural components include multi-layer perceptrons (MLPs) for feature regression, transformer encoders for spatial reasoning, and hash-based encodings for efficient spatial indexing [G]. The core mechanism involves mapping input image features or 3D coordinates to Gaussian parameters (position, covariance, opacity, color) or transformation deltas, enabling either immediate reconstruction or guided optimization [G].

## Subtopics

### [MVSplat](9213-mvsplat.md)
MVSplat is a feed-forward deep neural network that directly regresses 3D Gaussian Splatting parameters from sparse multi-view images in a single pass, bypassing the per-scene gradient descent optimization loop. It solves the problem of efficient 3D reconstruction and novel view synthesis from very few input views by combining multi-view feature extraction with a plane-sweep cost volume. Unlike [pixelSplat](52-pixelsplat.md), which predicts probabilistic depth distributions from image features, MVSplat uses a cost volume for explicit feature matching to estimate depth, resulting in better geometry, 10x fewer parameters, and more than 2x faster inference.

**Algorithm:**
1. **Feature Extraction:** Extract multi-view image features using a Transformer encoder. Let $F_i$ be the feature map for view $i$.
2. **Cost Volume Construction:** Construct per-view cost volumes using plane sweeping. For each depth hypothesis $d_k$, warp features from other views $m$ to view $i$ and compute similarity. The cost volume $C_i$ is defined as:
   $$C_i(u, d_k) = \text{Agg}_{m,i} \langle F_i(u), W_{m\to i}(F_m; d_k) \rangle$$
   where $u$ is the pixel coordinate, $W_{m\to i}$ is a warping function, and $\text{Agg}$ aggregates similarities across views.
3. **Depth Prediction:** Refine the cost volume and predict per-view depth maps using a 2D U-Net with cross-view attention. The predicted depth $\hat{d}_i$ is computed as the expected value of the softmax-normalized cost volume:
   $$\hat{d}_i = \sum_k \text{softmax}(C_i)_k d_k$$
4. **Unprojection:** Unproject the per-view depth maps to 3D space to obtain Gaussian centers. The mean $\mu_i$ for pixel $u$ in view $i$ is calculated as:
   $$\mu_i(u) = \pi^{-1}(u, \hat{d}_i(u); K_i, T_i)$$
   where $\pi^{-1}$ is the unprojection function using camera intrinsics $K_i$ and pose $T_i$.
5. **Gaussian Parameter Prediction:** Predict opacity $\alpha$, covariance $\Sigma$, and color $c$ jointly with the depth maps in parallel using the U-Net decoder.
6. **Gaussian Assembly:** Combine the unprojected depths from all $K$ views using a deterministic union operation to form the final set of 3D Gaussian centers.
7. **Rendering:** Render novel views from the predicted 3D Gaussians using the differentiable splatting rasterization operation.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def transformer_encoder(image):
    """Applies multi-head self-attention and feed-forward layers to extract features."""
    return np.zeros_like(image)

def warp_features(feature_map, cam_from, cam_to, depth_hypothesis):
    """Projects features from source view to target view using depth hypothesis and camera poses."""
    return np.zeros_like(feature_map)

def dot_product(f1, f2):
    """Computes element-wise dot product across feature channels."""
    return np.sum(f1 * f2, axis=-1)

def aggregate(similarities):
    """Averages similarity scores across reference views."""
    return np.mean(similarities, axis=0)

def concatenate(tensors, axis=-1):
    """Concatenates a list of tensors along the specified axis."""
    return np.concatenate(tensors, axis=axis)

def unet_decoder(input_tensor):
    """2D U-Net with cross-view attention for joint parameter prediction."""
    return np.zeros((H, W)), np.zeros((H, W)), np.zeros((H, W, 3)), np.zeros((H, W, 3))

def softmax(tensor, dim):
    """Standard softmax normalization over the specified dimension."""
    exp_tensor = np.exp(tensor - np.max(tensor, axis=dim, keepdims=True))
    return exp_tensor / np.sum(exp_tensor, axis=dim, keepdims=True)

def unproject(pixel_u, depth, K, T):
    """Back-projects a 2D pixel coordinate and depth to 3D space."""
    return np.zeros(3)

def deterministic_union(points_list):
    """Combines 3D points from all views into a single set."""
    return np.vstack([p['mu'] for p in points_list])

def mvsplat_forward(images, cameras):
    """
    images: List of K tensors, shape (H, W, 3)
    cameras: List of K camera matrices P = K[R|t]
    Returns: List of 3D Gaussian parameters (mu, alpha, Sigma, c)
    """
    K = len(images)
    H, W, _ = images[0].shape
    depth_hypotheses = np.linspace(0.1, 100.0, 64) # Standard plane-sweep range [G]

    # 1. Feature Extraction
    features = [transformer_encoder(I) for I in images]

    # 2. Cost Volume Construction
    cost_volumes = []
    for i in range(K):
        C_i = []
        for d_k in depth_hypotheses:
            similarities = []
            for m in range(K):
                if m == i:
                    continue
                F_m_warped = warp_features(features[m], cameras[m], cameras[i], d_k)
                sim = dot_product(features[i], F_m_warped)
                similarities.append(sim)
            C_i_k = aggregate(similarities)
            C_i.append(C_i_k)
        cost_volumes.append(np.stack(C_i, axis=-1))

    # 3. Depth Prediction & Joint Parameter Regression
    depth_maps = []
    gaussian_params = []
    for i in range(K):
        input_tensor = concatenate([features[i], cost_volumes[i]], axis=-1)
        depth_pred, alpha_pred, sigma_pred, color_pred = unet_decoder(input_tensor)

        probs = softmax(cost_volumes[i], dim=-1)
        expected_depth = sum(probs[:, :, k] * depth_hypotheses[k] for k in range(len(depth_hypotheses)))

        depth_maps.append(expected_depth)
        gaussian_params.append({
            'alpha': alpha_pred,
            'Sigma': sigma_pred,
            'c': color_pred
        })

    # 4. Unprojection to 3D
    gaussians_3d = []
    for i in range(K):
        K_i, T_i = cameras[i]
        u_coords = np.indices((H, W))
        mu_i = unproject(u_coords, depth_maps[i], K_i, T_i)
        for u in range(H * W):
            gaussians_3d.append({
                'mu': mu_i[:, u // W, u % W],
                'alpha': gaussian_params[i]['alpha'][u // W, u % W],
                'Sigma': gaussian_params[i]['Sigma'][u // W, u % W],
                'c': gaussian_params[i]['c'][u // W, u % W]
            })

    # 5. Union Operation
    final_gaussians = deterministic_union(gaussians_3d)
    return final_gaussians
```

### [VRP-UDF Training & Rendering Setup](14646-vrp-udf-training-rendering-setup.md)
VRP-UDF is a method that integrates a neural network-based volume rendering prior, specifically learning Unsigned Distance Functions (UDFs), to guide the optimization of 3D Gaussian Splatting. It solves the problem of inaccurate surface reconstruction and depth estimation in Gaussian splatting by providing dense, geometrically consistent queries around the UDF zero-level set. Unlike sibling methods that rely solely on explicit Gaussian parameters or standard SDFs, VRP-UDF leverages the non-differentiability of UDFs at the surface to avoid normal ambiguity, using a joint training schedule where the UDF prior is introduced mid-training to refine Gaussian positions and densities.

**Algorithm:**
1. **Initialize Gaussian Splatting:** Begin standard 3D Gaussian Splatting optimization.
2. **Pre-UDF Training Phase (Iterations 0–9,000):** Train the Gaussian Splatting model for 9,000 iterations without the UDF prior. This establishes a baseline reconstruction.
3. **UDF Initialization (Iteration 9,000):** Introduce the UDF networks ($f_u$ and $f_c$) and the weight networks ($f_{w1}, f_{w2}$). Initialize these networks.
4. **Joint Optimization Phase (Iterations 9,000–30,000):**
   - **Ray Casting:** For each pixel, cast a ray.
   - **Hierarchical Sampling:** Sample points along the ray. The method uses random hierarchical sampling.
   - **UDF Query:** For each sample point $x$, query the UDF network $f_u(x)$ to obtain the unsigned distance $d$.
   - **Activation:** Apply the Softplus activation function to the output of $f_u$ to enforce non-negative outputs ($d \ge 0$).
   - **Color Prediction:** Query the color network $f_c$. **Crucially**, do not include normal vectors in the input to $f_c$. Normals are ambiguous at the zero-level set because UDFs are non-differentiable there.
   - **Rendering:** Compute the rendered color and depth using the Gaussian splatting accumulation and the UDF-derived densities/weights.
   - **Loss Computation:** Calculate losses against ground truth RGB and depth images. Metrics include Depth L1 distance, Mask Cross-Entropy, Mask L1, and "Peak Diff-L1".
   - **Backpropagation:** Update both the Gaussian parameters and the MLP weights.
5. **Refinement Phase (Final 10,000 iterations):** Continue joint optimization with a ray batch size of 2,048 and 64 sample points per ray.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_vrp_udf_gaussian_splatting(images, poses, gt_depths, total_iters=30000, udf_start_iter=9000):
    # Initialize Gaussian Splatting model
    gaussians = initialize_gaussians()

    # Initialize MLPs for VRP-UDF
    fw1 = MLP(layers=3, hidden=256)
    fw2 = MLP(layers=6, hidden=256, skip_connections=True)
    fu = MLP(layers=8, hidden=256, skip_connections=True)
    fc = MLP(layers=2, hidden=256)

    # Optimizers for Gaussians and MLPs
    opt_gaussians = Adam(gaussians.parameters())
    opt_mlp = Adam([*fw1.parameters(), *fw2.parameters(), *fu.parameters(), *fc.parameters()])

    for iteration in range(total_iters):
        # Phase 1: Standard Gaussian Splatting Training
        if iteration < udf_start_iter:
            render_rgb, render_depth = render_gaussians(gaussians, images, poses)
            loss = compute_loss(render_rgb, render_depth, images, gt_depths)
            opt_gaussians.zero_grad()
            loss.backward()
            opt_gaussians.step()
            continue

        # Phase 2: Joint Training with VRP-UDF
        # Ray casting with specific batch size and sampling density
        rays = cast_rays(images, poses, batch_size=2048)
        num_samples = 64

        rendered_colors = []
        rendered_depths = []
        losses = []

        for ray in rays:
            # Hierarchical sampling along the ray
            sample_points = hierarchical_sample(ray, num_samples=num_samples)

            # Query UDF
            udf_outputs = []
            for x in sample_points:
                d_raw = fu(x)
                # Enforce non-negative output
                d = np.logaddexp(0, d_raw)
                udf_outputs.append(d)

            # Query Color (No normals)
            color_outputs = []
            for x in sample_points:
                # fc input does NOT include normal vectors
                c = fc(x)
                color_outputs.append(c)

            # Render using Gaussian accumulation and UDF weights
            # Note: Specific accumulation formula combining Gaussians and UDF weights
            # is implementation-specific, but relies on the sampled d and c
            rgb, depth = render_with_vrp(gaussians, ray, udf_outputs, color_outputs)

            rendered_colors.append(rgb)
            rendered_depths.append(depth)

            # Compute Loss
            # Metrics: Depth L1, Mask Cross-Entropy, Mask L1, Peak Diff-L1
            loss = compute_vrp_loss(rgb, depth, ray.target_rgb, ray.target_depth)
            losses.append(loss)

        # Backpropagation
        total_loss = sum(losses) / len(losses)
        opt_gaussians.zero_grad()
        opt_mlp.zero_grad()
        total_loss.backward()
        opt_gaussians.step()
        opt_mlp.step()

    return gaussians, fu, fc
```

### [Decoupled Neural Fields](19136-decoupled-neural-fields.md)
Decoupled Neural Fields is a feedforward neural network architecture that predicts pixel-aligned 3D Gaussians from unposed images by separating the learning of geometric structure and visual appearance. Unlike single-network baselines that attempt to regress all Gaussian parameters simultaneously, this method employs distinct branches for geometry and appearance to prevent interference, thereby avoiding the rendering artifacts and geometric inaccuracies (such as gaps and holes) associated with joint optimization.

**Algorithm:**
1. **Geometry Encoding:** Pass input images through the DINOv2-large encoder to obtain features with dimension $D=1024$. Process these features through $L=24$ alternating-attention layers to generate geometric representations.
2. **Appearance Extraction:** Extract appearance features using the pretrained DINOv2-base model.
3. **Feature Fusion:** Inject appearance features into the geometric representations using the Appearance Injector. The four blocks apply AdaLN-Zero modulation, cross-attention (between geometry and appearance), self-attention, and MLP transformations sequentially.
4. **Gaussian Prediction:** Predict the parameters for pixel-aligned 3D Gaussians. View-dependent colors are represented using spherical harmonics of degree $k=4$.
5. **Optimization:** Optimize all network parameters except those in the geometry encoder (which remains frozen or is treated as a fixed feature extractor).
6. **Merging:** Apply a voxel-based merging strategy to aggregate spatially redundant Gaussians, reducing memory consumption during training and inference.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Decoupled Neural Fields Implementation
# Inputs: images (batch, H, W, 3)
# Outputs: gaussians (list of Gaussian parameters)

def decoupled_neural_fields(images):
    # 1. Geometry Branch (Frozen/Pretrained)
    # DINOv2-large encoder
    geo_features = dino_v2_large_encoder(images) # Output dim: D=1024

    # L=24 alternating-attention layers
    for layer in range(24):
        geo_features = alternating_attention_layer(geo_features)

    # 2. Appearance Extraction (Frozen/Pretrained)
    # DINOv2-base model
    app_features = dino_v2_base_extractor(images)

    # 3. Appearance Injector (Trainable)
    # Four identical blocks
    for block in range(4):
        # AdaLN-Zero modulation
        geo_features = adaln_zero_modulation(geo_features, app_features)

        # Cross-attention (Geometry queries Appearance)
        geo_features = cross_attention(geo_features, app_features)

        # Self-attention on Geometry
        geo_features = self_attention(geo_features)

        # MLP
        geo_features = mlp(geo_features)

    # 4. Gaussian Prediction
    # Predict position, covariance, opacity, and SH coefficients
    gaussians = predict_gaussians(geo_features)

    # 5. View-dependent Color Parameterization
    # Spherical Harmonics degree k=4
    for gaussian in gaussians:
        gaussian.color = spherical_harmonics_degree_4(gaussian.direction)

    # 6. Voxel-based Merging (Post-processing or during training)
    merged_gaussians = voxel_merge(gaussians)

    return merged_gaussians
```

### [Neural Transformation Cache](24303-neural-transformation-cache.md)
The Neural Transformation Cache (NTC) is a compact, efficient, and adaptive neural structure used to model the spatial transformations (translations and rotations) of 3D Gaussians between consecutive timesteps in dynamic scene reconstruction. It solves the problem of computationally expensive per-frame optimization by replacing direct parameter updates with a learned mapping from previous Gaussian states to current transformation deltas. Unlike methods that optimize 3D Gaussian parameters directly for every frame, which is prohibitively slow, NTC predicts these deltas using a multi-resolution hash encoding and a shallow MLP, significantly reducing training time and storage requirements.

**Algorithm:**
1. **Warm-up Initialization (Timestep 0 only):** After training the initial 3D Gaussians at timestep 0, execute a warm-up phase. Input noise-augmented means of the initial 3D Gaussians into the NTC. Optimize NTC parameters for 3000 iterations (approx. 20 seconds) using the warm-up loss $L_{warm-up}$. Store these parameters to initialize the NTC for all subsequent timesteps.
2. **Transformation Prediction (Timestep $i > 0$):** Take the 3D Gaussians from timestep $i-1$ as input. Compute the hash encoding $h(\mu)$ for each Gaussian's mean $\mu$. Pass $h(\mu)$ through the MLP to obtain $d\mu$ and $dq$.
3. **Gaussian Update:** Update the mean: $\mu' = \mu + d\mu$. Update the rotation: $q' = \text{norm}(q) \times \text{norm}(dq)$, where $\times$ is quaternion multiplication and $\text{norm}$ denotes normalization. Update Spherical Harmonic (SH) coefficients to align with the new rotation using SH Rotation.
4. **NTC Training (Stage 1):** Render the scene using the transformed Gaussians. Compute the loss $L$ between the rendered image and the ground truth. Optimize NTC parameters for 150 iterations. The 3D Gaussians from the previous frame remain frozen during this optimization.
5. **Adaptive Addition (Stage 2):** Spawn additional frame-specific 3D Gaussians near emerging objects. Optimize these additional Gaussians for 100 iterations. Only the transformed Gaussians (from Step 3) are carried over to timestep $i+1$; additional Gaussians are discarded.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def neural_transformation_cache(gaussians_prev, images_curr, images_gt):
    # 1. Warm-up Initialization (Timestep 0 only)
    # Input noise-augmented means into NTC
    # Optimize NTC parameters for 3000 iterations using L_warm-up
    # Store parameters for subsequent timesteps

    # 2. Transformation Prediction (Timestep i > 0)
    # Compute hash encoding h(mu) for each Gaussian's mean mu
    h_mu = multi_resolution_hash_encoding(gaussians_prev.mu)
    # Pass h(mu) through MLP to obtain dmu and dq
    dmu, dq = ntc_mlp(h_mu)

    # 3. Gaussian Update
    mu_new = gaussians_prev.mu + dmu
    q_new = normalize(quaternion_multiply(gaussians_prev.q, dq))
    # Update SH coefficients to align with new rotation
    c_new = sh_rotate(gaussians_prev.c, q_new)

    # 4. NTC Training (Stage 1)
    # Render scene using transformed Gaussians
    rendered_img = render_gaussians(mu_new, q_new, c_new, gaussians_prev.Sigma, gaussians_prev.alpha)
    # Compute loss L between rendered image and ground truth
    loss = compute_loss(rendered_img, images_gt)
    # Optimize NTC parameters for 150 iterations
    # Gaussians remain frozen

    # 5. Adaptive Addition (Stage 2)
    # Spawn additional frame-specific 3D Gaussians near emerging objects
    # Optimize additional Gaussians for 100 iterations
    # Discard additional Gaussians for next timestep
    return mu_new, q_new, c_new, gaussians_prev.Sigma, gaussians_prev.alpha
```

### GS-Net
- **Definition:** A 3D neural network that predicts high-dimensional feature vectors for optimized 3D Gaussians, using Q-Render to efficiently render these features into 2D maps for distillation from 2D foundation models [S1, unofficial].
- **Steps:** Given optimized 3D Gaussians $\mathcal{G} = \{g_i\}_{i=1}^N$, a 3D neural network predicts a set of $C$-dimensional Gaussian features $\mathcal{F} = \{f_i\}_{i=1}^N$ where $f_i \in \mathbb{R}^C$ [S1, unofficial]. Use Q-Render to transform predicted Gaussian features into rendered feature maps [S1, unofficial]. Train the 3D neural network to minimize the rendering loss between the rendered feature maps and target 2D feature maps extracted from CLIP’s vision encoder [S1, unofficial]. Voxelize 3D Gaussians by sampling their center location $\mu$ to ensure compatibility with typical 3D backbones like Point Transformer v3 (PTv3) and MinkUnet [S1, unofficial]. Perform de-voxelization steps to convert predicted voxel features into predicted Gaussian features $\mathcal{F}$ [S1, unofficial].
- **Comparison:** Unlike methods that force per-scene feature optimization, GS-Net predicts features in a generalizable manner using a 3D neural network [S1, unofficial].

### Masked Auto Encoder for Generalizable 3DGS
- **Definition:** Using a masked autoencoder to learn a generalizable 3D Gaussian splatting-based representation [S2].

## Background
The integration of neural networks into 3D Gaussian Splatting emerged to address the computational bottleneck of per-scene optimization and the lack of generalization in standard 3DGS [G]. Early work focused on replacing the iterative optimization with feed-forward architectures for instant reconstruction [G]. Subsequent research introduced neural priors, such as UDFs and decoupled geometry-appearance fields, to improve geometric fidelity and handle unposed inputs [S1, unofficial][S2]. Dynamic scene modeling further adapted these principles by using neural caches to predict temporal transformations, reducing the need for full parameter optimization at every timestep [S1, unofficial]. These methods collectively shift the paradigm from scene-specific optimization to learned, generalizable, or prior-guided reconstruction [G].

## Sources
[S1] Quantile Rendering: Efficiently Embedding High-dimensional Feature on 3D Gaussian Splatting, https://doi.org/10.48550/arxiv.2512.20927, fetched 2026-10-26 (unofficial)
[S2] Recent Advances and Trends in Learning‐Based 3D Representations, https://doi.org/10.1111/cgf.70530, fetched 2026-10-26
