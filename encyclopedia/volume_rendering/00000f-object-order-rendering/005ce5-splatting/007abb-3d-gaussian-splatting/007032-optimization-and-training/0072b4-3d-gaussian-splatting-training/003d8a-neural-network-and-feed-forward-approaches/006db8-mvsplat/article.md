# MVSplat

Also called: Amortized 3D Reconstruction, Feed-forward 3DGS, Feedforward 3D Reconstruction, Single-pass 3DGS

## Overview
MVSplat is a feed-forward deep neural network that directly regresses 3D Gaussian Splatting (3DGS) parameters from sparse multi-view images in a single pass, bypassing the per-scene gradient descent optimization loop [S2, unofficial][S4]. It solves the problem of efficient 3D reconstruction and novel view synthesis from very few input views (as few as two) by combining multi-view feature extraction with a plane-sweep cost volume [S1, S4]. Unlike its sibling pixelSplat, which predicts probabilistic depth distributions from image features, MVSplat uses a cost volume for explicit feature matching to estimate depth, resulting in better geometry, 10x fewer parameters, and more than 2x faster inference [S4].

## How it works
**Inputs and Outputs:**
*   **Inputs:** $K$ sparse-view images $I^i \in \mathbb{R}^{H \times W \times 3}$ and their corresponding camera projection matrices $P^i = K_i [R_i | t_i]$, where $K_i$ is the intrinsic matrix, and $R_i, t_i$ are the rotation and translation matrices [S4].
*   **Outputs:** A set of $H \times W \times K$ 3D Gaussians, each defined by position $\mu_j$, opacity $\alpha_j$, covariance $\Sigma_j$, and color $c_j$ (represented as spherical harmonics coefficients) [S4].

**Data Structures:**
*   **Cost Volume ($C_i$):** A 4D tensor storing cross-view feature similarities for potential depth candidates [S4].
*   **Feature Maps:** Multi-view features extracted by a Transformer encoder [S4]. Let $F_i$ be the feature map for view $i$ [S4].
*   **Depth Maps ($\hat{d}_i$):** 2D maps predicted by the decoder, representing the depth for each pixel in each input view [S4].

**Algorithm Steps:**

1.  **Feature Extraction:** Extract multi-view image features using a Transformer encoder [S4]. Let $F_i$ be the feature map for view $i$ [S4].
2.  **Cost Volume Construction:** Construct per-view cost volumes using plane sweeping [S4]. For each depth hypothesis $d_k$, warp features from other views $m$ to view $i$ and compute similarity [S3, S4]. The cost volume $C_i$ is defined as [S3]:
    $$C_i(u, d_k) = \text{Agg}_{m,i} \langle F_i(u), W_{m\to i}(F_m; d_k) \rangle$$
    where $u$ is the pixel coordinate, $W_{m\to i}$ is a warping function, and $\text{Agg}$ aggregates similarities across views [S3].
3.  **Depth Prediction:** Refine the cost volume and predict per-view depth maps using a 2D U-Net with cross-view attention [S4]. The predicted depth $\hat{d}_i$ is computed as the expected value of the softmax-normalized cost volume [S3]:
    $$\hat{d}_i = \sum_k \text{softmax}(C_i)_k d_k$$
4.  **Unprojection:** Unproject the per-view depth maps to 3D space to obtain Gaussian centers [S4]. The mean $\mu_i$ for pixel $u$ in view $i$ is calculated as [S3]:
    $$\mu_i(u) = \pi^{-1}(u, \hat{d}_i(u); K_i, T_i)$$
    where $\pi^{-1}$ is the unprojection function using camera intrinsics $K_i$ and pose $T_i$ [S3].
5.  **Gaussian Parameter Prediction:** Predict opacity $\alpha$, covariance $\Sigma$, and color $c$ jointly with the depth maps in parallel using the U-Net decoder [S4].
6.  **Gaussian Assembly:** Combine the unprojected depths from all $K$ views using a deterministic union operation to form the final set of 3D Gaussian centers [S4].
7.  **Rendering:** Render novel views from the predicted 3D Gaussians using the differentiable splatting rasterization operation [S4].

**Training:**
The model is trained end-to-end using only a photometric loss (MSE) between the rendered novel views and the ground truth images [S4, S5]. No ground truth depth or 3DGS parameters are required for supervision [S4].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def mvsplat_forward(images, cameras, depth_hypotheses):
    """
    images: List of K tensors, shape (H, W, 3)
    cameras: List of K camera matrices P = K[R|t]
    depth_hypotheses: 1D array of discrete depth values for plane sweeping
    Returns: List of 3D Gaussian parameters (mu, alpha, Sigma, c)
    """
    K = len(images)
    H, W, _ = images[0].shape
    
    # 1. Feature Extraction: Extract multi-view image features using a Transformer [S4].
    # Note: Internal architecture details not specified in sources [G].
    features = [extract_transformer_features(I) for I in images]
    
    # 2. Cost Volume Construction: Build per-view cost volumes via plane sweeping [S4].
    cost_volumes = []
    for i in range(K):
        C_i = []
        for d_k in depth_hypotheses:
            similarities = []
            for m in range(K):
                if m == i: continue
                # Warp features from view m to view i using depth hypothesis d_k [S3]
                F_m_warped = warp_features(features[m], cameras[m], cameras[i], d_k)
                # Compute dot product similarity [S3]
                sim = np.sum(features[i] * F_m_warped, axis=-1)
                similarities.append(sim)
            # Aggregate similarities across reference views [S3]
            C_i_k = np.mean(similarities, axis=0)
            C_i.append(C_i_k)
        cost_volumes.append(np.stack(C_i, axis=-1))
        
    # 3. Depth Prediction & Joint Parameter Regression: Refine cost volume and predict parameters via 2D U-Net [S4].
    depth_maps = []
    gaussian_params = []
    for i in range(K):
        # Concatenate features and cost volume as U-Net input [S4]
        input_tensor = np.concatenate([features[i], cost_volumes[i]], axis=-1)
        # U-Net predicts depth, opacity, covariance, and color jointly [S4]
        # Note: U-Net internal layers not specified [G].
        depth_pred, alpha_pred, sigma_pred, color_pred = predict_unet_parameters(input_tensor)
        
        # Compute expected depth from softmax-normalized cost volume [S3]
        probs = np.exp(cost_volumes[i] - np.max(cost_volumes[i], axis=-1, keepdims=True))
        probs = probs / np.sum(probs, axis=-1, keepdims=True)
        expected_depth = np.sum(probs * depth_hypotheses, axis=-1)
        
        depth_maps.append(expected_depth)
        gaussian_params.append({
            'alpha': alpha_pred,
            'Sigma': sigma_pred,
            'c': color_pred
        })
        
    # 4. Unprojection to 3D: Unproject per-view depth maps to 3D space [S4].
    gaussians_3d = []
    for i in range(K):
        K_i, T_i = cameras[i]
        # Generate pixel coordinates [G]
        u_coords = np.indices((H, W))
        # Back-project to 3D using camera intrinsics and pose [S3]
        mu_i = unproject_3d(u_coords, depth_maps[i], K_i, T_i)
        for u in range(H * W):
            gaussians_3d.append({
                'mu': mu_i[:, u // W, u % W],
                'alpha': gaussian_params[i]['alpha'][u // W, u % W],
                'Sigma': gaussian_params[i]['Sigma'][u // W, u % W],
                'c': gaussian_params[i]['c'][u // W, u % W]
            })
            
    # 5. Gaussian Assembly: Combine unprojected depths using deterministic union [S4].
    final_gaussians = np.vstack([g['mu'] for g in gaussians_3d])
    return final_gaussians, gaussian_params

# Helper functions for unspecified internal details [G]
def extract_transformer_features(image):
    # Standard transformer encoder operations [G]
    return np.zeros_like(image)

def warp_features(feature_map, cam_from, cam_to, depth_hypothesis):
    # Project to 3D, transform, project back to target view [G]
    return np.zeros_like(feature_map)

def predict_unet_parameters(input_tensor):
    # 2D U-Net with cross-view attention [S4]
    return np.zeros((H, W)), np.zeros((H, W)), np.zeros((H, W, 3)), np.zeros((H, W, 3))

def unproject_3d(u_coords, depth, K, T):
    # Inverse projection: x = K^-1 * [u; 1] * depth, then apply T [G]
    return np.zeros((3, H, W))
```

**Parameters:**
*   **Number of Views ($K$):** Typically 2 or more. The method is designed for sparse inputs [S4].
*   **Resolution ($H \times W$):** Standard image resolution (e.g., 256x256) [S3].
*   **Depth Hypotheses ($d_k$):** Discrete depth values used for plane sweeping [S3].
*   **Loss Function:** Mean Squared Error (MSE) between rendered and ground truth images [S5].

**Edge Cases and Pitfalls:**
*   **Single-View Input:** Single-view reconstruction is ill-posed and ambiguous for general scenes. MVSplat avoids this by requiring multi-view inputs [S4].
*   **Depth Ambiguity:** Predicting probabilistic depth distributions solely from image features (as in pixelSplat) is ambiguous and unreliable, leading to noisy geometry artifacts. MVSplat mitigates this by using a cost volume for feature matching [S4].

## Subtopics

### [Sparse Input Reconstruction via Generalizability](11788-sparse-input-reconstruction-via-generalizability.md)
Methods that leverage learned priors to reconstruct 3D scenes from very few views, prioritizing speed and cross-scene generalization over per-scene optimization.

### [VolSplat Architecture and Training Pipeline](13066-volsplat-architecture-and-training-pipeline.md)
A feed-forward 3DGS framework that lifts 2D features into a sparse 3D voxel grid via plane-sweep depth prediction, predicting exactly one Gaussian primitive per occupied voxel.

## Operating characteristics
*   **Time Complexity:** Inference is a single forward pass through the network, making it significantly faster than iterative optimization methods [S2, unofficial][S4]. MVSplat achieves 22 fps inference speed on RealEstate10K and ACID benchmarks [S4].
*   **Memory Complexity:** Uses 10x fewer parameters than pixelSplat [S4]. On RealEstate10K with 2 context views, 3 target views, and 256x256 resolution, it consumes 1.18 GiB of GPU memory [S3].
*   **Performance:** On RealEstate10K with 2 context views and 3 target views, MVSplat achieves PSNR 26.78, SSIM 0.881, and LPIPS 0.119 [S3]. Model-stage latency is 37.63 ms, with a throughput of 26.57 scenes per second. Rendering-only throughput (rFPS) is 871.21 [S3].
*   **Strengths:** Fast feed-forward inference, high cross-dataset generalization, better geometry quality than probabilistic depth methods, and no need for ground truth depth supervision [S4].
*   **Limitations:** Requires known camera poses. Single-view reconstruction is not supported [S4].

## Background
MVSplat was introduced in [S4]. It builds upon PixelSplat [S1] by incorporating multi-view feature extraction through transformers and cost volumes, processed by a U-Net. The method was developed to address the limitations of probabilistic depth prediction in feed-forward Gaussian splatting, offering a more robust and efficient alternative for sparse-view reconstruction [S4]. It is trained on large-scale datasets like RealEstate10K and CO3Dv2 [S4, S5].

## Sources
[S1] From Volume Rendering to 3D Gaussian Splatting: Theory and Applications, https://doi.org/10.1109/sibgrapi67909.2025.11223276, fetched 2026-10-26
[S2] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
[S3] Gaussian Splatting for real-time scene reconstruction: Methods, systems, and trade-offs, https://doi.org/10.1016/j.patcog.2026.115120, fetched 2026-10-26
[S4] MVSplat: Efficient 3D Gaussian Splatting from Sparse Multi-view Images, https://doi.org/10.1007/978-3-031-72664-4_21, fetched 2026-10-26
[S5] Lightplane: Highly-Scalable Components for Neural 3D Fields, https://doi.org/10.1109/3dv66043.2025.00058, fetched 2026-10-29
