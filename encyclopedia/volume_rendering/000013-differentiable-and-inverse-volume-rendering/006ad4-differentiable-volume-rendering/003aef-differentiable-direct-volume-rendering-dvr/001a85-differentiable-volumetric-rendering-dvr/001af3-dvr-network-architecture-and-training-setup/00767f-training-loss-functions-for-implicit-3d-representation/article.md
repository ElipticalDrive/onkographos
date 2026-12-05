# Training Loss Functions for Implicit 3D Representation

Also called: Multi-task Loss for Implicit Surfaces, RGB, Depth, Freespace, and Occupancy Losses

## Overview
This method defines the multi-task loss function used to train implicit 3D representation networks using 2D image supervision [S1, unofficial]. It solves the problem of reconstructing 3D shape and texture from limited input by partitioning image pixels into three disjoint sets ($P_0, P_1, P_2$) based on object masks and predicted surface depths, applying specific photometric, depth, occupancy, and normal losses to each set [S1, unofficial]. It sets itself apart from sibling methods by explicitly decoupling the optimization of surface presence (occupancy) from surface appearance (RGB/depth) through targeted losses for empty space (freespace) and missing geometry (occupancy), rather than relying solely on volume rendering integrals [S1, unofficial].

## How it works

### Inputs and Outputs
*   **Inputs:** Input image $I_k$ and its binary object mask $M_k$, optional ground truth depth map $D_k$, camera parameters defining rays $\mathbf{r}$, and network parameters $\theta$ [S1, unofficial].
*   **Outputs:** Scalar loss value $\mathcal{L}(\theta)$ for backpropagation, predicted surface depth $\hat{d}$ for each pixel, predicted surface point $\hat{\mathbf{p}} = \mathbf{r}(\hat{d})$, and occupancy probability $f_\theta(\mathbf{p})$ [S1, unofficial].

### Data Structures and Network Layout
The network outputs a 4-dimensional vector at each queried point $\mathbf{p}$: one dimension for occupancy probability $f_\theta(\mathbf{p}) \in [0, 1]$ and three dimensions for texture/color (RGB) [S1, unofficial]. The combined network consists of 5 fully-connected ResNet blocks with ReLU activation [S1, unofficial]. For single-view reconstruction, an encoder network (ResNet-18) produces a 256-dimensional latent code $z$ from the input image [S1, unofficial].

### Pixel Set Partitioning
Pixels $\mathbf{u}$ on the image plane are categorized into three sets based on mask membership and predicted depth [S1, unofficial]:
1.  **$P_0$ (Inside Mask, Finite Depth):** Pixels $\mathbf{u} \in M_k$ where the occupancy network predicts a finite surface depth $\hat{d}$ [S1, unofficial].
2.  **$P_1$ (Outside Mask):** Pixels $\mathbf{u} \notin M_k$ [S1, unofficial].
3.  **$P_2$ (Inside Mask, Infinite Depth):** Pixels $\mathbf{u} \in M_k$ where the occupancy network predicts no surface (infinite depth) [S1, unofficial].

### Loss Formulas
**1. RGB Loss ($\mathcal{L}_{\text{rgb}}$)**
Applied to pixels in $P_0$ to enforce photometric consistency between input and predicted features at the surface point [S1, unofficial].
$$ \mathcal{L}_{\text{rgb}}(\theta) = \sum_{\mathbf{u} \in P_0} \|\xi(\mathbf{I})_{\mathbf{u}} - \xi(\hat{\mathbf{I}})_{\mathbf{u}}\|_1 $$
*   $\xi(\cdot)$: Feature extractor using RGB values and optionally image gradients [S1, unofficial].
*   $\|\cdot\|_1$: L1 robust error metric [S1, unofficial].
*   $\hat{\mathbf{I}}_{\mathbf{u}}$: Predicted image feature at the surface point $\hat{\mathbf{p}}$ corresponding to pixel $\mathbf{u}$ [S1, unofficial].

**2. Depth Loss ($\mathcal{L}_{\text{depth}}$)**
Applied to pixels in $P_0$ when ground truth depth $d$ is available [S1, unofficial].
$$ \mathcal{L}_{\text{depth}}(\theta) = \sum_{\mathbf{u} \in P_0} |d - \hat{d}|_1 $$
*   $d$: Ground truth depth value for pixel $\mathbf{u}$ [S1, unofficial].
*   $\hat{d}$: Predicted surface depth for pixel $\mathbf{u}$ [S1, unofficial].

**3. Freespace Loss ($\mathcal{L}_{\text{freespace}}$)**
Applied to pixels in $P_1$ to penalize spurious geometry in empty space [S1, unofficial].
$$ \mathcal{L}_{\text{freespace}}(\theta) = \sum_{\mathbf{u} \in P_1} \text{BCE}(f_\theta(\hat{\mathbf{p}}), 0) $$
*   $\text{BCE}(p, y)$: Binary Cross Entropy between prediction $p$ and target $y$ [S1, unofficial].
*   $\hat{\mathbf{p}}$: The predicted surface point $\mathbf{r}(\hat{d})$ if $\hat{d}$ is finite [S1, unofficial].
*   **Edge Case:** If no surface depth is predicted ($\hat{d}$ is infinite), apply the BCE loss to a randomly sampled point on the ray $\mathbf{r}$ instead [S1, unofficial].

**4. Occupancy Loss ($\mathcal{L}_{\text{occupancy}}$)**
Applied to pixels in $P_2$ to encourage predicting occupied space along rays that should contain geometry [S1, unofficial].
$$ \mathcal{L}_{\text{occupancy}}(\theta) = \sum_{\mathbf{u} \in P_2} \text{BCE}(f_\theta(\mathbf{r}(d_{\text{random}})), 1) $$
*   $d_{\text{random}}$: Uniformly sampled depth values along the ray $\mathbf{r}$ [S1, unofficial].
*   **Single-View/Multi-View Variants:** In single-view experiments, use the first point on the ray inside all object masks (visual hull depth) or ground truth depth instead of random sampling [S1, unofficial]. If additional depth supervision is available, use the ground truth depth [S1, unofficial].

**5. Normal Loss ($\mathcal{L}_{\text{normal}}$)**
Optional smoothness prior applied to pixels in $P_0$ [S1, unofficial].
$$ \mathcal{L}_{\text{normal}}(\theta) = \sum_{\mathbf{u} \in P_0} \|\mathbf{n}(\hat{\mathbf{p}}_{\mathbf{u}}) - \mathbf{n}(\mathbf{q}_{\mathbf{u}})\|_2 $$
*   $\mathbf{n}(\cdot)$: Normal vector at the queried point [S1, unofficial].
*   $\hat{\mathbf{p}}_{\mathbf{u}}$: Predicted surface point for pixel $\mathbf{u}$ [S1, unofficial].
*   $\mathbf{q}_{\mathbf{u}}$: A randomly sampled neighbor of $\hat{\mathbf{p}}_{\mathbf{u}}$ [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def bce_loss(pred: float, target: float) -> float:
    eps = 1e-7
    pred = max(eps, min(1 - eps, pred))
    return -(target * math.log(pred) + (1 - target) * math.log(1 - pred))

def l1_loss(a: float, b: float) -> float:
    return abs(a - b)

def extract_features(image: list, compute_gradients: bool = True) -> list:
    features = image
    if compute_gradients:
        # Standard Sobel-like gradient approximation [G]
        grad_x = [image[i+1][j] - image[i-1][j] for i in range(1, len(image)-1) for j in range(len(image[0]))]
        grad_y = [image[i][j+1] - image[i][j-1] for i in range(len(image)) for j in range(1, len(image[0])-1)]
        features = image + grad_x + grad_y
    return features

def compute_normals(occupancy_field: list, point: list) -> list:
    # Central finite differences on occupancy field [G]
    dx = 1e-3
    nx = (occupancy_field[point[0]+dx][point[1]][point[2]] - occupancy_field[point[0]-dx][point[1]][point[2]]) / (2*dx)
    ny = (occupancy_field[point[0]][point[1]+dx][point[2]] - occupancy_field[point[0]][point[1]-dx][point[2]]) / (2*dx)
    nz = (occupancy_field[point[0]][point[1]][point[2]+dx] - occupancy_field[point[0]][point[1]][point[2]-dx]) / (2*dx)
    norm = math.sqrt(nx**2 + ny**2 + nz**2)
    return [nx/norm, ny/norm, nz/norm]

def compute_training_loss(
    image: list,
    mask: list,
    gt_depth: list,
    rays: list,
    occupancy_network: callable,
    texture_network: callable,
    num_samples: int = 128,
    tau: float = 0.5
) -> float:
    H, W = len(mask), len(mask[0])
    total_loss = 0.0
    
    # 1. Sample depths along rays
    depths = [[ [rays[i][j][0] + t * (rays[i][j][1] - rays[i][j][0]) for t in [k/num_samples for k in range(1, num_samples+1)]] for j in range(W)] for i in range(H)]
    
    # 2. Query networks
    points = [[[depths[i][j][k] for k in range(num_samples)] for j in range(W)] for i in range(H)]
    occ_probs = [[[occupancy_network(points[i][j][k]) for k in range(num_samples)] for j in range(W)] for i in range(H)]
    colors = [[[texture_network(points[i][j][k]) for k in range(num_samples)] for j in range(W)] for i in range(H)]
    
    # 3. Predict surface depth (first point above threshold)
    surface_indices = [[0]*W for _ in range(H)]
    surface_points = [[None]*W for _ in range(H)]
    surface_depths = [[0.0]*W for _ in range(H)]
    for i in range(H):
        for j in range(W):
            found = False
            for k in range(num_samples):
                if occ_probs[i][j][k] > tau:
                    surface_indices[i][j] = k
                    surface_points[i][j] = points[i][j][k]
                    surface_depths[i][j] = points[i][j][k]
                    found = True
                    break
            if not found:
                surface_points[i][j] = None
                surface_depths[i][j] = float('inf')
                
    # 4. Partition pixels
    P0, P1, P2 = [], [], []
    for i in range(H):
        for j in range(W):
            if mask[i][j] > 0.5 and surface_depths[i][j] < float('inf'):
                P0.append((i, j))
            elif mask[i][j] <= 0.5:
                P1.append((i, j))
            else:
                P2.append((i, j))
                
    # 5. RGB Loss for P0
    if P0:
        feat_in = extract_features(image)
        feat_out = [extract_features(colors[i][j][surface_indices[i][j]]) for i, j in P0]
        total_loss += sum(l1_loss(feat_in[i][j], feat_out[k]) for k, (i, j) in enumerate(P0))
        
        # 6. Depth Loss for P0
        if gt_depth:
            total_loss += sum(l1_loss(gt_depth[i][j], surface_depths[i][j]) for i, j in P0)
            
            # 7. Normal Loss for P0
            normal_p = [compute_normals(occupancy_network, surface_points[i][j]) for i, j in P0]
            normal_q = [compute_normals(occupancy_network, [surface_points[i][j][0]+0.01, surface_points[i][j][1], surface_points[i][j][2]]) for i, j in P0]
            total_loss += sum(math.sqrt(sum((a-b)**2 for a, b in zip(n1, n2))) for n1, n2 in zip(normal_p, normal_q))

    # 8. Freespace Loss for P1
    if P1:
        freespace_points = []
        for i, j in P1:
            if surface_points[i][j] is not None:
                freespace_points.append(surface_points[i][j])
            else:
                # Random point on ray
                t = math.random()
                freespace_points.append([rays[i][j][0] + t * (rays[i][j][1] - rays[i][j][0])])
        total_loss += sum(bce_loss(occupancy_network(p), 0.0) for p in freespace_points)

    # 9. Occupancy Loss for P2
    if P2:
        occ_targets = [1.0] * len(P2)
        query_points = []
        for i, j in P2:
            # Single-view uses visual hull/GT depth, else random [S1, unofficial]
            if gt_depth:
                query_points.append([rays[i][j][0] + gt_depth[i][j] * (rays[i][j][1] - rays[i][j][0])])
            else:
                t = math.random()
                query_points.append([rays[i][j][0] + t * (rays[i][j][1] - rays[i][j][0])])
        total_loss += sum(bce_loss(occupancy_network(p), occ_targets[k]) for k, p in enumerate(query_points))
        
    return total_loss
```

### Parameters and Settings
*   **Batch Size:** 64 images [S1, unofficial].
*   **Pixels per Image:** 1024 random pixels sampled for loss computation [S1, unofficial].
*   **Optimizer:** Adam [S1, unofficial].
*   **Learning Rate:** $\gamma = 10^{-4}$, decreased by a factor of 5 after 750 and 1000 epochs [S1, unofficial].
*   **Sampling Accuracy:** Starts at $n=16$, increases to $n=128$ by doubling after 50, 150, and 250 thousand iterations [S1, unofficial].
*   **Occupancy Threshold ($\tau$):** 0.5 [S1, unofficial].
*   **Hardware:** Single NVIDIA V100 GPU [S1, unofficial].

### Edge Cases and Pitfalls
*   **Infinite Depth Prediction:** If the network predicts no surface (infinite depth) for a pixel in $P_0$, the RGB and Depth losses cannot be computed directly [S1, unofficial]. The method relies on $P_2$ (Occupancy Loss) to eventually pull the surface into existence [S1, unofficial].
*   **Freespace Ambiguity:** If a pixel is outside the mask ($P_1$) but the network predicts a finite depth, the Freespace Loss is applied to that predicted point [S1, unofficial]. If no depth is predicted, a random point on the ray is used to ensure empty space is penalized regardless of prediction state [S1, unofficial].
*   **Single-View vs Multi-View:** The definition of query points for Occupancy Loss changes [S1, unofficial]. Single-view uses visual hull or GT depth; multi-view may use random sampling [S1, unofficial].

## Operating characteristics

### Time and Memory Complexity
*   **Time:** Linear with respect to the number of sampled pixels ($N_p$) and the number of depth samples per ray ($n$) [S1, unofficial]. The iterative increase of $n$ from 16 to 128 increases computational cost over training time [S1, unofficial].
*   **Memory:** Depends on the batch size (64 images) and the number of samples per pixel [S1, unofficial]. The network size is moderate (5 ResNet blocks, 256-dim latent code for encoder) [S1, unofficial].

### Measured Performance
*   Trained on a single NVIDIA V100 GPU [S1, unofficial].
*   Effective with as little as one image per object [S1, unofficial].
*   Can incorporate depth information if available [S1, unofficial].

### Strengths and Limitations
*   **Strengths:** Explicitly handles empty space (Freespace Loss) and missing geometry (Occupancy Loss), providing stable training for implicit surfaces [S1, unofficial]. Works with 2D/2.5D supervision only [S1, unofficial].
*   **Limitations:** Relies on accurate object masks for $P_0$ and $P_1$ [S1, unofficial]. Performance degrades if masks are noisy [S1, unofficial]. The decoupling of occupancy and texture requires careful tuning of loss weights (not specified in sources) [S1, unofficial].

### When to Use
*   When training implicit 3D representations from 2D images without 3D ground truth [S1, unofficial].
*   When dealing with single-view or sparse multi-view inputs [S1, unofficial].
*   When depth supervision is optional but beneficial [S1, unofficial].

### When Not to Use
*   When 3D ground truth (meshes, point clouds) is available and direct 3D losses are preferred [S1, unofficial].
*   When computational resources are extremely limited and the overhead of multiple loss terms and ray sampling is prohibitive [S1, unofficial].

## Background

### Origin
The method originates from the paper "Learning Implicit 3D Representations without 3D Supervision" [S1, unofficial]. It was developed to enable the reconstruction of 3D shape and texture from 2D images by learning an implicit occupancy field and a texture field jointly [S1, unofficial].

### History and Development
The approach builds on the concept of implicit surfaces and differentiable rendering [S1, unofficial]. It specifically addresses the challenge of training such networks without explicit 3D labels by leveraging 2D image consistency and occupancy priors [S1, unofficial]. The use of distinct losses for different pixel regions ($P_0, P_1, P_2$) is a key innovation to stabilize training [S1, unofficial].

### Usage
Used in single-view and multi-view 3D reconstruction tasks, particularly in scenarios with limited supervision [S1, unofficial]. It is a core component of the training setup for the DVR Network Architecture described in the parent article [S1, unofficial].

## Sources

[S1] Learning Implicit 3D Representations without 3D Supervision, https://arxiv.org/abs/1912.07372, fetched 2026-10-27 (unofficial)
