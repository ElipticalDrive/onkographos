# Encoder-Decoder Training

Also called: Reconstruction Framework

## Overview
Encoder-Decoder Training is a method for training a pair of encoder $\theta_{enc}$ and decoder $\theta_{dec}$ to reconstruct images from latent codes embedded in a 3D representation, such as the RNR-Map [S1]. It generalizes to unseen environments by learning a mapping from 2D image features to 3D latent codes, unlike standard NeRF optimization which directly optimizes voxel or coordinate-based fields [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** An RGBD image $I_t$ and its relative pose $\Delta p_t = (\Delta x_t, \Delta y_t, \Delta \alpha_t)$ from the previous pose [S1].
*   **Output:** Reconstructed images at query poses [S1].

**Data Structures:**
*   **RNR-Map ($m$):** A grid-form map containing latent codes [S1].
*   **Latent Code ($C_t$):** A feature map of size $H \times W \times D$, where $H, W$ are image height/width and $D$ is the channel size [S1].
*   **Encoder Parameters ($\theta_{enc}$):** Network parameters for the encoder [S1].
*   **Decoder Parameters ($\theta_{dec}$):** Network parameters for the decoder [S1].

**Steps:**
1.  **Encode:** The encoder $\theta_{enc}$ encodes the input RGBD image $I_t$ into a same-sized feature map $C_t \in \mathbb{R}^{H \times W \times D}$ [S1].
2.  **Register (Embed):** The latent codes are embedded into the RNR-Map $m$ via a registration function $F_{reg}$ [S1].
    *   Mapping each pixel feature $c_{h,w} \in C_t$ to a 3D world position $[q_x, q_y, q_z]^T$ using inverse camera projection based on camera intrinsic $K$, extrinsic matrix $[R|t]$, and depth $d_{h,w}$ [S1].
    *   Aggregating features into grid cells [S1].
        $$ X_{(u,v)} = \left\{ c_{h,w} \in C_t \mid u = \left\lfloor \frac{q_x(h,w)}{s} \right\rceil, v = \left\lfloor \frac{q_y(h,w)}{s} \right\rceil \right\} $$
        where $s$ is the grid scale [S1].
    *   The value $m(u,v)$ is the mean of features in $X_{(u,v)}$ [S1]:
        $$ m(u,v) = \frac{1}{n(u,v)} \sum_{c_i \in X_{(u,v)}} c_i, \quad n(u,v) = |X_{(u,v)}| $$
        where $n(u,v)$ is the count of features in the cell [S1].
3.  **Decode:** At a query pose, the decoder $\theta_{dec}$ samples latent codes from the RNR-Map $m$ along each camera ray corresponding to each pixel and renders the corresponding images [S1].
4.  **Update:** The parameters $\theta_{enc}$ and $\theta_{dec}$ are updated to minimize the L1 loss between the rendered image and the target image [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def invert_matrix(M):
    # Standard 3x3 matrix inversion
    inv = [[0.0]*3 for _ in range(3)]
    det = (M[0][0]*(M[1][1]*M[2][2]-M[1][2]*M[2][1]) -
           M[0][1]*(M[1][0]*M[2][2]-M[1][2]*M[2][0]) +
           M[0][2]*(M[1][0]*M[2][1]-M[1][1]*M[2][0]))
    inv[0][0] = (M[1][1]*M[2][2]-M[1][2]*M[2][1])/det
    inv[0][1] = (M[0][2]*M[2][1]-M[0][1]*M[2][2])/det
    inv[0][2] = (M[0][1]*M[1][2]-M[0][2]*M[1][1])/det
    inv[1][0] = (M[1][2]*M[2][0]-M[1][0]*M[2][2])/det
    inv[1][1] = (M[0][0]*M[2][2]-M[0][2]*M[2][0])/det
    inv[1][2] = (M[0][2]*M[1][0]-M[0][0]*M[1][2])/det
    inv[2][0] = (M[1][0]*M[2][1]-M[1][1]*M[2][0])/det
    inv[2][1] = (M[0][1]*M[2][0]-M[0][0]*M[2][1])/det
    inv[2][2] = (M[0][0]*M[1][1]-M[0][1]*M[1][0])/det
    return inv

def vector_add(a, b):
    return [a[i]+b[i] for i in range(len(a))]

def vector_scale(v, s):
    return [v[i]*s for i in range(len(v))]

def encoder_decoder_training_step(I_t, p_t, K, R_t, t_t, depth_t, s, theta_enc, theta_dec, m, query_pose, target_image, lr):
    # Step 1: Encode image to latent features
    C_t = theta_enc(I_t)  # [H, W, D]
    
    # Step 2: Register (Embed) features into RNR-Map
    H, W = len(depth_t), len(depth_t[0])
    K_inv = invert_matrix(K)
    R_inv = invert_matrix(R_t)
    
    # Compute 3D world positions for each pixel using inverse camera projection
    q_xyz = [[None]*3 for _ in range(H)]
    for h in range(H):
        for w in range(W):
            p = [w, h, 1.0]
            cam = [sum(K_inv[i][j]*p[j] for j in range(3)) * depth_t[h][w] for i in range(3)]
            q_xyz[h][w] = vector_add(vector_scale([sum(R_inv[i][j]*cam[j] for j in range(3)) for i in range(3)], 1.0), vector_scale(t_t, -1.0))
    
    # Aggregate features into grid cells according to formula (2)
    m = register_features(C_t, q_xyz, s)
    
    # Step 3: Decode latent codes to render image at query pose
    rendered_image = theta_dec(m, query_pose)  # [H, W, 3]
    
    # Step 4: Compute Loss and Update parameters
    loss = compute_loss(rendered_image, target_image)
    theta_enc, theta_dec = apply_gradients(theta_enc, theta_dec, loss, lr)
    
    return rendered_image, m

def register_features(C_t, q_xyz, s):
    # Aggregates features C_t into grid m based on world coordinates q_xyz
    H, W, D = len(C_t), len(C_t[0]), len(C_t[0][0])
    grid_buckets = {}
    for h in range(H):
        for w in range(W):
            c = C_t[h][w]
            qx, qy = q_xyz[h][w][0], q_xyz[h][w][1]
            u = int(round(qx / s))
            v = int(round(qy / s))
            key = (u, v)
            if key not in grid_buckets:
                grid_buckets[key] = []
            grid_buckets[key].append(c)
    m = {}
    for key, features in grid_buckets.items():
        n = len(features)
        if n > 0:
            m[key] = [sum(c[i] for c in features)/n for i in range(D)]
        else:
            m[key] = [0.0] * D  # [G] Handle empty cells by zero-initialization
    return m

def compute_loss(rendered, target):
    return sum(abs(rendered[h][w][c] - target[h][w][c]) for h in range(len(rendered)) for w in range(len(rendered[0])) for c in range(3)) / (len(rendered)*len(rendered[0])*3)

def apply_gradients(theta_enc, theta_dec, loss, lr):
    # Standard gradient descent update
    grad_enc = gradient(loss, theta_enc)
    grad_dec = gradient(loss, theta_dec)
    theta_enc = {k: v - lr*grad_enc[k] for k, v in theta_enc.items()}
    theta_dec = {k: v - lr*grad_dec[k] for k, v in theta_dec.items()}
    return theta_enc, theta_dec
```

**Parameters:**
*   **Grid Scale ($s$):** Determines the resolution of the RNR-Map grid [S1].
*   **Loss Function:** L1 loss [S1].

**Edge Cases and Pitfalls:**
*   **Empty Grid Cells:** If no features map to a grid cell $(u,v)$, $n(u,v)=0$ [G].
*   **Pose Accumulation:** The agent determines its absolute pose $p_t$ by cumulating relative pose differences $\Delta p_t$ from a start pose $p_0 = (0,0,0)$ [S1]. Errors in relative pose estimation can lead to misalignment in the RNR-Map [S1].

## Subtopics

### [Decode-Scene](17506-decode-scene.md)
A method where the NeRF is trained in latent space but supervised by a photometric loss computed in the RGB space after decoding the rendered latent images. It uses the decoder and supervises the pipeline with RGB images while keeping the NeRF in 3D latent space. The loss is defined as:
$$ \min_{\alpha, T} L_D(\alpha, T) \triangleq \mathbb{E}_p \| x_p - D(R_\alpha(T, p)) \| $$
where $D$ represents the decoder, $R_\alpha$ is the rendering operation in latent space, and $x_p$ is the target RGB image. This ensures high-fidelity color output supervision.

### Encode-Decode-Scene
A hybrid training method that uses a weighted combination of the Encode-Scene loss ($L_E$) and Decode-Scene loss ($L_D$) to train the latent NeRF, ensuring both latent consistency and high-fidelity RGB reconstruction [S2, unofficial]. It utilizes both the encoder and decoder modules of a 3D-aware autoencoder [S2, unofficial]. The steps are: 1. Encode input images to latent space [S2, unofficial]. 2. Train Tri-Planes in latent space [S2, unofficial]. 3. Decode rendered latent images [S2, unofficial]. 4. Compute loss in RGB space or latent space, or a combination [S2, unofficial]. The optimization objective is:
$$ \min_{\alpha, T} (1-t)L_D(\alpha, T) + tL_E(\alpha, T) $$
where $t \in (0, 1)$ is a mixing coefficient [S2, unofficial]. This method combines the accelerated training of Encode-Scene with the high-fidelity color output supervision of Decode-Scene [S2, unofficial].

### Encoder Training via Synthetic Data
A method for training an encoder to predict latent codes and canonical maps using data generated from an unconditional generator, avoiding the need for ground-truth 3D meshes or hand-modeled synthetic meshes required by NOCS [S3]. The steps are: 1. Sample a minibatch of priors $z \sim N(0, I)$ [S3]. 2. Feed priors through a mapping network to obtain latent codes $w \in W$ [S3]. 3. Train the network (e.g., SegFormer with a custom regression head) to predict the canonical map and latent code $w$ from the RGB image [S3]. A key pitfall in related methods like NOCS is the requirement for ground-truth 3D meshes or hand-modeled synthetic meshes representative of the training dataset, which are not available on real datasets [S3].

## Operating characteristics
*   **Time Complexity:** The method is designed to be real-time capable, avoiding the significant time required for inference in other NeRF-based navigation methods that require rendering-based optimization [S1].
*   **Memory Complexity:** Depends on the size of the RNR-Map grid and the dimensionality of the latent codes $D$ [S1].
*   **Strengths:** Enables generalization to unseen environments using pretrained encoder and decoder [S1]. Real-time capability for visual navigation [S1].
*   **Limitations:** Autoencoding a 3D environment is not trivial compared to 2D images [S1]. Pose accumulation errors can degrade map alignment [S1].
*   **When to use:** Multi-scene visual navigation where real-time performance and generalization are required [S1].
*   **When not to use:** Single-scene high-fidelity rendering without latent constraints, or when precise absolute pose is available without accumulation [S1].

## Background
The method was proposed in the context of visual navigation using a Renderable Neural Radiance Map (RNR-Map) [S1]. It addresses the challenge of generalizing NeRF-based methods to unseen environments by treating the plenoptic function as a decoder and scene codes as latent codes with Gaussian priors, building on the NeRF as an Auto-Decoder framework [S1, Parent]. The RNR-Map is designed to contain the overall visual information of a 3D environment in a grid form [S1].

## Sources
[S1] Renderable Neural Radiance Map for Visual Navigation, https://doi.org/10.1109/cvpr52729.2023.00878, fetched 2026-10-26
[S2] Exploring 3D-aware Latent Spaces for Efficiently Learning Numerous Scenes, https://doi.org/10.48550/arXiv.2403.11678, fetched 2026-10-29 (unofficial)
[S3] Shape, Pose, and Appearance from a Single Image via Bootstrapped Radiance Field Inversion, https://doi.org/10.1109/cvpr52729.2023.00427, fetched 2026-10-26
