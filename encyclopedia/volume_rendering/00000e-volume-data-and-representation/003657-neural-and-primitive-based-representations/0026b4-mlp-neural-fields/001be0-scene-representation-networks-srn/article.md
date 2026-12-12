# Scene Representation Networks (SRN)

Also called: Implicit Neural Scene Representations, SRN (Scene Representation Networks), Semantic Ray Neural Networks

## Overview
Scene Representation Networks (SRN) represent a continuous 3D scene as an opaque surface implicitly defined by a fully connected neural network (MLP) that maps 3D world coordinates to a feature vector [S1, S5]. Unlike [NeRF MLP Architecture](910-nerf-mlp-architecture.md) which models volumetric density and color, SRN finds the intersection of camera rays with the implicit surface and renders a single color per ray [S1, S5]. This approach enables end-to-end training from 2D images and camera poses without depth or shape supervision, supporting novel view synthesis and few-shot reconstruction [S3, unofficial][S5].

## How it works
**Inputs and Outputs:**
*   **Inputs:** 3D world coordinates $x \in \mathbb{R}^3$; for generalization, a latent embedding vector $z_j \in \mathbb{R}^k$ representing an object instance [S5].
*   **Outputs:** A feature vector $v \in \mathbb{R}^n$ representing local scene properties [S5].

**Data Structures:**
1.  **SRN:** A fully connected neural network (MLP) with weights $w \in \mathbb{R}^l$ [S5]. It implements the function $SRN: \mathbb{R}^3 \rightarrow \mathbb{R}^n$ [S5].
2.  **Hypernetwork (HN):** A neural network that maps the latent embedding $z_j$ to the SRN weights $w_j$ [S5]. It implements $HN: \mathbb{R}^k \rightarrow \mathbb{R}^l$ [S5].
3.  **RGB Renderer:** A fully connected neural network that maps the feature vector $v$ to an RGB color [S5].
4.  **Segmentation Renderer (SEG):** A fully connected neural network (optional, for semantic tasks) that maps $v$ to semantic labels [S5].

**Parameters:**
*   $w \in \mathbb{R}^l$: Weights of the SRN [S5].
*   $z_j \in \mathbb{R}^k$: Embedding vector for object instance $j$, where $k < l$ [S5].
*   $v$: Feature vector output by SRN [S5].
*   $n$: Dimension of the feature vector (Not given in the sources).
*   $l$: Dimension of the weight vector (Not given in the sources).
*   $k$: Dimension of the latent code (Not given in the sources).

**Algorithm Steps:**
1.  **Scene Encoding (Generalization):** To represent a specific object instance $j$, the hypernetwork $HN$ generates the SRN weights: $w_j = HN(z_j)$ [S5].
2.  **Ray Marching:** For a given camera ray, the algorithm marches along the ray away from the camera [S5]. At each step, the current world coordinate $x$ is queried by the SRN to obtain the feature vector $v = SRN(x)$ [S5].
3.  **Step Size Prediction:** The feature vector $v$ is translated into a step length along the ray [S5]. The sources describe this as using a recurrent neural network [S1] or simply translating the feature vector into a step length [S5]. The ray continues until an intersection with the implicit surface is found [S4, unofficial].
4.  **Surface Query:** Once the intersection point is determined, the SRN is queried one final time at this regressed intersection coordinate to obtain the final feature vector $v$ [S5].
5.  **Color Rendering:** The final feature vector $v$ is passed to the RGB Renderer (a fully connected neural network) to produce the RGB color for that point on the surface [S1, S5].
6.  **Optimization (Inference):** To reconstruct a scene from input views, the latent code $z_j$ is randomly initialized [S5]. The weights of the hypernetwork $HN$ and the differentiable renderer are frozen [S5]. The embedding $z_j$ is optimized to minimize the image reconstruction error between the rendered view and the input image [S5].

**Formulas:**
The SRN maps a world coordinate to a feature vector [S5]:
$$ SRN : \mathbb{R}^3 \rightarrow \mathbb{R}^n, \quad x \mapsto SRN(x) = v $$

The hypernetwork maps an embedding to the SRN weights [S5]:
$$ HN : \mathbb{R}^k \rightarrow \mathbb{R}^l, \quad z_j \mapsto HN(z_j) = w_j $$

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mlp_forward(x, layers):
    """Fully connected MLP forward pass. layers is a list of (weight_matrix, bias_vector) tuples."""
    h = x
    for W, b in layers:
        h = h @ W.T + b
        h = max(0, h) # ReLU activation [G]
    return h

def srn_forward(x, srn_layers):
    return mlp_forward(x, srn_layers)

def hypernetwork_forward(z, hn_layers):
    return mlp_forward(z, hn_layers)

def rgb_renderer_forward(v, rgb_layers):
    return mlp_forward(v, rgb_layers)

def ray_march(camera_origin, camera_direction, srn_layers, hn_layers, z):
    # 1. Generate SRN weights from latent embedding
    w_flat = hypernetwork_forward(z, hn_layers)
    # Reshape w_flat into srn_layers structure (implementation detail omitted)
    
    current_t = 0.0
    max_steps = 100
    step_size = 0.1  # Initial step size [G]

    for _ in range(max_steps):
        current_x = camera_origin + current_t * camera_direction
        v = srn_forward(current_x, srn_layers)

        # Translate feature vector into step length [S5]
        step_size = max(1e-4, v[0])  # Linear projection of first feature dimension [G]
        current_t += step_size

        # Stop when step size becomes negligible, indicating surface proximity [G]
        if step_size < 1e-3:
            break

    # 2. Final query at regressed intersection point
    final_x = camera_origin + current_t * camera_direction
    final_v = srn_forward(final_x, srn_layers)

    # 3. Map feature vector to RGB color
    color = rgb_renderer_forward(final_v, rgb_layers)
    return color
```

## Subtopics

### [Adaptively Placed Multi-Grid Scene Representation Network (APMGSRN)](11125-adaptively-placed-multi-grid-scene-representation-network-ap.md)
A variant using multiple spatially adaptive feature grids and learnable transformation matrices to migrate grid positions, avoiding tree traversal.

### [Multi-Decoder Scene Representation Network (MDSRN)](18687-multi-decoder-scene-representation-network-mdsrn.md)
A parameter-efficient ensemble architecture sharing a single feature grid encoder among multiple MLP decoders to quantify prediction uncertainty.

### [SRN+Linear](21186-srn-linear.md)
A semi-supervised semantic segmentation method that extracts pre-trained features from the SRN and maps them to class probabilities using a linear transformation.

### Signed Surface Approximation Network (SSAN)
SSAN is a module that creates a truncated signed distance field (TSDF) from NeRFs to enable the extraction of a unique and accurate surface and appearance [S6]. It is optimized from pretrained NeRFs, harnessing the rough 3D approximation of scene geometry learnt by the NeRF and useful priors such as rendered depths via volumetric rendering [S6]. SSAN is a neural network $\phi: \mathbb{R}^3 \rightarrow (\mathbb{R}, S^2, \mathbb{R}^8)$ that takes a 3D coordinate $x$ as input and predicts: truncated signed distance approximation $\hat{t} \in [-0.1, 0.1]$, normal $\hat{n} \in S^2$, and 8-dimensional appearance feature $\hat{f} \in [0, 1]$ [S6]. The output is defined as $[\hat{t}, \hat{n}, \hat{f}] = \phi(x)$ [S6]. An appearance network $\eta: (\mathbb{R}^8, S^2, S^2) \rightarrow \mathbb{R}^3$ takes the outgoing features $\hat{f}$, normals $\hat{n}$, and viewing direction $d \in S^2$ to produce the view-dependent RGB color $\hat{c} \in [0, 1]$ according to $\hat{c} = \eta(\hat{f}, \hat{n}, d)$ [S6].

## Operating characteristics
*   **Time and Memory Complexity:** The method relies on fully connected neural networks (MLPs) for the SRN, Hypernetwork, and Renderers [S5]. The complexity depends on the depth and width of these networks, which are not specified in the sources.
*   **Measured Performance:** SRN produces heavily smoothed geometry and texture [S1]. It captures low-frequency geometry and color variation in each scene but is unable to reproduce any fine detail [S1]. Its representational power for view synthesis is limited by selecting only a single depth and color per camera ray [S1].
*   **Strengths and Limitations:** It enables reconstruction of 3D appearance and geometry trained end-to-end from only 2D images and camera poses, without access to depth or shape supervision [S5]. It supports few-shot reconstruction and shape/appearance interpolation [S3, unofficial]. However, it is limited in capturing fine details compared to methods like Local Light Field Fusion (LLFF) [S1].
*   **When to use:** Suitable for scenes where low-frequency geometry and color variation are sufficient, or as a base for generalization across object classes using latent codes [S5].
*   **When not to use:** When fine geometric detail or high-frequency texture is required [S1].

## Background
Scene Representation Networks (SRN) were introduced by Sitzmann et al. in 2019 [S4, unofficial][S5]. They are a follow-up to DeepVoxels [S1] and are similar in architecture to DeepSDF [S4, unofficial]. SRN adds a differentiable ray marching algorithm to find the closest point of intersection of a learned implicit surface and an MLP to regress color, enabling learning from multiple posed images [S4, unofficial]. The method is primarily consisting of an MLP scene representation module, a ray-stepping LSTM module, and a pixel generator module [S3, unofficial]. It is used for novel view synthesis, few-shot reconstruction, and shape and appearance interpolation [S3, unofficial].

## Sources
[S1] NeRF: Representing scenes as neural radiance fields for view synthesis, http://www.matthewtancik.com/nerf, fetched 2026-10-27
[S2] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S3] Neural Rendering and Its Hardware Acceleration: A Review, https://doi.org/10.48550/arxiv.2402.00028, fetched 2026-10-26 (unofficial)
[S4] Neural Volume Rendering: NeRF And Beyond, https://arxiv.org/abs/2101.05204v2, fetched 2026-10-26 (unofficial)
[S5] Semantic Implicit Neural Scene Representations With Semi-Supervised Training, https://doi.org/10.1109/3dv50981.2020.00052, fetched 2026-10-26
[S6] NeRFMeshing: Distilling Neural Radiance Fields into Geometrically-Accurate 3D Meshes, https://doi.org/10.1109/3dv62453.2024.00093, fetched 2026-10-29
