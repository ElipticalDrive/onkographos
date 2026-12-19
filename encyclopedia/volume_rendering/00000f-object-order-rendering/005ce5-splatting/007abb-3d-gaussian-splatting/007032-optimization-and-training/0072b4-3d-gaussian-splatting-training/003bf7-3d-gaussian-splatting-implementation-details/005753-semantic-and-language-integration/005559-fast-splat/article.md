# FAST-Splat

Also called: Fast, Ambiguity-Free Semantic Transfer in Gaussian Splatting

## Overview
FAST-Splat is a semantic Gaussian Splatting method that directly augments each 3D Gaussian with a semantic code and uses a hash-table for disambiguation, avoiding neural fields for semantic distillation to enable fast training, rendering, and ambiguity-free object localization [S1, unofficial]. It solves the problems of slow training/rendering speeds, high memory usage, and ambiguous semantic object localization inherent in prior semantic GSplat methods [S1, unofficial]. Unlike siblings that rely on neural-field models or two-phase training, FAST-Splat uses a single-phase, neural-free approach that preserves the speed benefits of Gaussian Splatting while providing clarifying semantic labels for ambiguous user queries [S1, unofficial].

## How it works
FAST-Splat augments the standard 3D Gaussian parameter set $\Theta_i = \{x_i, q_i, s_i, \alpha_i, c_i\}$ with a semantic attribute $\beta_i \in \mathbb{R}^3$ [S1, unofficial]. The rendering of the semantic field follows the same front-to-back alpha blending equation used for color [S1, unofficial]:
$$ F_s = \sum_{i \in \mathcal{N}} f_i \alpha_i T_i $$
where $F_s$ is the rendered semantic feature, $\alpha_i$ is opacity, $T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)$ is the transmittance, and $\mathcal{N}$ is the set of sorted Gaussians overlapping the pixel [S1, unofficial]. Training involves a joint optimization of geometric, visual, and semantic attributes in a single phase [S1, unofficial].

### Inputs and Outputs
**Inputs:**
*   A dataset of RGB images $\mathcal{D}$ with known camera poses [S1, unofficial].
*   (Optional) Closed-set object detector (e.g., YOLO, DETR) for initial object lists [S1, unofficial].
*   Open-set object detector (e.g., GroundingDINO) and segmentation model (SAM-2) for dense semantic maps [S1, unofficial].
*   Pre-trained text encoder (e.g., CLIP, BERT) for open-vocabulary queries [S1, unofficial].

**Outputs:**
*   Optimized Gaussian parameters: means, covariances, opacities, spherical harmonics coefficients, and semantic codes $\beta$ [S1, unofficial].
*   Affine transformation matrix $W$ [S1, unofficial].
*   Hash-table of identified object classes [S1, unofficial].
*   Rendered semantic feature maps and probability distributions over the hash-table entries [S1, unofficial].

### Data Structures
*   **Gaussian Attributes:** Each Gaussian $i$ stores $\beta_i \in \mathbb{R}^3$, a 3-dimensional semantic code associated with its semantic identity [S1, unofficial].
*   **Hash-Table:** A dictionary mapping identified object classes (from detectors) to unique indices. Size $N$ corresponds to the number of detected object classes [S1, unofficial].
*   **Affine Transformation:** A learnable matrix $W$ used to map $\beta$ to the $N$-dimensional space of the hash-table [S1, unofficial].

### Parameters
*   $\lambda \in [0, 1]$: Weighting parameter balancing the L1-loss term and the differentiable structural similarity index measure (D-SSIM) loss term in the Gaussian Splatting loss [S1, unofficial].
*   $\gamma_p$: Weight associated with pixel $p$ in the cross-entropy loss, where pixels with an "undetected" class label are assigned lower weights for stability [S1, unofficial].

### Steps
1.  **Initialization:** Initialize the Gaussian Splatting model (means, covariances, opacities, SH parameters) from a sparse point cloud obtained via structure-from-motion [S1, unofficial]. Initialize semantic codes $\beta_i$ and affine transformation $W$ [S1, unofficial].
2.  **Semantic Map Generation:**
    *   Feed images into an object detector (e.g., YOLO, DETR, Efficient DETR) to generate object lists and bounding boxes [S1, unofficial].
    *   Generate dense semantic maps using SAM-2, passing each object class and its bounding box [S1, unofficial].
    *   Maintain a dictionary (hash-table) of identified objects [S1, unofficial].
    *   Augment object classes with an undetected class label and assign lower weights to pixels with this label [S1, unofficial].
3.  **Joint Optimization:**
    *   Render RGB images and semantic feature maps using differentiable tile-based rasterization for given camera poses [S1, unofficial].
    *   Predict semantic class of each ellipsoid by applying an affine transformation $W$ to semantic attribute $\beta$, mapping $\beta$ to an $N$-dimensional space ($N$ = dictionary size), then applying softmax [S1, unofficial].
    *   Compute the total loss $L_{sgs} = L_{gs} + L_{ce}$ [S1, unofficial].
    *   Optimize all attributes (geometric, visual, and semantic $\beta$) and $W$ in a single phase using gradient descent with the Adam optimizer [S1, unofficial].
4.  **Open-Vocabulary Querying (Runtime):**
    *   Pre-compute text embeddings $\theta_d$ for dictionary entries using a pre-trained text encoder (e.g., CLIP, BERT) without fine-tuning [S1, unofficial].
    *   Compute text embedding $\theta_q$ for the user's natural-language prompt using the pre-trained text encoder [S1, unofficial].
    *   Compute relevancy score as pairwise softmax between cosine-similarity values of dictionary embeddings $\theta_d$ and query embedding $\theta_q$ (positive) plus canonical negative embeddings [S1, unofficial].
    *   Designate entries exceeding a relevancy score threshold as similar to the query [S1, unofficial].
    *   Map these entries to pixels in the rendered feature map using the softmax probability distribution [S1, unofficial].
    *   Assign a label to each pixel by taking the maximum probability value, or use alternative techniques like conformal prediction [S1, unofficial].

### Formulas
**Gaussian Splatting Loss:**
$$ L_{gs} = (1 - \lambda) \sum_{I \in \mathcal{D}} ||I - \hat{I}|| + \lambda L_{D-SSIM} $$
where $I$ and $\hat{I}$ denote the ground-truth and predicted RGB image, respectively [S1, unofficial].

**Total Loss:**
$$ L_{sgs} = L_{gs} + L_{ce} $$
where $L_{ce}$ is the multi-class cross-entropy loss [S1, unofficial].

**Cross-Entropy Loss:**
$$ L_{ce} = - \sum_{I \in \mathcal{D}} \frac{1}{|T|} \sum_{p \in T} \gamma_p \log \frac{\exp(F_{I,p,c})}{\sum_{j=1}^{N} \exp(F_{I,p,j})} $$
where $T$ is the set of all indices of pixels in the rendered feature map $F_I$ associated with image $I$, $c$ denotes the true class of the pixel, and $\gamma_p$ represents the weight associated with pixel $p$ [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def initialize_gaussians(point_cloud):
    """Initialize Gaussian parameters from sparse point cloud."""
    means = point_cloud.positions
    # Covariances are typically derived from point cloud normals and scales [G]
    covariances = torch.eye(3).unsqueeze(0).repeat(means.shape[0], 1, 1)
    opacities = torch.ones_like(means[..., 0:1])
    sh_coeffs = torch.zeros((means.shape[0], 16, 3))
    beta = torch.zeros((means.shape[0], 3))
    W = torch.eye(3)
    return means, covariances, opacities, sh_coeffs, beta, W

def generate_semantic_maps(images, detector, segmenter):
    """Generate dense semantic maps and update hash table."""
    hash_table = {}
    semantic_maps = []
    for image in images:
        height, width = image.shape[:2]
        image_valid_mask = torch.ones(height, width, dtype=bool)
        dense_map = torch.zeros((height, width), dtype=torch.long)
        
        objects, boxes = detector(image)
        for obj, box in zip(objects, boxes):
            seg_mask = segmenter(image, box)
            if obj not in hash_table:
                hash_table[obj] = len(hash_table)
            semantic_id = hash_table[obj]
            dense_map[seg_mask] = semantic_id
            
        undetected_mask = (dense_map == 0) & image_valid_mask
        undetected_id = len(hash_table) + 1
        dense_map[undetected_mask] = undetected_id
        semantic_maps.append(dense_map)
    return semantic_maps, hash_table

def render_semantic_features(means, covariances, opacities, beta, W, camera_pose, hash_table):
    """Render semantic feature map using differentiable tile-based rasterization."""
    height, width = camera_pose.resolution
    N = len(hash_table)
    semantic_features = torch.zeros((height, width, N))
    
    # Standard 3D-to-2D projection and tile-based accumulation [G]
    # projected_gaussians = project_gaussians(means, covariances, camera_pose)
    # alphas, transmittances, gaussian_indices = rasterize(projected_gaussians, camera_pose)
    # (Implementation details omitted; standard differentiable rasterizer [G])
    
    for idx in gaussian_indices:
        beta_i = beta[idx]
        z_i = torch.matmul(beta_i, W)
        probs = F.softmax(z_i, dim=0)
        
        alpha_i = alphas[idx]
        T_i = transmittances[idx]
        
        semantic_features += probs.unsqueeze(0).unsqueeze(0) * alpha_i * T_i
    return semantic_features

def compute_loss(semantic_features, semantic_maps, hash_table, undetected_id):
    """Compute cross-entropy loss."""
    loss = 0.0
    for feat_map, gt_map in zip(semantic_features, semantic_maps):
        feat_flat = feat_map.view(-1, feat_map.shape[-1])
        gt_flat = gt_map.view(-1)
        valid_mask = (gt_flat != undetected_id)
        if valid_mask.sum() == 0:
            continue
        valid_feats = feat_flat[valid_mask]
        valid_gts = gt_flat[valid_mask]
        ce_loss = F.cross_entropy(valid_feats, valid_gts, reduction='mean')
        loss += ce_loss
    return loss

def query_semantics(query_text, hash_table, text_encoder):
    """Open-vocabulary query using CLIP/BERT."""
    dict_embeddings = {obj: text_encoder.encode(obj) for obj in hash_table.keys()}
    query_embedding = text_encoder.encode(query_text)
    relevancy_scores = {}
    for obj, emb in dict_embeddings.items():
        sim = F.cosine_similarity(query_embedding, emb)
        # Pairwise softmax with negative embeddings [S1, unofficial]
        score = torch.softmax(sim, dim=0).item()
        relevancy_scores[obj] = score
    threshold = 0.5
    similar_objects = [obj for obj, score in relevancy_scores.items() if score > threshold]
    return similar_objects
```

### Edge Cases and Pitfalls
*   **Ambiguity:** Ambiguity in object localization arises when users query with semantically similar but distinct objects (e.g., 'tea' vs 'coffee machine') [S1, unofficial]. FAST-Splat resolves this by providing a clarifying semantic label [S1, unofficial].
*   **Bag-of-Words Limitation:** Vision-language foundation methods like CLIP use a bag-of-words approach for semantic similarity, which contributes to ambiguity [S1, unofficial]. FAST-Splat mitigates this via the hash-table of identified objects and explicit probability distributions over dictionary entries [S1, unofficial].
*   **Undetected Pixels:** Pixels not segmented during data pre-processing are assigned an "undetected" class label with lower weights to serve as a regularization term for stability [S1, unofficial].

## Operating characteristics
*   **Training Speed:** 6x to 8x faster than prior work [S1, unofficial].
*   **Rendering Speed:** 18x to 51x faster than prior work [S1, unofficial].
*   **GPU Memory:** Approximately 6x smaller than prior work [S1, unofficial].
*   **Performance Metrics (3D-OVS Dataset):**
    *   **Bed Scene:** mIoU: 0.933, Localization Accuracy: 0.998, Training Time: 13.96 minutes [S1, unofficial].
    *   **Covered-Desk Scene:** mIoU: 0.913, Localization Accuracy: 0.995, Training Time: 13.96 minutes [S1, unofficial].
*   **Comparison with Baselines (3D-OVS Dataset):**
    *   **Bed Scene:** LangSplat (mIoU: 0.925, Loc Acc: 0.992, Time: 79.23 min), F-3DGS (mIoU: 0.643, Loc Acc: 0.961, Time: 107.25 min) [S1, unofficial].
    *   **Covered-Desk Scene:** LangSplat (mIoU: 0.779, Loc Acc: 0.978, Time: 112.06 min), F-3DGS (mIoU: 0.678, Loc Acc: 0.895, Time: 112.06 min) [S1, unofficial].
*   **Strengths:** Fast training and rendering, low memory usage, ambiguity-free semantic localization, single-phase training [S1, unofficial].
*   **Limitations:** Relies on the quality of 2D object detectors and segmentors for initial semantic map generation; performance depends on the pre-trained text encoder for open-vocabulary queries [S1, unofficial].

## Background
FAST-Splat was introduced by Ola Shorinwa, Jiankai Sun, and Mac Schwager from Stanford University [S1, unofficial]. The paper "FAST-Splat: Fast, Ambiguity-Free Semantics Transfer in Gaussian Splatting" was published on arXiv in November 2024 (v2 in March 2025) [S1, unofficial]. It addresses the limitations of existing semantic Gaussian Splatting methods, which are slow, memory-intensive, and ambiguous [S1, unofficial]. The method builds on the explicit, sparse representation of 3D Gaussian Splatting to achieve faster training and rendering times without degrading visual fidelity [S1, unofficial].

## Sources
[S1] FAST-Splat: Fast, Ambiguity-Free Semantics Transfer in Gaussian Splatting, https://arxiv.org/abs/2411.13753v2, fetched 2026-10-26 (unofficial)
