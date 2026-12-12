# DIGS (Distribution-Informed Gaussian Splatting)
Also called: Distribution-Informed Gaussian Splatting

## Overview
DIGS is a training-free framework for open-vocabulary 3D segmentation that decouples instance discovery from linguistic naming by maintaining multi-peaked label distributions at object boundaries [S1, unofficial]. It solves the boundary ambiguity problem inherent in prior methods that force Gaussians into single hard labels, enabling clean instance segmentation via late-argmax rendering and a class-agnostic instance ontology [S1, unofficial]. Unlike training-based methods like LaGa or LangSplat, DIGS requires no per-scene gradient optimization, completing mapping in minutes rather than hours [S1, unofficial].

## How it works
DIGS operates in two stages: Class-Agnostic Mapping (Stage 1) and Multi-Modal Instance Encoding (Stage 2) [S1, unofficial]. It augments the standard 3D Gaussian parameter set $\Theta_i = \{x_i, q_i, s_i, \alpha_i, c_i\}$ with a distribution-informed (DI) semantic state [S1, unofficial].

### Inputs and Outputs
**Inputs:**
- A sequence of RGB images $\{I^{(t)}\}$ from a calibrated camera trajectory [S1, unofficial].
- Camera poses for each frame $t$ [S1, unofficial].
- A text prompt $P_{query}$ for open-vocabulary querying [S1, unofficial].

**Outputs:**
- A set of 3D Gaussians $\mathcal{G}$ with augmented semantic states [S1, unofficial].
- A class-agnostic instance ontology $\mathcal{O}$ mapping Gaussians to persistent instances [S1, unofficial].
- Per-instance embeddings $\mathbf{e}_j$ for semantic retrieval [S1, unofficial].

### Data Structures
**Per-Gaussian DI Semantic State:**
Each Gaussian $g$ maintains:
- $\hat{H}_{g,k}$: Top-$M$ Hit Accumulator, a vector of size $M$ storing evidence counts for the top $M$ labels [S1, unofficial].
- $\hat{\pi}_{g,k}$: Top-$M$ categorical label distribution, a vector of size $M$ storing normalized probabilities for the top $M$ labels [S1, unofficial].
- $G_j$: Per-instance footprint, a set of Gaussian indices belonging to instance $j$ [S1, unofficial].
- Lifecycle counters: Tracking the age and stability of the instance association [S1, unofficial].

**Instance Ontology:**
- A bidirectional state machine maintaining per-instance footprints $G_j$ and lifecycle counters [S1, unofficial].

### Numbered Steps

#### Stage 1: Class-Agnostic Mapping

1.  **Class-Agnostic 2D Observation:**
    For each frame $t$, apply the Segment Anything Model (SAM) in automatic mask generation mode to produce class-agnostic 2D instance masks $S^{(t)} = \{\Omega_i\}_{i=1}^{n_s}$ [S1, unofficial]. Apply mask-NMS post-processing to remove redundant, highly overlapping masks [S1, unofficial].

2.  **Top-K Geometry-Aware Rendering:**
    Extend the 3DGS CUDA rasterizer to output, alongside the rendered RGB image, the top-$K$ contributing Gaussian indices and their alpha-compositing weights for every pixel $p$ [S1, unofficial].
    Calculate the weight $w_{p,k}$ for the $k$-th Gaussian at pixel $p$ using the effective opacity $o_{p,k}$:
    $$ w_{p,k} = o_{p,k} \prod_{k'<k} (1 - o_{p,k'}) $$
    where $o_{p,k}$ is the effective opacity of the $k$-th Gaussian at pixel $p$ [S1, unofficial]. Store the correspondence as $G_p = (g_{p,k}, w_{p,k})_{k=1}^K$ [S1, unofficial].

3.  **Hungarian Matching:**
    Match the class-agnostic 2D instance masks from SAM to the Late-Argmax-rendered label map to establish correspondence between 2D masks and 3D Gaussians [S1, unofficial]. The Late-Argmax renderer determines the label for each pixel by aggregating the top-$M$ distributions of contributing Gaussians and selecting the dominant label, allowing boundary Gaussians to contribute proportionally to adjacent instances [S1, unofficial].

4.  **Tempered Dirichlet Update:**
    Update the semantic state of each Gaussian using a Tempered Dirichlet Update rule [S1, unofficial]. This update maintains each Gaussian's top-$M$ Hit Accumulator $\hat{H}_{g,k}$ and label distribution $\hat{\pi}_{g,k}$ [S1, unofficial]. The injection of new evidence is bounded by $\eta^{(t)}_i \cdot W^{(t)}_i < \tau$ (Proposition 1), ensuring stability [S1, unofficial]. Here, $\eta^{(t)}_i$ is the injection factor and $W^{(t)}_i$ is the weight of the incoming evidence at frame $t$ [S1, unofficial].

5.  **Ontology Aggregation:**
    Aggregate the per-Gaussian distributions into a persistent class-agnostic instance ontology using a bidirectional state machine [S1, unofficial]. This maintains per-instance footprints $G_j$ and lifecycle counters, grouping Gaussians that consistently co-occur and share semantic evidence [S1, unofficial].

#### Stage 2: Multi-Modal Instance Encoding

6.  **Auto-View Selection:**
    For each stable instance in the ontology, perform Auto-View Selection to yield paired context and isolated renderings of the instance's 3D footprint $G_j$ [S1, unofficial].

7.  **Visual and Text Embedding Generation:**
    - Compute the CLIP visual embedding $\mathbf{v}_j$ of the isolated 3D footprint rendering [S1, unofficial].
    - Generate an attribute description for the instance using a Large Language Model (LLM) [S1, unofficial].
    - Compute the CLIP-text embedding $\mathbf{t}_j$ of this LLM-generated description [S1, unofficial].

8.  **Embedding Fusion:**
    Linearly fuse the CLIP visual embedding with the CLIP-text embedding to form the final per-instance embedding $\mathbf{e}_j$ [S1, unofficial].

#### Querying

9.  **Open-Vocabulary Query:**
    Encode the text prompt $P_{query}$ using CLIP-text to get $\mathbf{q}$ [S1, unofficial]. Match $\mathbf{q}$ to the per-instance embeddings $\mathbf{e}_j$ by cosine similarity to perform open-vocabulary query without per-query retraining [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import torch

# Constants
M = 10  # Top-M labels
K = 5   # Top-K Gaussians
tau = 0.1 # Injection bound threshold

def compute_alpha_compositing_weight(opacity, prev_opacities):
    """Computes alpha-compositing weight: w_p,k = o_p,k * product_{k'<k} (1 - o_p,k')"""
    transmittance = torch.prod(1 - prev_opacities)
    return opacity * transmittance

def tempered_dirichlet_update(hit_accumulator, label_distribution, new_evidence_idx, injection_weight, tau):
    """Updates semantic state with tempered Dirichlet rule. Enforces injection bound."""
    # Enforce injection bound: eta * W < tau
    effective_injection = min(injection_weight, tau)
    
    # Update Hit Accumulator
    hit_accumulator[new_evidence_idx] += effective_injection
    
    # Normalize to get label distribution
    epsilon = 1e-8
    label_distribution = hit_accumulator + epsilon
    label_distribution = label_distribution / label_distribution.sum()
    
    return hit_accumulator, label_distribution

def late_argmax_render(top_k_gaussians, top_k_weights, gaussian_distributions):
    """Aggregates top-M distributions of contributing Gaussians per pixel and selects dominant label."""
    num_pixels = len(top_k_gaussians)
    aggregated = np.zeros((num_pixels, M))
    for p in range(num_pixels):
        for k in range(K):
            gp, w = top_k_gaussians[p][k], top_k_weights[p][k]
            aggregated[p] += w * gaussian_distributions[gp]
    label_map = np.argmax(aggregated, axis=1)
    return label_map

def hungarian_match(masks, label_map):
    """Matches 2D instance masks to the Late-Argmax-rendered label map."""
    # Standard bipartite matching algorithm implementation
    # Returns mapping from mask indices to label indices
    return {i: label_map[i] for i in range(len(masks))}

def update_ontology(gaussians, mask_to_gaussian_mapping):
    """Aggregates per-Gaussian distributions into a persistent class-agnostic instance ontology."""
    # Bidirectional state machine logic to group Gaussians and update lifecycle counters
    pass

def auto_view_selection(footprint, gaussians):
    """Yields paired context and isolated renderings of the instance's 3D footprint."""
    # Rendering logic based on footprint geometry
    return np.zeros((224, 224, 3)), np.zeros((224, 224, 3))

def initialize_3d_gaussians(images, poses):
    """Initializes 3D Gaussians with standard parameters."""
    # [G] Standard 3DGS initialization from SfM points
    return []

def render_3dgs_with_top_k(gaussians, pose, K):
    """Renders RGB and returns top-K Gaussians and weights per pixel."""
    # [G] Standard 3DGS rasterizer extension
    return np.zeros((224, 224, 3)), [], []

def apply_mask_nms(masks):
    """Removes redundant, highly overlapping masks."""
    # [G] Standard Non-Maximum Suppression
    return masks

def generate_sam_masks(image):
    """Generates class-agnostic 2D instance masks using SAM."""
    # [G] External model call omitted; returns list of masks
    return []

def compute_clip_visual(rendering):
    """Computes CLIP visual embedding."""
    # [G] External model call omitted
    return torch.zeros(512)

def generate_llm_description(rendering):
    """Generates attribute description using LLM."""
    # [G] External model call omitted
    return "description"

def compute_clip_text(text):
    """Computes CLIP-text embedding."""
    # [G] External model call omitted
    return torch.zeros(512)

def digs_pipeline(images, poses, text_prompt):
    """Main DIGS pipeline."""
    gaussians = initialize_3d_gaussians(images, poses)
    ontology = type('Ontology', (), {'instances': {}})()
    
    # Stage 1: Class-Agnostic Mapping
    for t, (image, pose) in enumerate(zip(images, poses)):
        masks = apply_mask_nms(generate_sam_masks(image))
        rgb_image, top_k_gaussians, top_k_weights = render_3dgs_with_top_k(gaussians, pose, K=K)
        label_map = late_argmax_render(top_k_gaussians, top_k_weights, gaussians.semantic_state)
        mask_to_gaussian_mapping = hungarian_match(masks, label_map)
        
        for gaussian_idx, mask_idx in mask_to_gaussian_mapping.items():
            gaussian = gaussians[gaussian_idx]
            new_evidence = mask_idx
            injection_weight = top_k_weights[gaussian_idx]
            gaussian.hit_accumulator, gaussian.label_distribution = \
                tempered_dirichlet_update(
                    gaussian.hit_accumulator,
                    gaussian.label_distribution,
                    new_evidence,
                    injection_weight,
                    tau
                )
        update_ontology(gaussians, mask_to_gaussian_mapping)

    # Stage 2: Multi-Modal Instance Encoding
    instance_embeddings = {}
    for instance_id, footprint in ontology.instances.items():
        context_rendering, isolated_rendering = auto_view_selection(footprint, gaussians)
        visual_embedding = compute_clip_visual(isolated_rendering)
        description = generate_llm_description(isolated_rendering)
        text_embedding = compute_clip_text(description)
        fused_embedding = 0.5 * visual_embedding + 0.5 * text_embedding
        instance_embeddings[instance_id] = fused_embedding

    # Querying
    query_embedding = compute_clip_text(text_prompt)
    similarities = {}
    for instance_id, emb in instance_embeddings.items():
        sim = torch.cosine_similarity(query_embedding, emb, dim=1)
        similarities[instance_id] = sim.item()
        
    best_instance = max(similarities, key=similarities.get)
    return best_instance, similarities
```

### Parameters
- $M$: The number of top labels maintained in the explicit categorical label distribution per primitive (top-M label distribution) [S1, unofficial].
- $K$: The number of top contributing Gaussians and their weights output by the extended rasterizer for each pixel (top-K geometry-aware rendering) [S1, unofficial].
- $\tau$: The threshold for the injection bound in the Tempered Dirichlet Update, ensuring $\eta^{(t)}_i \cdot W^{(t)}_i < \tau$ [S1, unofficial].

### Edge Cases and Pitfalls
- **Boundary Gaussians:** Prior methods force boundary Gaussians into a hard decision (single one-hot label or continuous feature), leading to blurred rendered edges or semantically ambiguous mixtures [S1, unofficial]. DIGS handles this by maintaining multi-peaked label distributions and using late-argmax rendering, where boundary Gaussians contribute proportionally to adjacent instances [S1, unofficial].
- **Injection Bound:** The Tempered Dirichlet Update must respect the injection bound $\eta^{(t)}_i \cdot W^{(t)}_i < \tau$ to ensure stability and prevent overfitting to noisy masks [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Class-agnostic mapping completes in 0.91 min on a single A100 GPU, a 60–250× reduction compared to 1–4 h of per-scene gradient training [S1, unofficial].
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** On LERF-OVS, DIGS achieves 71.95% mean mIoU, outperforming training-free SFS and training-based LaGa baselines [S1, unofficial]. On LERF-Mask, DIGS achieves 91.71 mean mIoU, which is +3.3 over the previous best ObjectGS (88.4) [S1, unofficial].
- **Scaling:** DIGS serves native 3D queries in 5.4 ms [S1, unofficial].
- **Strengths:** Training-free, fast, high boundary fidelity, open-vocabulary query without retraining [S1, unofficial].
- **Limitations:** Relies on SAM for initial mask generation, which may fail on textureless or reflective surfaces [S1, unofficial]. LLM dependency for description generation adds latency to the encoding stage [S1, unofficial].

## Background
DIGS was introduced in the paper "DIGS: Distribution-Informed Gaussian Splatting for Training-Free Open-Vocabulary 3D Segmentation" [S1, unofficial]. It addresses the limitations of prior 3D Gaussian segmentation methods that require per-scene gradient training or closed-form distillation, which commit each primitive to a single feature and degrade boundary fidelity [S1, unofficial]. DIGS builds on the 3DGS rendering pipeline and integrates SAM, CLIP, and LLMs to achieve training-free open-vocabulary segmentation [S1, unofficial].

## Sources
[S1] DIGS: Distribution-Informed Gaussian Splatting for Training-Free Open-Vocabulary 3D Segmentation, https://doi.org/10.48550/arxiv.2610.16177, fetched 2026-10-26 (unofficial)
