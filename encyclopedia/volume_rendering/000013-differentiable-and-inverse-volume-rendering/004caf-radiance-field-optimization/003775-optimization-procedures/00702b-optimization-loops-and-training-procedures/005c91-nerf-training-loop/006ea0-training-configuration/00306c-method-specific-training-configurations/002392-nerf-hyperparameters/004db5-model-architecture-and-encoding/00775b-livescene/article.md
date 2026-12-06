# LiveScene


## Overview
LiveScene is a scene-level language-embedded interactive radiance field that efficiently reconstructs and controls multiple objects in complex physical scenes by decomposing the interactive scene into local deformable fields and using interaction-aware language embedding [S1, unofficial]. It solves the challenge of inaccurate interactive motion recovery and language grounding in scenes with topology changes, where static fields fail [S1, unofficial]. Unlike methods that jointly model spatial coordinates and all interaction variables, LiveScene compresses high-dimensional interaction spaces into compact 4D feature planes, reducing memory consumption while enabling independent control of individual objects [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A monocular video of a scene with $\alpha$ interactive articulated objects; control variables $\kappa = [\kappa_1, \kappa_2, ..., \kappa_\alpha]$ indicating object motion states for each object; camera poses for each frame [S1, unofficial].
*   **Outputs:** Rendered RGB images, language embeddings for object localization, and scene properties (density, color) for novel view synthesis [S1, unofficial].

**Data Structures:**
*   **Local Deformable Fields:** The scene is decomposed into disjoint regions $R_i$, each containing a local 4D deformable field [S1, unofficial]. These fields are stored as multi-scale feature planes [S1, unofficial].
*   **Interaction Variables ($\kappa$):** A vector $\kappa \in \mathbb{R}^\alpha$ where each element $\kappa_i$ corresponds to the motion state of the $i$-th object [S1, unofficial].
*   **Sampling Point ($p$):** A point in the $(3+\alpha)$-dimensional interactive space, defined as $p = [x|\kappa] \in \mathbb{R}^{3+\alpha}$, where $x \in \mathbb{R}^3$ is the 3D spatial position and $\kappa \in \mathbb{R}^\alpha$ are the interaction variables [S1, unofficial].

**Method Steps:**

1.  **Interactive Space Modeling:**
    Define the scene representation as a high-dimensional function [S1, unofficial]:
    $$ y = \rho(x, \kappa, H; \theta) $$
    where $y$ is the scene property (color, probability, or language embedding), $x \in \mathbb{R}^3$ are spatial coordinates, $\kappa \in \mathbb{R}^\alpha$ are control variables, $H$ represents optional additional parameters (e.g., view direction), and $\theta$ stores the scene information [S1, unofficial].

2.  **Multi-scale Interactive Ray Sampling:**
    To project the high-dimensional interaction features into a compact 4-dimensional space $\mathbb{R}^4$, LiveScene uses a ray sampling strategy [S1, unofficial]. A ray $r(t)$ is defined in the $(3+\alpha)$-dimensional space [S1, unofficial]:
    $$ r(t) = [o_x|o_\kappa] + t [d_x|d_\kappa] $$
    where $o_x \in \mathbb{R}^3$ and $d_x \in \mathbb{R}^3$ are the origin and direction in spatial coordinates, and $o_\kappa \in \mathbb{R}^\alpha$ and $d_\kappa \in \mathbb{R}^\alpha$ are the origin and direction in interaction variable space [S1, unofficial]. The ray intersects the interaction region at a point $p = [x|\kappa]$ [S1, unofficial].

3.  **Feature Retrieval via Probability Maximization:**
    For a given intersection point $p$, deformable features are retrieved from the corresponding local 4D deformable field by maximizing the sampling probability $P$ [S1, unofficial]. The optimal sampling point $p_u$ is determined by [S1, unofficial]:
    $$ p_u = [x|\kappa(u)] $$
    $$ u = \arg \max_i \{P_i\} $$
    $$ P_i = \Theta(\kappa, \theta) $$
    where $P_i$ is the probability feature associated with the $i$-th local field, and $\Theta$ is a function mapping interaction variables and scene parameters to probabilities [S1, unofficial]. This effectively projects the high-dimensional features into a compact 4D space [S1, unofficial].

4.  **Interaction-Aware Language Embedding:**
    LiveScene generates varying language embeddings to localize and control objects under arbitrary states [S1, unofficial]. This allows natural language control even when scene topology changes (e.g., a cabinet opening), addressing the failure of static language fields like LERF [S1, unofficial].

**Parameters:**
*   $\alpha$: The number of interactive objects in the scene [S1, unofficial].
*   $\kappa$: Control variable vector of size $\alpha$ [S1, unofficial].
*   Model Parameters: The total model size is constant at 39M parameters, regardless of scene complexity [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def vec_add(a, b):
    return [a[i] + b[i] for i in range(len(a))]

def vec_mul(s, v):
    return [s * v[i] for i in range(len(v))]

def render_live_scene(ray_origin_spatial, ray_direction_spatial, 
                      ray_origin_interaction, ray_direction_interaction,
                      scene_params, num_samples):
    """
    Renders a frame using LiveScene's multi-scale interactive ray sampling.
    """
    alpha = len(ray_origin_interaction[0])
    N = len(ray_origin_spatial)
    accumulated_color = [0.0, 0.0, 0.0]
    accumulated_alpha = 0.0
    accumulated_lang_emb = [0.0] * 128

    for i in range(N):
        origin_3pa = vec_add(ray_origin_spatial[i], ray_origin_interaction[i])
        direction_3pa = vec_add(ray_direction_spatial[i], ray_direction_interaction[i])

        t_vals = [(k + 0.5) / num_samples for k in range(num_samples)]

        for t in t_vals:
            x = vec_add(origin_3pa[:3], vec_mul(t, direction_3pa[:3]))
            kappa_ray = vec_add(origin_3pa[3:], vec_mul(t, direction_3pa[3:]))

            best_kappa = kappa_ray
            max_prob = -1.0
            best_local_field = None

            for k_idx in range(len(scene_params.local_fields)):
                prob = compute_probability(kappa_ray, scene_params.theta)
                if prob > max_prob:
                    max_prob = prob
                    best_kappa = kappa_ray
                    best_local_field = scene_params.local_fields[k_idx]

            features = best_local_field.query(x, best_kappa, scene_params.theta)
            color, lang_emb, sigma = decode_features(features)

            weight = sigma * math.exp(-accumulated_alpha * sigma)
            accumulated_color = [accumulated_color[j] + weight * color[j] for j in range(3)]
            accumulated_alpha += weight
            accumulated_lang_emb = [accumulated_lang_emb[j] + weight * lang_emb[j] for j in range(128)]

    return accumulated_color, accumulated_lang_emb

def compute_probability(kappa, theta):
    """Computes sampling probability P_i = Theta(kappa, theta)."""
    # [G] The exact form of Theta is not specified in the sources.
    # Standard implementation uses a learned MLP or softmax over object affinities.
    return 1.0

def decode_features(features):
    """Decodes features to color, language embedding, and density."""
    # [G] The sources do not specify the exact decoding MLP for LiveScene.
    # Standard radiance fields use a small MLP to predict RGB, sigma, and language features.
    return [0.0, 0.0, 0.0], [0.0] * 128, 0.0
```

**Edge Cases and Pitfalls:**
*   **Topology Changes:** Static language embeddings fail when scene topology changes (e.g., opening a cabinet) [S1, unofficial].
*   **High-Dimensional Space:** The $(3+\alpha)$-dimensional space can be memory-intensive [S1, unofficial].
*   **Precision:** The projection from $(3+\alpha)$ to 4 dimensions requires careful handling to preserve interaction semantics [S1, unofficial].

## Subtopics

### Multi-scale Interaction Space Factorization
Decomposes the scene into local deformable fields to compress high-dimensional interaction spaces [S1, unofficial]. Chosen when memory efficiency and independent object control are required [S1, unofficial]. [Link](14964-suds.md) (SUDS uses similar factorization concepts for dynamic scenes).

### Interaction-Aware Language Embedding
Generates varying language embeddings to localize objects under arbitrary states [S1, unofficial]. Chosen when natural language interaction with dynamic topology is needed [S1, unofficial]. [Link](18457-mlp-network-architecture.md) (Builds on standard MLP architectures but adapts them for language).

## Operating characteristics
*   **Time and Memory Complexity:** LiveScene maintains a constant model parameter size of 39M, scaling well with increasing scene complexity [S1, unofficial]. This is a significant improvement over joint modeling approaches which scale with the number of objects [S1, unofficial].
*   **Measured Performance:** Outperforms existing best methods by +9.89, +1.30, and +1.99 in PSNR on the CoNeRF Synthetic, OmniSim #challenging, and InterReal #challenging subsets, respectively [S1, unofficial]. Improves language grounding accuracy by +65.12 mIOU on the OmniSim dataset, surpassing LeRF [S1, unofficial].
*   **Strengths:** Efficient reconstruction of multiple interactive objects; handles topology changes; constant memory footprint; strong language grounding [S1, unofficial].
*   **Limitations:** Requires monocular video input; relies on control variables $\kappa$ being provided or estimated [S1, unofficial].
*   **When to Use:** When reconstructing and controlling complex physical scenes with multiple interactive objects from monocular video, especially when language-based interaction is required [S1, unofficial].
*   **When Not to Use:** For static scenes without interaction, or when high-fidelity dynamic geometry of a single object is the primary goal without language interaction [S1, unofficial].

## Background
LiveScene was introduced as the first scene-level language-embedded radiance field for physical scene rendering and control [S1, unofficial]. It addresses limitations in prior work like CoNeRF and K-Planes, which use joint modeling of spatial coordinates and all interaction variables, leading to high memory consumption [S1, unofficial]. It also improves upon LERF and OpenNeRF, which fail with topology changes induced by interactions [S1, unofficial]. The method was evaluated on two new datasets, OmniSim and InterReal, featuring 28 scenes with 70 interactive objects [S1, unofficial].

## Sources
[S1] LiveScene: Language Embedding Interactive Radiance Fields for Physical Scene Rendering and Control, https://doi.org/10.48550/arXiv.2406.16038, fetched 2026-10-29 (unofficial)
