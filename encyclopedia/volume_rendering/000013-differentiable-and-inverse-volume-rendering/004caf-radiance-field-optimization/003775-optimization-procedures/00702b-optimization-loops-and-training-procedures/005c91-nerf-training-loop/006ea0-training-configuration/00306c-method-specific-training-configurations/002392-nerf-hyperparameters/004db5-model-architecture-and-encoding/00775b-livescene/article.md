# LiveScene


## Overview
LiveScene is a scene-level language-embedded interactive radiance field that efficiently reconstructs and controls multiple objects in complex physical scenes by decomposing the interactive scene into local deformable fields and using interaction-aware language embedding [S1, unofficial]. Unlike methods that jointly model spatial coordinates and all interaction variables as input, LiveScene compresses high-dimensional interaction spaces into compact 4D feature planes, reducing memory consumption while enabling independent control of individual objects [S1, unofficial]. It addresses the failure of static language embeddings (e.g., LERF, OpenNeRF) when scene topology changes due to interactions, such as a cabinet opening [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A monocular video sequence of a scene with $\alpha$ interactive articulated objects. Control variables $\kappa = [\kappa_1, \kappa_2, ..., \kappa_\alpha]$ indicating object motion states for each object are provided [S1, unofficial]. Camera poses for each frame are also given [S1, unofficial].
*   **Outputs:** Rendered images (color), interaction probabilities, and language embeddings for query points in the interactive space [S1, unofficial].

**Data Structures:**
The scene is represented by a set of local 4D deformable fields [S1, unofficial]. Each field corresponds to a disjoint region in the $(3+\alpha)$-dimensional interactive space, partitioned by hyperplanes [S1, unofficial]. These fields store features in multi-scale 4D deformable feature planes [S1, unofficial]. The model maintains a constant parameter size of 39M [S1, unofficial].

**Definitions:**
*   $\alpha$: Number of interactive objects [S1, unofficial].
*   $\mathbf{x} \in \mathbb{R}^3$: Spatial coordinates [S1, unofficial].
*   $\kappa \in \mathbb{R}^\alpha$: Control variable vector indicating object motion states [S1, unofficial].
*   $p = [\mathbf{x}|\kappa] \in \mathbb{R}^{3+\alpha}$: Sampling point in the interactive scene [S1, unofficial].
*   $H$: Optional additional parameters (e.g., view direction) [S1, unofficial].
*   $\theta$: Parameters storing scene information [S1, unofficial].
*   $y$: Scene property (color, probability, or language embedding) [S1, unofficial].

**Method Steps:**

1.  **Interactive Space Modeling:**
    Define the high-dimensional function for the non-rigidly interactive scene [S1, unofficial]:
    $$ y = \rho(\mathbf{x}, \kappa, H; \theta) $$
    where $\rho$ is the model of the representation [S1, unofficial]. The sampling point $p$ is high-dimensional and variable in topological structure [S1, unofficial].

2.  **Multi-scale Interactive Ray Sampling:**
    To project features into a compact 4-dimensional space $\mathbb{R}^4$, define a ray $r(t)$ in the $(3+\alpha)$-dimensional space [S1, unofficial]:
    $$ r(t) = [\mathbf{o}_x|\mathbf{o}_\kappa] + t [\mathbf{d}_x|\mathbf{d}_\kappa] $$
    where $\mathbf{o}_x \in \mathbb{R}^3$ and $\mathbf{d}_x \in \mathbb{R}^3$ are the spatial origin and direction, and $\mathbf{o}_\kappa \in \mathbb{R}^\alpha$ and $\mathbf{d}_\kappa \in \mathbb{R}^\alpha$ are the interaction variable origin and direction [S1, unofficial]. The ray intersects the interaction region at point $p = [\mathbf{x}|\kappa]$ [S1, unofficial].

3.  **Local Field Retrieval via Probability Maximization:**
    For a given intersection point $p$, retrieve deformable features from the corresponding local 4D deformable field by maximizing the sampling probability $P$ [S1, unofficial]. The projected sample $p_u$ is determined by [S1, unofficial]:
    $$ p_u = [\mathbf{x}|\kappa(u)] $$
    $$ u = \arg \max_i \{P_i\} $$
    $$ P_i = \Theta(\kappa, \theta) $$
    where $P_i$ is the probability feature associated with the $i$-th local deformable field, and $\Theta$ is a function mapping control variables and scene parameters to probabilities [S1, unofficial]. This factorization ensures that interaction features are projected into a compact 4D space [S1, unofficial].

4.  **Interaction-Aware Language Embedding:**
    Generate varying language embeddings to localize and control objects under arbitrary states [S1, unofficial]. Unlike static distillation of CLIP features, this method generates embeddings that adapt to the interaction state $\kappa$, allowing natural language control even when scene topology changes [S1, unofficial].

5.  **Rendering:**
    Query the retrieved local 4D deformable field at $p_u$ to obtain the scene property $y$ (color, density, or language embedding) and render the image using standard volume rendering techniques along the ray [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def livescene_render(ox, dx, o_kappa, d_kappa, alpha, theta, local_fields, num_samples, step_size):
    """
    Renders a ray through the LiveScene representation.
    
    Args:
        ox: list[float], spatial origin (3,)
        dx: list[float], spatial direction (3,)
        o_kappa: list[float], interaction origin (alpha,)
        d_kappa: list[float], interaction direction (alpha,)
        alpha: int, number of interactive objects
        theta: object, scene parameters
        local_fields: list, local 4D deformable field objects
        num_samples: int, number of points along the ray
        step_size: float, distance between samples
        
    Returns:
        color: list[float], rendered RGB color (3,)
        prob_accum: float, accumulated interaction probability
        lang_accum: list[float], accumulated language embedding
    """
    color = [0.0, 0.0, 0.0]
    prob_accum = 0.0
    lang_accum = [0.0] * 128  # Embedding dimension not specified in sources [G]
    T = 1.0
    
    for i in range(num_samples):
        t = i * step_size
        x = [ox[j] + t * dx[j] for j in range(3)]
        kappa = [o_kappa[j] + t * d_kappa[j] for j in range(alpha)]
        
        # Compute probability for each local field
        probs = []
        for field in local_fields:
            # P_i = Theta(kappa, theta). Architecture of Theta not specified in sources [G]
            p_i = compute_probability(kappa, theta, field)
            probs.append(p_i)
            
        u = max(range(len(probs)), key=lambda k: probs[k])
        best_field = local_fields[u]
        
        # Query the selected local 4D deformable field
        # p_u = [x | kappa]
        sigma = best_field.query_sigma(x, kappa)
        c = best_field.query_color(x, kappa)
        lang = best_field.query_language_embedding(x, kappa)
        
        alpha_weight = 1.0 - math.exp(-sigma * step_size)
        color = [color[j] + T * alpha_weight * c[j] for j in range(3)]
        lang_accum = [lang_accum[j] + T * alpha_weight * lang[j] for j in range(128)]
        prob_accum += T * alpha_weight * probs[u]
        T *= (1.0 - alpha_weight)
        
        if T < 1e-4:
            break
            
    return color, prob_accum, lang_accum

def compute_probability(kappa, theta, field):
    """
    Computes the interaction probability P_i for a specific local field.
    P_i = Theta(kappa, theta)
    """
    # Exact implementation of Theta not provided in sources [G]
    return theta.projection(kappa, field)
```

**Edge Cases and Pitfalls:**
*   **Topology Changes:** Static language embeddings fail when scene topology changes (e.g., cabinet opening) [S1, unofficial]. LiveScene handles this by generating varying embeddings based on $\kappa$ [S1, unofficial].
*   **High-Dimensional Space:** The $(3+\alpha)$-dimensional space is variable in topological structure [S1, unofficial]. Direct modeling is memory-intensive [S1, unofficial]. The factorization into local 4D fields reduces memory consumption and improves optimization effectiveness [S1, unofficial].
*   **Ray Sampling:** The ray definition includes interaction variables [S1, unofficial]. Incorrect sampling of $\kappa$ along the ray leads to querying the wrong local field or incorrect feature retrieval [S1, unofficial].

## Operating characteristics
*   **Memory:** Maintains a constant model parameter size of 39M, scaling well with increasing scene complexity [S1, unofficial]. This is significantly lower than joint modeling approaches like CoNeRF for complex scenes with many objects [S1, unofficial].
*   **Performance:** Achieves SOTA novel view synthesis quality [S1, unofficial]. Outperforms existing best methods by +9.89, +1.30, and +1.99 in PSNR on the CoNeRF Synthetic, OmniSim #challenging, and InterReal #challenging subsets, respectively [S1, unofficial].
*   **Language Grounding:** Improves language grounding accuracy by +65.12 mIOU on the OmniSim dataset, surpassing LeRF [S1, unofficial].
*   **Complexity:** The method decomposes the scene into local deformable fields, reducing memory consumption compared to global joint modeling [S1, unofficial].
*   **When to use:** Suitable for reconstructing and controlling multiple interactive objects in complex physical scenes from monocular video, especially when language-based interaction is required and scene topology changes [S1, unofficial].

## Background
LiveScene was introduced as the first scene-level language-embedded interactive radiance field [S1, unofficial]. It addresses challenges in inaccurate interactive motion recovery in complex scenes and the failure of prior methods (CoNeRF, K-Planes, LERF, OpenNeRF) to handle multiple objects or topology changes effectively [S1, unofficial]. The authors also introduced two datasets, OmniSim and InterReal, featuring 28 scenes with 70 interactive objects for evaluation [S1, unofficial].

## Sources
[S1] LiveScene: Language Embedding Interactive Radiance Fields for Physical Scene Rendering and Control, https://doi.org/10.48550/arXiv.2406.16038, fetched 2026-10-29 (unofficial)
