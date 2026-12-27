# LiveScene


## Overview
LiveScene is a scene-level language-embedded interactive radiance field that efficiently reconstructs and controls multiple objects in complex physical scenes by decomposing the interactive scene into local deformable fields and using interaction-aware language embedding [S1, unofficial]. It solves the challenge of inaccurate interactive motion recovery and language grounding in scenes with topology changes (e.g., opening a cabinet) where static 3D fields fail [S1, unofficial]. Unlike methods that jointly model all interaction variables (e.g., CoNeRF), LiveScene factorizes the high-dimensional space into local 4D fields, reducing memory consumption while enabling independent object control [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Monocular video frames, camera poses, and control variables $\boldsymbol{\kappa} = [\kappa_1, \kappa_2, \dots, \kappa_\alpha]$ indicating the motion states of $\alpha$ interactive objects [S1, unofficial].
*   **Outputs:** Rendered RGB images, language embeddings, and interaction probabilities for novel views and arbitrary control states [S1, unofficial].

**Data Structures:**
1.  **Local Deformable Fields:** A set of disjoint regions $R_i$ in the $(3+\alpha)$-dimensional space, each containing a local 4D deformable field [S1, unofficial].
2.  **Multi-scale Feature Planes:** The 4D fields are compressed into multi-scale feature planes for storage [S1, unofficial].
3.  **Probability Map $\Theta$:** A network outputting interaction probability $P_i$ for each local field [S1, unofficial].

**Mathematical Formulation:**
The scene is modeled as a function mapping spatial coordinates $\mathbf{x} \in \mathbb{R}^3$, control variables $\boldsymbol{\kappa} \in \mathbb{R}^\alpha$, and optional parameters $\mathbf{H}$ (e.g., view direction) to scene properties $\mathbf{y}$ (color, probability, language embedding) [S1, unofficial]:
$$
\mathbf{y} = \rho(\mathbf{x}, \boldsymbol{\kappa}, \mathbf{H}; \theta)
$$
where $\theta$ stores the scene information [S1, unofficial]. The sampling point in the interactive space is $\mathbf{p} = [\mathbf{x}|\boldsymbol{\kappa}] \in \mathbb{R}^{3+\alpha}$ [S1, unofficial].

**Algorithm Steps:**
1.  **Ray Definition:** Define a ray $\mathbf{r}(t)$ in the $(3+\alpha)$-dimensional space:
    $$
    \mathbf{r}(t) = [\mathbf{o}_x|\mathbf{o}_\kappa] + t [\mathbf{d}_x|\mathbf{d}_\kappa]
    $$
    where $\mathbf{o}_x, \mathbf{d}_x \in \mathbb{R}^3$ are the spatial origin and direction, and $\mathbf{o}_\kappa, \mathbf{d}_\kappa \in \mathbb{R}^\alpha$ are the control variable origin and direction [S1, unofficial].
2.  **Intersection:** Find the intersection point $\mathbf{p} = [\mathbf{x}|\boldsymbol{\kappa}]$ where the ray intersects the interaction region [S1, unofficial].
3.  **Probability Sampling:** For the intersection point, determine the relevant local deformable field by maximizing the sampling probability $P_i$ [S1, unofficial]:
    $$
    u = \arg \max_i \{P_i\}, \quad P_i = \Theta(\boldsymbol{\kappa}, \theta)
    $$
    where $P_i$ is the probability feature for the $i$-th local field [S1, unofficial].
4.  **Feature Retrieval:** Retrieve deformable features from the corresponding local 4D deformable field for the projected sample $\mathbf{p}_u = [\mathbf{x}|\boldsymbol{\kappa}(u)]$ [S1, unofficial].
5.  **Language Embedding:** Generate interaction-aware language embeddings to localize and control objects under arbitrary states [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_interactive_ray(o_x, d_x, o_kappa, d_kappa, num_samples, theta, local_fields):
    # 1. Sample points along the (3+α)-dimensional ray
    samples = []
    for t in linspace(0.0, 1.0, num_samples):
        x = o_x + t * d_x
        kappa = o_kappa + t * d_kappa
        samples.append((x, kappa))
    
    # 2. Compute interaction probabilities for each local field
    # P_i = Θ(κ, θ)
    probabilities = []
    for i in range(len(local_fields)):
        p_i = theta_network(kappa, theta)
        probabilities.append(p_i)
    
    # 3. Select the dominant local field
    u = argmax(probabilities)
    
    # 4. Project sample to the selected 4D space
    # κ(u) selects the interaction component relevant to field u
    kappa_u = select_kappa_component(kappa, u)
    p_u = concatenate(x, kappa_u)
    
    # 5. Retrieve features from the local 4D deformable field
    # Not given in the sources for the exact feature plane query implementation
    features = query_4d_deformable_field(p_u, local_fields[u])
    
    # 6. Decode to scene properties (color, probability, language embedding)
    # Not given in the sources for the exact decoding head
    color, probability, language_embedding = decode_features(features)
    return color, probability, language_embedding
```

**Parameters:**
*   $\alpha$: Number of interactive objects.
*   Model Parameter Size: 39M [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Topology Changes:** Static language embeddings (e.g., LERF) fail when scene topology changes due to interaction (e.g., a cabinet opening) [S1, unofficial].
*   **High-Dimensional Complexity:** The $(3+\alpha)$-dimensional space is variable in topological structure, which complicates feature storage and optimization [S1, unofficial].

## Subtopics

### Multi-scale Interaction Space Factorization
Decomposes the $(3+\alpha)$-dimensional space into disjoint local 4D deformable fields using hyperplanes, compressing high-dimensional interaction features into compact storage [S1, unofficial]. It sets itself apart from joint modeling approaches (e.g., CoNeRF) by reducing memory consumption [S1, unofficial]. Choose it when reconstructing scenes with multiple independent articulated objects [S1, unofficial]. See [CoNeRF](14964-suds.md).

### Interaction-Aware Language Embedding
Generates varying language embeddings based on interaction states to localize objects, overcoming the limitations of static CLIP-based distillation [S1, unofficial]. It sets itself apart from methods like LERF and OpenNeRF by handling topology changes [S1, unofficial]. Choose it when natural language control of dynamic scene structures is required [S1, unofficial]. See [LERF](18221-view-dependent-appearance-and-lighting.md).

## Operating characteristics
*   **Memory:** Maintains a constant model parameter size of 39M, scaling well with increasing scene complexity [S1, unofficial].
*   **Performance:** Achieves SOTA novel view synthesis quality, outperforming existing methods by +9.89, +1.30, and +1.99 PSNR on CoNeRF Synthetic, OmniSim #challenging, and InterReal #challenging subsets, respectively [S1, unofficial].
*   **Language Grounding:** Improves language grounding accuracy by +65.12 mIOU on the OmniSim dataset compared to LeRF [S1, unofficial].
*   **Limitations:** Evaluated on 28 scenes with 70 interactive objects in OmniSim and InterReal datasets; performance on larger or more complex scenes is not specified [S1, unofficial].

## Background
LiveScene was introduced as the first scene-level language-embedded radiance field for physical scene rendering and control [S1, unofficial]. It addresses the limitations of prior works like CoNeRF and K-Planes, which use joint modeling of spatial and interaction variables, and LERF/OpenNeRF, which fail with topology changes [S1, unofficial]. The method was evaluated on two newly constructed datasets, OmniSim and InterReal, featuring 28 scenes with 70 interactive objects [S1, unofficial].

## Sources
[S1] LiveScene: Language Embedding Interactive Radiance Fields for Physical Scene Rendering and Control, https://doi.org/10.48550/arXiv.2406.16038, fetched 2026-10-29 (unofficial)
