# Editable Gaussian Representation

Also called: Editable Gaussian, iVR-GS Gaussian, iVR-GS Editable Gaussian Training

## Overview
Editable Gaussian Representation extends 3D Gaussian Splatting by augmenting primitives with shading attributes (ambient, diffuse, specular coefficients, shininess, and offset color) to enable explicit, real-time editing of color, lighting magnitude, and lighting direction in volume visualization scenes [S1, S2]. It distinguishes itself from standard differentiable rendering by decoupling the base appearance (palette color) from view-dependent shading effects, allowing users to modify scene aesthetics without retraining the underlying geometry [S1, S2].

## How it works
**Inputs and Outputs:**
*   **Input:** Multi-view images of a volume visualization scene; semantic segmentation masks (optional, for composability) [S1, S2].
*   **Output:** A set of $N$ editable Gaussian primitives, each defined by geometry and shading attributes, representing the scene [S1, S2].

**Data Structures:**
Each $i$-th Gaussian primitive stores the following attributes [S1, S2]:
*   Mean position $\mu_i \in \mathbb{R}^3$ [S1, S2]
*   Scale $s_i \in \mathbb{R}^3$ [S1, S2]
*   Rotation quaternion $q_i \in \mathbb{R}^4$ [S1, S2]
*   Opacity $o_i \in \mathbb{R}$ [S1, S2]
*   Normal vector $n_i \in \mathbb{R}^3$ [S1, S2]
*   Offset color $\Delta c_i \in \mathbb{R}^3$ [S1]
*   Ambient coefficient $k_{a,i} \in \mathbb{R}$ [S1]
*   Diffuse coefficient $k_{d,i} \in \mathbb{R}$ [S1]
*   Specular coefficient $k_{s,i} \in \mathbb{R}$ [S1]
*   Shininess $\beta_i \in \mathbb{R}$ [S1]

A global **Palette Color** $c_p \in \mathbb{R}^3$ is shared by all Gaussians within a basic scene [S1, S2].

**Training Procedure:**
1.  **Initialization:** Start with an original 3DGS model and add the normal attribute $n$ to each Gaussian [S1].
2.  **Palette Color Initialization:** Set $c_p$ to the mean color value of all input multi-view training images [S1, S2]. Freeze $c_p$ during training [S1, S2].
3.  **Optimization:** Optimize all geometry and shading attributes to minimize rendering loss against multi-view images [S1, S2].
    *   **Base Loss:** Use the same loss functions as base 3DGS (e.g., L1 color loss, D-SSIM) [S2].
    *   **Opacity Regularization:** Apply L1 regularization on opacity $o$ to encourage low opacity values, neutralizing the tendency to use excessive Gaussians for compact surfaces due to normal-dependent color calculation [S2].
    *   **Offset Color Sparsity:** Apply L1 sparsity regularization on the rendered offset color map $\Delta C$ to prevent excessive color shifts from the palette [S1, S2].
        $$ L_{\text{offset}} = \left\| \Delta C \right\|_1 $$
        Where the rendered offset color map is:
        $$ \Delta C = \sum_{i \in N} T_i \alpha_i \Delta c_i $$
        Here, $N$ is the set of Gaussians along the ray, $T_i$ is the transmittance, and $\alpha_i$ is the alpha value (Gaussian weight $\times$ opacity $o_i$) [S1, S2].
    *   **Shading Smoothness:** Apply bilateral smoothness regularization to shading attributes $\{k_a, k_d, k_s, \beta\}$ to ensure smooth transitions in uniform-color regions [S1, S2]. For the ambient coefficient map $K_a$:
        $$ K_a = \sum_{i \in N} T_i \alpha_i k_{a,i} $$
        The regularization term is:
        $$ L_{\text{smooth}} = \|\nabla K_a\| \exp(-\|\nabla c_{\text{GT}}\|) $$
        Where $c_{\text{GT}}$ is the ground-truth color of the multi-view image [S2]. Similar terms are applied for $k_d, k_s, \beta$ [S2].
4.  **Pruning:** Periodically remove Gaussians with low opacity to reduce model size, similar to base 3DGS [S2].

**Rendering:**
The color $c$ of a voxel/ray is computed using the Blinn-Phong reflection model [S1]:
$$ c = c_p + \Delta c $$
Where $\Delta c$ is the view-dependent color calculated from the shading attributes and the normal $n$ [S1]. The final alpha compositing follows the standard 3DGS order [S1]:
$$ C = \sum_{i \in N} c_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j) $$

**Inference and Editing:**
After training, the scene can be edited by modifying specific attributes [S1]:
1.  **Color Edit:** Replace the global palette color $c_p$ with a user-desired color $c'_p$ [S1].
2.  **Opacity Edit:** Scale the opacity term $o$ of the Gaussians [S1].
3.  **Light Magnitude Edit:** Adjust the coefficients $k_a, k_d, k_s$ and $\beta$ [S1].
4.  **Light Direction Edit:** Modify the normal $n$ of each Gaussian primitive to change the view-dependent shading according to the Blinn-Phong equations [S1].

**Composability:**
Multiple basic iVR-GS models (representing semantic components) can be composed by concatenating their Gaussian parameters [S1]. Vector Quantization (VQ) may be applied to compress each basic model before composition to manage size growth [S2].

## Subtopics

### [Text-Driven Gaussian Editing](11107-text-driven-gaussian-editing.md)
Text-Driven Gaussian Editing modifies the appearance of volume visualization scenes represented by textured Gaussian primitives using natural language text prompts, while preserving the underlying geometry and lighting. It distinguishes itself from iterative baseline methods by employing a one-time update strategy that applies image-to-image (IP2P) editing only once on a small subset of multi-view images, significantly reducing editing time.

### iVR-GS Inference and Editing
A method to edit color, opacity, light magnitude, and light direction of a scene represented by editable Gaussians [S1]. It enables these edits by replacing the palette color $c_p$, scaling opacity $o$, adjusting shading coefficients $\{k_a, k_d, k_s, \beta\}$, and modifying normals $n$ to follow Blinn-Phong equations [S1].

## Operating characteristics
*   **Time Complexity:** Training time is increased compared to base 3DGS due to the optimization of additional shading attributes and regularization terms [S1, S2]. Inference and editing are real-time, as they involve simple attribute replacements or scaling without re-optimization [S1].
*   **Memory Complexity:** Model size is larger than base 3DGS due to the storage of normal vectors and shading attributes per Gaussian [S1, S2]. Periodic pruning of low-opacity Gaussians helps mitigate this [S2]. Vector Quantization can be used to further compress the model [S2].
*   **Strengths:** Enables explicit, real-time editing of color and lighting without retraining; supports composability of semantic components; preserves geometry during appearance edits [S1, S2].
*   **Limitations:** Requires multi-view input for training; editing light direction relies on the accuracy of the learned normal attributes [S1]; model size can grow with the number of composited scenes [S2].
*   **When to use:** When interactive editing of appearance and lighting in volume visualization scenes is required, and the scene can be represented by Gaussian primitives [S1, S2].

## Background
Editable Gaussian Representation was introduced in the iVR-GS (Inverse Volume Rendering via Gaussian Splatting) framework [S2]. It was developed to address the limitations of standard 3DGS in volume visualization, where explicit control over lighting and color is often required for exploratory analysis [S1, S2]. The method builds on the original 3DGS by adding shading attributes and optimizing them with specific regularizations to ensure stable and editable representations [S1, S2]. It is primarily used in the context of Natural Language Interaction for Volume Visualization (NLI4VolVis) [S1].

## Sources
[S1] NLI4VolVis: Natural Language Interaction for Volume Visualization via LLM Multi-Agents and Editable 3D Gaussian Splatting., https://doi.org/10.1109/tvcg.2025.3633888, fetched 2026-10-26
[S2] iVR-GS: Inverse Volume Rendering for Explorable Visualization via Editable 3D Gaussian Splatting., https://doi.org/10.1109/tvcg.2025.3567121, fetched 2026-10-26
