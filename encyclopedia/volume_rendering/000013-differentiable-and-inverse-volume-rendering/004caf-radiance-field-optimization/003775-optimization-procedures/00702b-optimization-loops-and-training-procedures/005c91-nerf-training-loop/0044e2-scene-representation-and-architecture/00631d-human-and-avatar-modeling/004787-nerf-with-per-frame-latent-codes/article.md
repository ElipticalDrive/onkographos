# NeRF with Per-Frame Latent Codes

Also called: NeRFace, NeRF with Facial Expression Coefficients

## Overview
NeRF with Per-Frame Latent Codes (NeRFace) is a method for dynamic human face modeling that uses a morphable model to implicitly control a neural radiance field, enabling novel view synthesis and expression editing from monocular video [S2, S2, unofficial]. It distinguishes itself from sibling methods like [Neural Body](12176-neural-body.md) and [NeuMan](12480-neuman.md) by employing a 76-dimensional blendshape coefficient vector derived from the Face2Face tracker as the primary deformation signal, rather than skeletal graphs or local convolutional codes [S1][S2, S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Monocular video of a human face.
*   **Output:** A trained neural radiance field (MLP) parameterized by position, viewing direction, blendshape coefficients, and a latent code, capable of rendering novel views and edited expressions.

**Data Structures:**
1.  **Blendshape Coefficients ($\mathbf{b}$):** A 76-dimensional vector representing facial expression parameters, reconstructed from the Face2Face tracker [S1][S2, unofficial].
2.  **Per-Frame Latent Code ($\mathbf{z}$):** A learnable vector (dimension not specified in sources) stored per training frame [S2, unofficial].
3.  **Camera Pose ($\mathbf{c}$):** Extrinsic parameters for each training view, also reconstructed by the tracker [S2, unofficial].
4.  **Neural Radiance Field (MLP):** A multi-layer perceptron that maps 3D coordinates and conditioning vectors to density ($\sigma$) and color ($\mathbf{c}$) [S2, unofficial].

**Steps:**
1.  **Tracking:** Use the Face2Face tracker [TZS*16] to reconstruct face blendshape parameters ($\mathbf{b}$) and camera poses ($\mathbf{c}$) for all training views [S2, unofficial].
2.  **Assumption:** Assume a known static background. The radiance field stores information *only* about the face, ignoring the background [S2, unofficial].
3.  **Conditioning:** Condition the MLP on the 3D position $\mathbf{x}$, viewing direction $\mathbf{d}$, the blendshape vector $\mathbf{b}$, and the per-frame latent code $\mathbf{z}$ [S2, unofficial].
4.  **Training:** Optimize the MLP weights and the set of per-frame latent codes $\{\mathbf{z}_i\}$ to minimize the difference between rendered and ground-truth pixel colors [S2, unofficial].
5.  **Latent Code Purpose:** The latent codes $\mathbf{z}$ compensate for missing tracking information (e.g., shoulders) and tracking errors [S2, unofficial].
6.  **Inference/Editing:** To render a novel view or expression, provide the desired blendshape coefficients $\mathbf{b}'$ and camera pose $\mathbf{c}'$. The latent code $\mathbf{z}$ is typically fixed to the one learned for the specific frame or interpolated if editing across time [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Initialization
# b: 76-dim blendshape coefficients from Face2Face tracker
# c: Camera pose from Face2Face tracker
# z: Learnable latent code, initialized randomly or to zero
# MLP: Neural Radiance Field taking (x, d, b, z) -> (sigma, color)

# Training Loop
for each training image i:
    # Get tracking data
    b_i = get_blendshape_coefficients(i) # 76-dim vector
    c_i = get_camera_pose(i)
    
    # Sample rays through the face region
    for each ray r in image i:
        # Sample points along ray
        for each point p along ray:
            # Condition MLP
            sigma, color = MLP(p.position, p.direction, b_i, z_i)
            
            # Volume rendering to get pixel color
            pixel_color = volume_render(sigma, color)
            
        # Compute loss against ground truth pixel
        loss += MSE(pixel_color, ground_truth_pixel)
        
    # Update MLP weights and latent code z_i
    optimizer.step(loss)

# Inference: Render novel view with expression editing
def render_novel_view(b_new, c_new, z_fixed):
    for each ray r in new view:
        for each point p along ray:
            sigma, color = MLP(p.position, p.direction, b_new, z_fixed)
        pixel = volume_render(sigma, color)
    return pixel
```

**Parameters:**
*   **Blendshape Dimension:** 76 [S1].
*   **Latent Code Dimension:** Not given in the sources.
*   **Background:** Static and known; excluded from the radiance field [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Tracking Errors:** The method relies on the accuracy of the Face2Face tracker. Errors in blendshape estimation are partially mitigated by the latent code [S2, unofficial].
*   **Missing Geometry:** The latent code compensates for parts not tracked by Face2Face, such as the shoulders [S2, unofficial].
*   **Background:** The method assumes a static background. Dynamic backgrounds are not handled [S2, unofficial].

## Subtopics

### Neural Body
Uses skeletal deformation graphs for full-body avatars. Choose when modeling full-body motion rather than just facial expressions [12176-neural-body.md].

### NeuMan
Uses a differentiable body model for human avatars. Choose when full-body reconstruction is required [12480-neuman.md].

## Operating characteristics
*   **Time Complexity:** Training time depends on the MLP size and the number of training frames. The inclusion of per-frame latent codes increases the number of parameters to optimize [S2, unofficial].
*   **Memory Complexity:** Requires storing one latent code per training frame [S2, unofficial].
*   **Strengths:** Enables direct control over facial expressions via blendshape coefficients; allows reenactment and expression editing [S2, unofficial].
*   **Limitations:** Limited to face modeling; assumes static background; relies on external tracker (Face2Face) [S2, unofficial].
*   **When to use:** When high-fidelity facial reenactment and expression editing from monocular video are required [S2, unofficial].
*   **When not to use:** For full-body avatars, dynamic backgrounds, or scenes without a reliable face tracker [S2, unofficial].

## Background
NeRFace was introduced in December 2020 as one of the first approaches to use a morphable model to implicitly control a neural radiance field for face reenactment [S1][S2, S2, unofficial]. It builds on the baseline NeRF architecture [11368-scene-representation-and-architecture.md] and uses the Face2Face tracker [TZS*16] for pose and expression estimation [S2, unofficial]. It is a sibling to Nerfies, which also used per-frame latent codes but focused on general dynamic scenes rather than facial expressions [S1].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
