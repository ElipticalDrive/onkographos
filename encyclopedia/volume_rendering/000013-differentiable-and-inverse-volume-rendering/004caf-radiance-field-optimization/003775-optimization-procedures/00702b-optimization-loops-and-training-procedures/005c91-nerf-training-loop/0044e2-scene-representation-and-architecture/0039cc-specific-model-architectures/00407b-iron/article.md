# IRON

Also called: Inverse Rendering by Optimizing Neural SDFs and Materials, PIR (Photometric Inverse Rendering), Photometric Inverse Rendering with Shading Cues Modeling and Surface Reflectance Regularization

## Overview
IRON is a neural inverse rendering pipeline that reconstructs high-quality 3D geometry and spatially varying materials from photometric images (multi-view images captured with a collocated flashlight and moving camera) [S1]. It outputs triangle meshes and material textures suitable for standard graphics pipelines [S1]. Unlike methods that assume fixed environmental lighting or ignore self-shadows, IRON uses a hybrid optimization scheme: it first recovers correct object topology using volumetric radiance field rendering, then refines geometry and disentangles materials from lighting using edge-aware physics-based surface rendering [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of photometric images captured with a flashlight co-located with the camera [S1].
*   **Output:** A triangle mesh and material textures (diffuse albedo, specular albedo, roughness) [S1].

**Data Structures:**
The method optimizes four Multi-Layer Perceptrons (MLPs) with positional encoding and one scalar parameter [S1]:
1.  **Neural SDF ($S_{\Theta_s}$):** Maps a 3D location $\mathbf{x}$ to a scalar SDF value $S$ and a 256D local geometric feature descriptor $\mathbf{f}$ [S1].
    *   Layout: $\mathbf{x} \in \mathbb{R}^3 \rightarrow (S \in \mathbb{R}, \mathbf{f} \in \mathbb{R}^{256})$ [S1].
2.  **Neural Diffuse Albedo ($\beta_{\Theta_\beta}$):** Maps $(\mathbf{x}, \mathbf{n}, \mathbf{n}', \mathbf{f})$ to diffuse albedo $\beta$ [S1].
    *   In Stage 1, $\mathbf{n}'$ is replaced by the view direction $-\mathbf{d}$ to treat $\beta$ as a view-dependent radiance field [S1].
    *   In Stage 2, $\mathbf{n}'$ is the surface normal $\mathbf{n}$ [S1].
3.  **Neural Specular Albedo ($\kappa_{\Theta_\kappa}$):** Maps $(\mathbf{x}, \mathbf{n}, \mathbf{f})$ to specular albedo $\kappa$ [S1].
4.  **Neural Roughness ($\alpha_{\Theta_\alpha}$):** Maps $(\mathbf{x}, \mathbf{n}, \mathbf{f})$ to roughness $\alpha$ [S1].
    *   Small values indicate shiny surfaces; large values indicate less shiny surfaces [S1].
5.  **Light Intensity ($L$):** A scalar parameter [S1].

**Numbered Steps:**
1.  **Stage 1 (Volumetric Radiance Field Rendering):** Treat $\beta_{\Theta_\beta}(\mathbf{x}, \mathbf{n}, -\mathbf{d}, \mathbf{f})$ as a view-dependent neural radiance field by substituting the view direction $-\mathbf{d}$ for the second normal input [S1]. Perform volumetric radiance field rendering of the neural SDF $S_{\Theta_s}$ and colors $\beta_{\Theta_\beta}$ [S1]. Optimize $\Theta_s$ and $\Theta_\beta$ [S1].
2.  **Stage 2 (Edge-aware Physics-based Surface Rendering):** Jointly optimize $\Theta_s$, $\Theta_\beta$, $\Theta_\kappa$, $\Theta_\alpha$, and $L$ [S1]. Use edge-aware physics-based surface rendering [S1]. Apply the edge sampling algorithm to generate unbiased gradient estimates for the neural SDF around edges [S1].

**Formulas:**
*   **Light model:** $L_i(\boldsymbol{\theta}_o; \mathbf{x}) = \frac{L}{\|\mathbf{x} - \boldsymbol{\theta}_o\|^2}$, where $L$ is light intensity, $\mathbf{x}$ is surface location, and $\boldsymbol{\theta}_o$ is the light/camera position [S1].
*   **Edge sampling condition:** $\left(\frac{\mathbf{x}_t - \mathbf{o}}{\|\mathbf{x}_t - \mathbf{o}\|_2}\right)^\top \mathbf{n}_t < \delta$ [S1].
*   **Edge sampling update:** $\mathbf{x}_t \leftarrow \mathbf{x}_t + \epsilon \left(\mathbf{n}_t - \mathbf{v}(\mathbf{v}^\top \mathbf{n}_t)\right)$, where $\mathbf{v} = \frac{\mathbf{x}_t - \mathbf{o}}{\|\mathbf{x}_t - \mathbf{o}\|_2}$ is the unit vector from the camera/light origin $\mathbf{o}$ to $\mathbf{x}_t$, $\mathbf{n}_t$ is the surface normal, $\epsilon$ is step size, and $\delta$ is the threshold [S1].

**Parameters:**
*   $K$: maximum number of edge sampling steps [S1].
*   $\epsilon$: step size for edge sampling [S1].
*   $\delta$: threshold for edge detection [S1].
*   Typical values: Not given in the sources.

**Edge Cases and Pitfalls:**
*   Skipping Stage 1 causes optimization to frequently diverge or get stuck in local minima with incorrect topology, unless object segmentation masks are provided [S1].
*   The original IRON assumes ideal collocated camera-lighting, neglecting self-shadows and inter-reflections, which can lead to inaccuracies in diffuse albedo estimation for concave regions [S2].
*   Division by zero occurs if $\mathbf{x}_t = \mathbf{o}$ in the edge sampling algorithm [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def norm(v):
    return (v[0]**2 + v[1]**2 + v[2]**2)**0.5

def locate_edge_points(x_hat, o, n_t, K, epsilon, delta):
    """
    Locate edge points for neural SDF.
    
    Inputs:
    x_hat: ray-surface intersection point
    o: camera/light origin
    n_t: surface normal at x_hat
    K: max number of steps
    epsilon: step size
    delta: threshold for edge detection
    
    Output:
    edge_point: an edge point or None (NOT FOUND)
    """
    x_t = list(x_hat)
    for i in range(1, K + 1):
        vec = [x_t[j] - o[j] for j in range(3)]
        dist = norm(vec)
        if dist == 0:
            return None
        unit_vec = [vec[j] / dist for j in range(3)]
        if dot(unit_vec, n_t) < delta:
            return x_t
        else:
            proj = [n_t[j] - dot(unit_vec, n_t) * unit_vec[j] for j in range(3)]
            x_t = [x_t[j] + epsilon * proj[j] for j in range(3)]
    return None
```

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources.
*   **Measured Performance:** IRON achieves significantly better inverse rendering quality compared to prior works [S1].
*   **Scaling:** Not given in the sources.
*   **Strengths:** Produces high-quality 3D content in the format of triangle meshes and material textures; handles spatially varying materials; robust topology recovery via hybrid optimization [S1].
*   **Limitations:** Assumes opaque objects; ignores shadows and global illumination (inter-reflections) in the base formulation; sensitive to initialization (requires Stage 1) [S1].
*   **When to use:** When high-quality mesh and texture output is required from photometric images, and the scene consists of opaque objects with collocated flashlight illumination [S1].
*   **When not to use:** When self-shadows or inter-reflections are significant and cannot be ignored, or when ambient light is present [S1, S2].

## Background
IRON was proposed by Kai Zhang, Fujun Luan, Zhengqi Li, and Noah Snavely from Cornell University, Adobe Research, and Google Research [S1]. It was published in CVPR 2022 [S1]. The method addresses the third capture scenario: static scene, flashlight illumination co-located with moving camera [S1]. It builds on [Scene Representation and Architecture](11368-scene-representation-and-architecture.md) [G]. The method is used for 3D object digitization, object manipulation, and relighting [S2].

## Sources
[S1] IRON: Inverse Rendering by Optimizing Neural SDFs and Materials from Photometric Images, https://doi.org/10.1109/cvpr52688.2022.00548, fetched 2026-10-26
[S2] PIR: Photometric Inverse Rendering with Shading Cues Modeling and Surface Reflectance Regularization, https://doi.org/10.1109/3dv66043.2025.00055, fetched 2026-10-26
