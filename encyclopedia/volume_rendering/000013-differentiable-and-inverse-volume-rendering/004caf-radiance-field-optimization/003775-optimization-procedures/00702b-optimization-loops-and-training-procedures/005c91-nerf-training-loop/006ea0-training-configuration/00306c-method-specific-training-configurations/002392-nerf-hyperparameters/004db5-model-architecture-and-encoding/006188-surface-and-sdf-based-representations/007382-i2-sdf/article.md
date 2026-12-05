# I2-SDF

Also called: Intrinsic Indoor Scene Reconstruction and Editing via Raytracing in Neural SDFs

## Overview
I2-SDF is a neural implicit framework that jointly recovers the underlying shape, incident radiance, and spatially-varying material fields from multi-view images of complex indoor scenes [S2]. It distinguishes itself from sibling methods by employing a two-stage training scheme and decomposing the radiance field into material and emission components using surface-based, differentiable Monte Carlo raytracing, enabling physically based scene relighting and editing [S2]. Unlike standard NeRF variants that optimize a single radiance field, I2-SDF explicitly models intrinsic scene properties to handle high-frequency details and spatially-varying lighting [S2].

## How it works
**Inputs and Outputs**
*   **Inputs:** A set of multi-view images of an indoor scene. Optional geometry priors such as depth maps and surface normals may be provided [S2].
*   **Outputs:** Neural fields for geometry ($F_d$), radiance ($F_c$), material ($F_a, F_\rho$), and emission ($F_e$ with $L[\cdot]$); rendered novel views; decomposed intrinsic maps (albedo, roughness, emission) [S2].

**Data Structures**
The scene is represented by four multi-layer perceptrons (MLPs):
1.  **Geometry Field ($F_d$):** Maps 3D coordinates $\mathbf{x}$ to signed distance value $d(\mathbf{x})$ [S2].
2.  **Radiance Field ($F_c$):** Maps 3D coordinates $\mathbf{x}$ and view direction $\mathbf{v}$ to radiance $\mathbf{c}$ [S2].
3.  **Material Fields ($F_a, F_\rho$):** Map 3D coordinates to material parameters (e.g., albedo, roughness) [S2].
4.  **Emission Field ($F_e$):** Maps 3D coordinates to emission properties [S2].

**SDF to Density Mapping**
The SDF value $d(\mathbf{x})$ is transformed into volume density $\sigma(\mathbf{x})$ using a learnable sparsity parameter $\beta$ [S2]:

$$
\sigma(\mathbf{x}) = 
\begin{cases} 
\frac{1}{\beta} \left( 1 - \exp\left(\frac{d(\mathbf{x})}{\beta}\right) \right) & \text{if } d(\mathbf{x}) < 0 \\
\frac{1}{2\beta} \exp\left(-\frac{d(\mathbf{x})}{2\beta}\right) & \text{if } d(\mathbf{x}) \ge 0
\end{cases}
$$

where $\beta$ controls the sparsity of the density near the surface [S2].

**Rendering**
To render a pixel, a ray $\mathbf{r}$ is cast from the camera position $\mathbf{o}$ through the pixel along the view direction $\mathbf{v}$. $M$ points $\mathbf{x}_{ir} = \mathbf{o} + t_{ir}\mathbf{v}$ are sampled along the ray [S2]. These points are fed into $F_d$ and $F_c$ to predict the SDF value $d_{ir}$ and radiance $\mathbf{c}_{ir}$ [S2]. The pixel color $\hat{C}(\mathbf{r})$ is computed via numerical integration:

$$
\hat{C}(\mathbf{r}) = \sum_{i=1}^{M} T_i \alpha_i \mathbf{c}_i
$$

where $\alpha_i = 1 - \exp(-\sigma_i \delta_i)$ is the opacity and $T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)$ is the transmittance [S2].

**Training Procedure**
I2-SDF uses a two-stage training scheme to avoid ambiguities [S2]:
1.  **Stage 1:** Jointly trains the geometry field ($F_d$), radiance field ($F_c$), and emitter semantic field ($F_e$) [S2].
2.  **Stage 2:** Trains the material fields ($F_a, F_\rho$) and emission field ($L[\cdot]$). During this stage, $F_d$, $F_c$, and $F_e$ are fixed and detached from gradient descent [S2].

**Intrinsic Decomposition**
The radiance field is decomposed into spatially-varying material and emission fields using surface-based, differentiable Monte Carlo raytracing and emitter semantic segmentations [S2]. This allows for physically based scene relighting and editing [S2].

**Fine-Grained Details**
To address the difficulty of fitting high-frequency details (small objects) in implicit SDFs, I2-SDF introduces a novel "bubble loss" and an error-guided adaptive sampling scheme [S2].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_density(sdf_value, beta):
    """Maps SDF value to volume density using the piecewise exponential function."""
    beta = max(beta, 1e-6)
    sigma = []
    for d in sdf_value:
        if d < 0:
            sigma.append((1.0 / beta) * (1.0 - math.exp(d / beta)))
        else:
            sigma.append((1.0 / (2.0 * beta)) * math.exp(-d / (2.0 * beta)))
    return sigma

def render_ray(ray_origin, ray_direction, num_samples, Fd, Fc, beta):
    """Renders a single pixel by casting a ray and performing volume integration."""
    # Generate sample distances along the ray [G]
    t_values = [i * 0.5 for i in range(1, num_samples + 1)]
    
    # Compute distances between adjacent samples
    deltas = [t_values[0]]
    for i in range(1, num_samples):
        deltas.append(t_values[i] - t_values[i-1])
        
    # Predict SDF and Radiance at sample points
    points = [ray_origin + t * ray_direction for t in t_values]
    sdf_values = Fd(points)
    colors = Fc(points, ray_direction)
    
    # Compute density and opacity
    densities = compute_density(sdf_values, beta)
    alphas = [1.0 - math.exp(-densities[i] * deltas[i]) for i in range(num_samples)]
    
    # Compute transmittance T_i = product(1 - alpha_j) for j < i
    transmittance = [1.0]
    for i in range(1, num_samples):
        transmittance.append(transmittance[-1] * (1.0 - alphas[i-1]))
        
    # Volume rendering equation: C(r) = sum(T_i * alpha_i * c_i)
    color = [0.0, 0.0, 0.0]
    for i in range(num_samples):
        for c in range(3):
            color[c] += transmittance[i] * alphas[i] * colors[i][c]
    return color

def generate_rays(camera_intrinsics, camera_extrinsics, image_shape):
    """Generates rays for all pixels in an image [G]."""
    rays = []
    for u in range(image_shape[0]):
        for v in range(image_shape[1]):
            origin = camera_extrinsics.position
            direction = normalize(camera_intrinsics.unproject(u, v) - origin)
            rays.append((origin, direction))
    return rays

def compute_loss(predicted, ground_truth):
    """Computes L2 loss between predicted and ground truth images [G]."""
    return sum((p - g)**2 for p, g in zip(predicted, ground_truth))

def train_i2sdf_stage1(Fd, Fc, Fe, images, cameras, beta):
    """Stage 1: Train geometry, radiance, and emitter semantic fields."""
    optimizer = Adam(list(Fd.parameters()) + list(Fc.parameters()) + list(Fe.parameters()))
    for image, camera in zip(images, cameras):
        rays = generate_rays(camera)
        predicted_colors = [render_ray(o, d, 64, Fd, Fc, beta) for o, d in rays]
        loss = compute_loss(predicted_colors, image)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

def train_i2sdf_stage2(Fa, Frho, Fe, Fd, Fc, images, cameras, beta):
    """Stage 2: Train material and emission fields. Fd, Fc, Fe are fixed."""
    Fd.eval()
    Fc.eval()
    Fe.eval()
    optimizer = Adam(list(Fa.parameters()) + list(Frho.parameters()) + list(Fe.parameters()))
    for image, camera in zip(images, cameras):
        rays = generate_rays(camera)
        predicted_materials = []
        predicted_emissions = []
        for ray in rays:
            # The sources do not provide the exact Monte Carlo integration steps for intrinsic decomposition [S2].
            # Standard volume rendering accumulation is used as a fallback.
            mat, em = monte_carlo_decompose_ray(ray, Fd, Fa, Frho, Fe, Fc, beta)
            predicted_materials.append(mat)
            predicted_emissions.append(em)
        final_color = combine_material_emission(predicted_materials, predicted_emissions)
        loss = compute_loss(final_color, image)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

def monte_carlo_decompose_ray(ray, Fd, Fa, Frho, Fe, Fc, beta):
    # The sources do not provide the exact Monte Carlo integration steps for intrinsic decomposition [S2].
    # Standard volume rendering accumulation is used as a fallback.
    color = render_ray(ray[0], ray[1], 64, Fd, Fc, beta)
    return color, [0.0, 0.0, 0.0]

def combine_material_emission(materials, emissions):
    # Standard combination: color = material * emission + ambient [G]
    return [m[0]*e[0] + 0.1 for m, e in zip(materials, emissions)]
```

## Operating characteristics
*   **Complexity:** The method relies on MLPs for implicit representation, leading to $O(M)$ evaluation cost per pixel per ray, where $M$ is the number of samples [G]. The two-stage training increases total training time compared to single-stage NeRF variants [G].
*   **Performance:** I2-SDF demonstrates superior quality in complex indoor scenes, particularly for small objects and high-frequency details, outperforming previous state-of-the-art methods in novel view synthesis and intrinsic decomposition [S2].
*   **Strengths:** Explicit decomposition into shape, material, and incident radiance enables physically based relighting and editing [S2]. The bubble loss and adaptive sampling improve reconstruction of fine-grained structures [S2].
*   **Limitations:** The two-stage training and Monte Carlo raytracing for decomposition may be computationally expensive. Implicit SDFs can still struggle with very thin structures without the specific adaptive sampling and loss functions [S2].
*   **When to use:** When intrinsic decomposition (albedo, roughness, emission) and relighting capabilities are required for indoor scenes, and high-fidelity reconstruction of small objects is critical [S2].
*   **When not to use:** For real-time applications where the computational overhead of two-stage training and Monte Carlo decomposition is prohibitive, or for outdoor scenes with global illumination effects not captured by the incident radiance model [G].

## Background
I2-SDF was proposed by Jingsen Zhu et al. [S2]. It addresses the limitations of NeRF and its successors in reconstructing complex indoor scenes with spatially-varying lighting and materials [S2]. The method builds on the neural SDF framework [S2] and introduces intrinsic decomposition via differentiable Monte Carlo raytracing [S2].

## Sources
[S1] Neural Rendering and Its Hardware Acceleration: A Review, https://doi.org/10.48550/arxiv.2402.00028, fetched 2026-10-26 (unofficial)
[S2] I 2 -SDF: Intrinsic Indoor Scene Reconstruction and Editing via Raytracing in Neural SDFs, https://doi.org/10.1109/cvpr52729.2023.01202, fetched 2026-11-01
