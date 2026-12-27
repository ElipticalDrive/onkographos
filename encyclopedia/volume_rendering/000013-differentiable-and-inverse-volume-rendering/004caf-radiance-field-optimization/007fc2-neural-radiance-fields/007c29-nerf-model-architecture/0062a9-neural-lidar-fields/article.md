# Neural LiDAR Fields
Also called: LiDAR4D
## Overview
Neural LiDAR Fields (LiDAR4D) reconstructs LiDAR point cloud scenes into an implicit continuous representation by redefining neural fields to model geometric depth, reflection intensity, and ray-drop probability, differing from original NeRFs which rely on photometric loss for RGB images [S1]. It distinguishes itself by combining coarse-resolution multi-planar features with high-resolution hash grid representations to handle large-scale dynamic driving scenarios efficiently, while explicitly modeling the physical characteristics of LiDAR sensors such as ray-drop events [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** 3D coordinates $\mathbf{x}$, viewing direction $\mathbf{d}$ (defined by azimuth $\theta$ and elevation $\phi$), and temporal information for 4D reconstruction [S1].
*   **Outputs:** Volume density $\sigma$, reflection intensity $i$, and ray-drop probability $p$ at query points. Rendered outputs include depth $\hat{\mathcal{D}}$, intensity $\hat{\mathcal{I}}$, and ray-drop probability $\hat{\mathcal{P}}$ along rays [S1].

**Data Structures:**
The method employs a hybrid feature representation to balance efficiency and accuracy:
1.  **Multi-planar Features ($\mathbf{f}_{\text{planar}}$):** Coarse-resolution features aggregated over time [S1].
2.  **Hash Grid Features ($\mathbf{f}_{\text{hash}}$):** High-resolution features stored in a hash grid structure [S1].
3.  **Positional Encoding ($\gamma(\cdot)$):** Hierarchical positional encoding applied to the viewing direction $\mathbf{d}$ [S1].

**Numbered Steps:**
1.  **Ray Definition:** Define the laser ray origin $\mathbf{o}$ at the center of the LiDAR sensor [S1]. Determine the direction $\mathbf{d}$ using the azimuth angle $\theta$ and elevation angle $\phi$ in a polar coordinate system [S1]:
    $$
    \mathbf{d} = (\cos \theta \cos \phi , \ \sin \theta \sin \phi , \ \cos \phi )^T
    $$
2.  **Sampling:** Sample $N$ 3D point coordinates $\mathbf{x}_i$ along the ray $\mathbf{r}$ [S1].
3.  **Feature Extraction:** For each point $\mathbf{x}_i$, retrieve the temporal aggregated planar features $\mathbf{f}_{\text{planar}}$ and hash features $\mathbf{f}_{\text{hash}}$ [S1]. Compute the positional encoding $\gamma(\mathbf{d})$ for the viewing direction [S1].
4.  **Density Prediction:** Query the neural field to predict the volume density $\sigma_i$ at location $\mathbf{x}_i$ [S1].
5.  **Intensity and Ray-Drop Prediction:** Use separate Multi-Layer Perceptrons (MLPs) to predict point-wise intensity $i_i$ and ray-drop probability $p_i$ using the extracted features and encoded direction [S1]:
    $$
    i_i = \mathrm{MLP}_{\text{intensity}}(\mathbf{f}_{\text{planar}}, \mathbf{f}_{\text{hash}}, \gamma(\mathbf{d}))
    $$
    $$
    p_i = \mathrm{MLP}_{\text{raydrop}}(\mathbf{f}_{\text{planar}}, \mathbf{f}_{\text{hash}}, \gamma(\mathbf{d}))
    $$
6.  **Alpha Computation:** Calculate the opacity $\alpha_i$ for each sample based on density $\sigma_i$ and distance $\delta_i$ between samples [S1]:
    $$
    \alpha_i = 1 - e^{-\sigma_i \delta_i}
    $$
7.  **Rendering:** Perform alpha-composition along the ray to compute the final rendered depth, intensity, and ray-drop probability [S1]:
    $$
    \hat{\mathcal{D}}(\mathbf{r}) = \sum_{i=1}^{N} T_i \left ( 1 - e^{-\sigma_i \delta_i} \right ) z_i
    $$
    $$
    \hat{\mathcal{I}}(\mathbf{r}) = \sum_{i=1}^{N} T_i \alpha_i i_i
    $$
    $$
    \hat{\mathcal{P}}(\mathbf{r}) = \sum_{i=1}^{N} T_i \alpha_i p_i
    $$
    where $z_i$ is the depth value of the queried point, and $T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)$ is the accumulated transmittance [S1, G].

**Positional Encoding:**
The positional encoding $\gamma(x)$ for a scalar $x$ is defined as [S1]:
$$
\gamma(x) = (\sin(2^0 x), \cos(2^0 x), \dots, \sin(2^{L-1} x), \cos(2^{L-1} x))
$$

**Ray-Drop Refinement (Optional Post-Processing):**
To address noisy ray-drop predictions, a U-Net with residuals refines the global ray-drop mask $\hat{\mathcal{M}}_{\text{Pred}}$ using the predicted depth, intensity, and ray-drop probability as inputs, optimized via binary cross-entropy loss [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def positional_encoding(x, L):
    """Computes hierarchical positional encoding for scalar x [S1]."""
    encodings = []
    for i in range(L):
        freq = 2**i
        encodings.append(math.sin(freq * x))
        encodings.append(math.cos(freq * x))
    return encodings

def get_lidar_direction(azimuth_theta, elevation_phi):
    """Computes the 3D direction vector d from polar coordinates [S1]."""
    cos_theta = math.cos(azimuth_theta)
    sin_theta = math.sin(azimuth_theta)
    cos_phi = math.cos(elevation_phi)
    return (cos_theta * cos_phi, sin_theta * sin_phi, cos_phi)

def fc_layer(input_vec, weights, bias):
    """Standard fully connected layer with ReLU activation [G]."""
    out = []
    for j in range(len(weights)):
        val = sum(i * w for i, w in zip(input_vec, weights[j])) + bias[j]
        out.append(max(0.0, val))
    return out

def mlp_forward(input_vec, layers):
    """Generic MLP forward pass. layers is a list of (weights, bias) tuples [G]."""
    current = input_vec
    for weights, bias in layers:
        current = fc_layer(current, weights, bias)
    return current

def predict_density(x, f_planar, f_hash):
    """Predicts volume density sigma. Exact MLP architecture not given in sources [G]."""
    # Concatenate position and features
    combined = list(x) + list(f_planar) + list(f_hash)
    # Apply density MLP (weights must be loaded from trained model)
    # return mlp_forward(combined, density_layers)[0]
    return 0.0  # Not given in the sources.

def predict_intensity(f_planar, f_hash, gamma_d):
    """Predicts point-wise intensity i [S1]."""
    combined = list(f_planar) + list(f_hash) + list(gamma_d)
    # return mlp_forward(combined, intensity_layers)[0]
    return 0.0  # Not given in the sources.

def predict_raydrop(f_planar, f_hash, gamma_d):
    """Predicts point-wise ray-drop probability p [S1]."""
    combined = list(f_planar) + list(f_hash) + list(gamma_d)
    # return mlp_forward(combined, raydrop_layers)[0]
    return 0.0  # Not given in the sources.

def render_lidar_ray(origin, direction, near, far, N_samples, L_dir):
    """
    Renders depth, intensity, and ray-drop probability for a single ray.
    Implements the alpha-composition formulas from [S1].
    """
    rendered_depth = 0.0
    rendered_intensity = 0.0
    rendered_raydrop = 0.0
    T = 1.0

    # Stratified sampling within [near, far]
    z_samples = [near + (far - near) * (i + random.uniform(0, 1)) / N_samples for i in range(N_samples)]

    # Directional encoding (applied component-wise) [S1]
    gamma_d = []
    for comp in direction:
        gamma_d.extend(positional_encoding(comp, L_dir))

    for i in range(N_samples):
        z_i = z_samples[i]
        x_i = (origin[0] + z_i * direction[0],
               origin[1] + z_i * direction[1],
               origin[2] + z_i * direction[2])

        # Feature retrieval (implementation depends on specific hash/planar grid) [G]
        f_planar = [0.0] * 64  # Placeholder dimension
        f_hash = [0.0] * 128   # Placeholder dimension

        # Network predictions
        sigma = predict_density(x_i, f_planar, f_hash)
        i_val = predict_intensity(f_planar, f_hash, gamma_d)
        p_val = predict_raydrop(f_planar, f_hash, gamma_d)

        # Opacity and transmittance update
        delta = z_i - (z_samples[i-1] if i > 0 else near)
        alpha = 1.0 - math.exp(-sigma * delta)

        weight = T * alpha
        rendered_depth += weight * z_i
        rendered_intensity += weight * i_val
        rendered_raydrop += weight * p_val

        T *= (1.0 - alpha)

        # Early termination if transmittance is negligible
        if T < 1e-4:
            break

    return rendered_depth, rendered_intensity, rendered_raydrop
```

## Operating characteristics
*   **Time Complexity:** Depends on the number of samples per ray $N$ and the cost of feature lookup in the hash grid and planar features [S1].
*   **Memory Complexity:** Uses coarse-resolution multi-planar features with high-resolution hash grid representation [S1].
*   **Strengths:** Efficiently handles large-scale dynamic scenes by combining coarse planar features with fine hash features [S1]. Explicitly models LiDAR-specific artifacts like ray-drop, improving geometric accuracy [S1].
*   **Limitations:** Requires careful tuning of the hash grid parameters and temporal aggregation. Ray-drop prediction via MLP can be noisy without refinement [S1].
*   **When to use:** Suitable for 3D reconstruction and novel view synthesis of LiDAR point clouds, especially in dynamic environments like autonomous driving scenarios [S1].
*   **When not to use:** Not designed for RGB image synthesis as a primary output, though intensity can be rendered [S1].

## Background
Neural LiDAR Fields, introduced as LiDAR4D, were proposed to address the limitations of standard NeRFs when applied to LiDAR data [S1]. Standard NeRFs use photometric loss for RGB images, which is not directly applicable to LiDAR's depth, intensity, and ray-drop characteristics [S1]. The method was developed to reconstruct point cloud scenes into implicit continuous representations, leveraging hash grids and multi-planar features for efficiency in large-scale dynamic driving scenarios [S1]. It builds on the principles of neural radiance fields but redefines the output space and loss functions to match LiDAR sensor physics [S1].

## Sources
[S1] LiDAR4D: Dynamic Neural Fields for Novel Space-Time View LiDAR Synthesis, https://doi.org/10.1109/cvpr52733.2024.00492, fetched 2026-10-30
