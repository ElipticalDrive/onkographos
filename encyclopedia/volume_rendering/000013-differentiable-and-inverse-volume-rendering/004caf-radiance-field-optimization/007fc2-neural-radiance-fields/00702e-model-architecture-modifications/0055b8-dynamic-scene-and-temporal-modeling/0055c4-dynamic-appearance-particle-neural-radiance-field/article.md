# Dynamic Appearance Particle Neural Radiance Field

Also called: Dynamic Appearance Particle NeRF, Lagrangian dynamic model in NeRF

## Overview
Dynamic Appearance Particle Neural Radiance Field is a method for novel view synthesis in dynamic scenes using monocular video input [S1]. It solves the problem of modeling temporal dynamics without requiring multi-view data or prior geometric knowledge of moving objects [S1]. Unlike ParticleNeRF, which encodes the entire scene with particles and requires multiple camera views per frame, this method applies appearance particles only to dynamic elements and uses a grid-based field for efficient querying, allowing it to handle single-camera inputs [S1].

## How it works
The method models the scene as a superposition of a static component and a dynamic component, where the dynamic component is represented by a set of moving particles [S1].

**Inputs and Outputs:**
*   **Input:** Monocular video data (one camera view per time frame $t$) [S1]. Camera parameters (center $\mathbf{o}$, direction $\mathbf{d}$) are assumed known or estimated [G].
*   **Output:** Rendered pixel color $C(\mathbf{r}, t)$ for a given ray $\mathbf{r}$ and time $t$ [S1].

**Data Structures:**
1.  **Static Field ($V_s$):** A time-independent grid-based model storing static scene information [S1].
2.  **Dynamic Field ($V_{td}$):** A particle-based representation defined as a convolution of the field with a kernel [S1].
3.  **Particle Motion Network:** A neural network that predicts the motion of particles over time [S1].
4.  **Appearance Particles:** A set of particles, each associated with a dynamic feature vector, applied only to dynamic elements [S1].

**Formulas:**
The rendered color $C(\mathbf{r}, t)$ for a ray $\mathbf{r}(s) = \mathbf{o} + s\mathbf{d}$ is computed via volume rendering [S1]:

$$
C(\mathbf{r}, t) = \int_{s_n}^{s_f} T(s) \sigma(\mathbf{r}(s), t) \mathbf{c}(\mathbf{r}(s), \mathbf{d}, t) ds
$$

where $s_n, s_f$ are near and far bounds, $T(s) = \exp\left(-\int_{s_n}^s \sigma(\mathbf{r}(s'), t) ds'\right)$ is the accumulated transmittance, $\sigma$ is volume density, and $\mathbf{c}$ is emitted radiance [S1].

The feature field $V(\mathbf{x}, t)$ is defined by the superposition of static and dynamic fields [S1]:

$$
V(\mathbf{x}, t) = (1 - w_t(\mathbf{x})) V_s(\mathbf{x}) + w_t(\mathbf{x}) V_{td}(\mathbf{x})
$$

where:
*   $V_s(\mathbf{x})$ is the static field component [S1].
*   $V_{td}(\mathbf{x})$ is the dynamic field component [S1].
*   $w_t(\mathbf{x})$ is a weight that takes value 1 if the dynamic field is effective at location $\mathbf{x}$ and time $t$, and 0 otherwise [S1]. The support of the dynamic field is implied by the particle representation [S1].

The dynamic field $V_{td}$ is formulated as a convolution with a Dirac function to integrate over finite volumes [S1]:

$$
V_{td}(\mathbf{x}) = (V_{td} * \delta)(\mathbf{x}) = \int V_{td}(\mathbf{x}') \delta(\mathbf{x} - \mathbf{x}') d\nu(\mathbf{x}')
$$

where $\delta$ is the Dirac function and $\nu$ is the volume integration variable [S1].

To quantize the field for implementation, the Dirac function $\delta$ is replaced by a kernel $W$ with finite support [S1]:
*   $W(\mathbf{x}) = 0$ when $\|\mathbf{x}\|$ exceeds a small radius [S1].
*   $\int W(\mathbf{x}) d\nu(\mathbf{x}) = 1$ [S1].

**Notation Convention:**
Time $t$ is denoted in subscripts on the right-hand side of the superposition equation (e.g., $V_{td}$) to clarify that the dynamic component consists of an ensemble of particles [S1]. The time argument is fixed for the instantaneous status construction, and dynamics are encoded in individual particle models [S1].

**Algorithm Steps:**
1.  **Initialize:** Set up the static grid-based field $V_s$ and the particle motion network [S1]. Initialize appearance particles for dynamic elements [S1].
2.  **Particle Motion Prediction:** For each time frame $t$, use the particle motion network to predict the positions of the appearance particles [S1].
3.  **Dynamic Field Construction:** Formulate the dynamic field $V_{td}$ as a convolution of the field with a finite-support kernel $W$ to quantize it [S1].
4.  **Weight Determination:** Determine the weight $w_t(\mathbf{x})$ for each spatial location $\mathbf{x}$ [S1]. $w_t(\mathbf{x}) = 1$ if $\mathbf{x}$ is within the support of any dynamic particle at time $t$, otherwise $w_t(\mathbf{x}) = 0$ [S1].
5.  **Feature Interpolation:** For a query point $\mathbf{x}$ at time $t$:
    *   Query $V_s(\mathbf{x})$ from the static grid [S1].
    *   Query $V_{td}(\mathbf{x})$ from the dynamic particle field using linear interpolation or kernel weighting [S1].
    *   Compute $V(\mathbf{x}, t) = (1 - w_t(\mathbf{x})) V_s(\mathbf{x}) + w_t(\mathbf{x}) V_{td}(\mathbf{x})$ [S1].
6.  **Rendering:** Cast rays from the camera center $\mathbf{o}$ through each pixel [S1]. For each sample point $\mathbf{r}(s)$ along the ray:
    *   Extract density $\sigma$ and color $\mathbf{c}$ from the combined field $V(\mathbf{r}(s), t)$ (and direction $\mathbf{d}$ if view-dependent) [S1].
    *   Accumulate color and transmittance using the volume rendering integral [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

class Particle:
    def __init__(self, position, feature):
        self.position = np.array(position, dtype=np.float32)
        self.feature = np.array(feature, dtype=np.float32)

def render_dynamic_appearance_particle_nerf(ray_o, ray_d, time_t, static_grid, particles, motion_net, kernel_radius, near_bound, far_bound, num_samples):
    """
    Renders a single ray for a specific time frame.
    
    Args:
        ray_o: Camera origin (3,)
        ray_d: Ray direction (3,)
        time_t: Current time step
        static_grid: Object with method query(x) returning features for V_s(x)
        particles: List of Particle objects
        motion_net: Function/NN predicting displacement given feature and time
        kernel_radius: Radius of the finite support kernel W
        near_bound, far_bound: Ray integration bounds
        num_samples: Number of sample points along the ray
        
    Returns:
        color: Rendered pixel color as RGBA (4,)
    """
    # Normalize direction so s represents physical distance
    ray_d = ray_d / np.linalg.norm(ray_d)
    step_size = (far_bound - near_bound) / num_samples
    s_values = np.arange(num_samples) * step_size + near_bound

    # Update particle positions based on time
    updated_particles = []
    for p in particles:
        displacement = motion_net(p.feature, time_t)
        updated_particles.append(Particle(p.position + displacement, p.feature))

    def query_dynamic_field(x):
        """Queries V_td(x) by aggregating contributions from nearby particles using kernel W."""
        dynamic_feat = np.zeros_like(particles[0].feature)
        for p in updated_particles:
            dist = np.linalg.norm(x - p.position)
            if dist <= kernel_radius:
                # Kernel W with finite support, normalized to integrate to 1
                volume = (4.0 / 3.0) * np.pi * (kernel_radius ** 3)
                w = 1.0 / volume
                dynamic_feat += w * p.feature
        return dynamic_feat

    def get_weight(x):
        """Returns 1 if x is within kernel_radius of any particle, else 0."""
        for p in updated_particles:
            if np.linalg.norm(x - p.position) <= kernel_radius:
                return 1.0
        return 0.0

    accumulated_transmittance = 1.0
    color = np.zeros(4, dtype=np.float32) # RGBA output

    for s in s_values:
        x = ray_o + s * ray_d
        
        static_feat = static_grid.query(x)
        dynamic_feat = query_dynamic_field(x)
        w_t = get_weight(x)

        # Combine static and dynamic fields: V(x, t) = (1 - w_t) V_s(x) + w_t V_td(x)
        combined_feat = (1.0 - w_t) * static_feat + w_t * dynamic_feat

        # Decode density and color from combined feature field [G]
        sigma, c = decode_radiance_field(combined_feat)

        alpha = 1.0 - np.exp(-sigma * step_size)
        transmittance = accumulated_transmittance
        accumulated_transmittance *= (1.0 - alpha)
        color[:3] += transmittance * alpha * c
        color[3] = 1.0 - accumulated_transmittance
        
        if accumulated_transmittance < 1e-4:
            break

    return color

def decode_radiance_field(feature):
    """Standard MLP decoder mapping feature field to density and color [G]."""
    sigma = np.maximum(0.0, np.dot(feature, np.array([0.1, 0.0, 0.0], dtype=np.float32)))
    c = np.clip(0.5 + 0.5 * np.tanh(np.dot(feature, np.array([0.0, 0.1, 0.0], dtype=np.float32))), 0.0, 1.0)
    return sigma, c
```

**Parameters:**
*   **Kernel Width:** The radius of the finite support kernel $W$ [S1]. Not given in the sources.
*   **Static Grid Resolution:** Not given in the sources [S1].
*   **Number of Particles:** Not given in the sources [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** The transition between static and dynamic fields at the boundary of the particle support ($w_t$ changes from 0 to 1) may cause artifacts if not smoothed [G]. The source uses a hard weight (0 or 1), which leads to discontinuities [G].
*   **Boundaries:** The near and far bounds ($s_n, s_f$) must be chosen to cover the scene extent at all times [S1]. Dynamic objects may move outside these bounds [G].
*   **Degenerate Input:** If no particles are present (static scene only), the method reduces to the static NeRF [G]. If all particles are present, it reduces to a particle-based NeRF [G].

## Subtopics

### ParticleNeRF
Encodes the entire scene with particles and uses radius nearest neighbor searching [S1]. Requires 20 camera views per time frame [S1]. Choose when multi-view static snapshots are available and incremental state optimization is acceptable [G]. [Link](13848-gear-nerf.md)

### Gear-NeRF
Uses gear-shaped spatial hashing for accelerated grid queries [G]. Choose when high-frequency geometric details require faster grid lookups than standard hashing [G]. [Link](13848-gear-nerf.md)

### NeRF with Time Parameter
Augments the input tuple with a continuous time coordinate to model dynamics [G]. Choose when temporal changes are smooth and continuous rather than particle-driven [G]. [Link](14705-nerf-with-time-parameter.md)

### Forward Warping for Novel View Synthesis
Projects 2D features from reference views to target views using depth and motion [G]. Choose when explicit depth maps and optical flow are available and volumetric integration is too costly [G]. [Link](15541-forward-warping-for-novel-view-synthesis.md)

### KFD-NeRF
Integrates keypoint features and flow fields to guide dynamic scene reconstruction [G]. Choose when sparse keypoints or explicit motion priors are available [G]. [Link](15551-kfd-nerf.md)

### SLS4D
Learns 4D scene representations using spatial and temporal latent codes [G]. Choose when compact latent representations are preferred over explicit particle or grid structures [G]. [Link](16576-sls4d.md)

### ST-NeRF
Separates static and temporal components using spatio-temporal attention [G]. Choose when scene dynamics are localized and can be efficiently modeled with attention mechanisms [G]. [Link](18515-st-nerf.md)

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** Not given in the sources [S1].
*   **Scaling:** Not given in the sources [S1].
*   **Strengths:**
    *   Handles monocular video data (single camera view per time frame) [S1].
    *   Does not require prior geometric knowledge of dynamic objects [S1].
    *   More efficient querying than ParticleNeRF due to grid-based static field and linear interpolation for dynamic particles [S1].
    *   Can be integrated into alternative frameworks like InstantNGP [S1].
*   **Limitations:**
    *   Relies on the particle motion network to accurately predict dynamics [S1].
    *   The hard weight $w_t$ causes boundary discontinuities [G].
*   **When to use:** When only monocular video data is available and dynamic objects need to be modeled without prior shape information [S1].
*   **When not to use:** Not given in the sources.

## Background
The method was proposed in the paper "Dynamic Appearance Particle Neural Radiance Field" [S1]. It embeds the Lagrangian dynamic model into the feature field $V$ [S1]. It differs from concurrent works that focus on specific physical models or require pre-extracted initial shapes [S1]. It also differs from ParticleNeRF, which optimizes from one state to the next using multiple views [S1].

## Sources
[S1] Dynamic Appearance Particle Neural Radiance Field, https://doi.org/10.1109/tcsvt.2025.3540792, fetched 2026-11-05
