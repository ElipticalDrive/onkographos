# Reconstruction and Compositing Techniques


## Overview
Reconstruction and Compositing Techniques define the mathematical framework for projecting 3D volumetric data onto a 2D image by integrating sample contributions along viewing rays [G]. This family establishes the fundamental front-to-back optical accumulation model upon which specialized optimizations—such as polynomial convolution [1591-composition-via-convolution-power-form.md], neural field training [3785-training-ray-compositing.md], and post-integration [2722-final-scene-composition.md]—are built [G].

## Shared principles
All methods in this family operate on a sequence of samples $(c_i, \alpha_i)$ encountered along a ray, where $c_i$ is the sample color (RGB) and $\alpha_i$ is the sample opacity (A) [G]. The core mechanism involves an accumulator state $(C_{acc}, \alpha_{acc})$ initialized to $(0, 0)$ and updated iteratively for each sample [G].

The standard optical model assumes that light is emitted or scattered by the volume and attenuated by absorption [G]. The standard front-to-back compositing equation updates these accumulators for each sample $i$ from front to back:
$$
C_{acc}^{(i)} = C_{acc}^{(i-1)} + (1 - \alpha_{acc}^{(i-1)}) \alpha_i C_i
$$
$$
\alpha_{acc}^{(i)} = \alpha_{acc}^{(i-1)} + (1 - \alpha_{acc}^{(i-1)}) \alpha_i
$$
where $C_{acc}^{(0)} = 0$ and $\alpha_{acc}^{(0)} = 0$ [G]. The term $(1 - \alpha_{acc}^{(i-1)})$ represents the transmittance, i.e., the fraction of light reaching sample $i$ from the camera side [G].

In iterative form using transmittance $T = 1 - \alpha_{acc}$:
$$
\begin{aligned}
C_{final} &\leftarrow C_{final} + c_i \cdot \alpha_i \cdot T \\
T &\leftarrow T \cdot (1 - \alpha_i)
\end{aligned}
$$
Where $T$ is initialized to $1.0$ and represents the accumulated transparency $\prod (1-\alpha_j)$ [G].

The final pixel color is often composited over a background color $C_{bg}$ using $C_{final} = C_{acc} + (1 - \alpha_{acc}) C_{bg}$ [G].

Early ray termination is a common optimization where the loop breaks if $T$ falls below a small threshold (e.g., $10^{-6}$), as further samples contribute negligibly to the color [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compositing_loop(samples, background_color):
    """
    Standard front-to-back compositing loop shared by the family.
    samples: list of (color: vec3, opacity: float) sorted front-to-back.
    background_color: vec3 for the scene background.
    Returns: (accumulated_color: vec3, accumulated_opacity: float)
    """
    C_acc = vec3(0.0)
    T = 1.0
    
    for c_i, alpha_i in samples:
        C_acc = C_acc + T * alpha_i * c_i
        T = T * (1.0 - alpha_i)
        
        # Clamp transmittance to prevent negative values from floating-point errors
        T = max(0.0, T)
        
        # Early ray termination
        if T <= 1e-6:
            break
            
    # Return accumulated color and opacity (1 - T)
    return C_acc, 1.0 - T
```

## Subtopics

### [Composition via Convolution (Power Form)](1591-composition-via-convolution-power-form.md)
Evaluates composition of a trivariate polynomial field with linear ray parameterization using convolution to reduce register pressure and operation counts. Choose when high-degree polynomial evaluation is required on GPU architectures with limited registers.

### [Feed-Backward Reconstruction](2433-feed-backward-reconstruction.md)
Reconstructs a continuous signal by gathering contributions from neighboring input samples for each output sample, centering the kernel at the output location. Choose for ray-casting where output positions are fixed by camera geometry, as it accesses each output sample exactly once.

### [Compositing](2436-compositing.md)
The final stage in direct volume ray casting where color and opacity contributions from multiple samples along a viewing ray are combined to form the final pixel color. Choose as the fundamental baseline for any direct volume rendering implementation.

### [Final Scene Composition](2722-final-scene-composition.md)
Integrates pre-computed volumetric data into a standard rasterized scene by sampling a pre-integrated 3D texture once per fragment. Choose when avoiding full per-pixel ray-marching is desired and hardware trilinear interpolation is available.

### [Training Ray Compositing](3785-training-ray-compositing.md)
Performs forward compositing for neural radiance fields, computing per-sample weights for gradient propagation during the backward pass. Choose when training implicit representations like NeRFs where differentiable density and color parameters are required.

### [IDVR-Compositing](8316-idvr-compositing.md)
Assigns view-dependent sparseness values to objects to modulate visual prominence based on importance and occlusion before global blending. Choose when rendering multiple objects with varying importance levels and occlusion handling is critical.

### [Final Composition](9992-final-composition.md)
Integrates a 3D volume into a 2D image by assigning voxel values to organ ranges with intermediate blending and applying lighting to depict surfaces. Choose for medical visualization where organ surface depiction via lighting is preferred over pure projection.

### [ComposedVolumeStyle](10861-composedvolumestyle.md)
Composites multiple volume rendering styles (e.g., lighting, edge enhancement) into a single pass via a scene graph style node. Choose when combining distinct visual effects without requiring multiple separate rendering passes.

### Source-Attenuation Reprojection
- **Definition**: A technique by Vannier et al. that assigns a source strength and an attenuation coefficient (opacity) to each voxel [S1, unofficial].
- **Steps**: Trace rays through the volume array until they hit a surface. Assign an intensity inversely proportional to the distance traveled along the ray [S1, unofficial]. Define a surface as a significant change in opacity value [S1, unofficial].
- **Note**: This approach is still threshold-based and suffers from associated artifacts [S1, unofficial].

### Reconstruction Validity Weighted Volume Rendering
- **Definition**: A volume rendering technique that uses a reconstruction validity metric $\Phi(x, f, \Omega)$ to weight the opacity accumulation during ray casting, improving classification visualization by accounting for reconstruction accuracy in different density regions [S2].
- **Steps**: Calculate reconstruction validity $\Phi(x, f, \Omega)$ for each feature $f$ at each reconstruction point $x$ [S2]. For each ray, perform $K$ reconstructions (one for each feature class) to get source color $C_{src}$ and opacity $\alpha_{src}$ based on transfer functions [S2]. Perform back-to-front compositing along the ray, updating accumulated color $C_s$ and opacity $\alpha_s$ using the weighted opacity formula involving $\Phi(x, f, \Omega)$ [S2]. Repeat compositing for all $K$ features, as $\Phi$ is feature-dependent [S2].
- **Formula**: $C_s = C_s + (1 - \alpha_s) C_{src}$, $\alpha_s = \alpha_s + (1 - \alpha_s) \alpha_{src} \Phi(x, f, \Omega)$, where $C_s$ and $\alpha_s$ are accumulated color and opacity, $C_{src}$ and $\alpha_{src}$ are source color and opacity from transfer function, and $\Phi$ is the reconstruction validity weight [S2].

## Background
The foundational principles of front-to-back compositing are derived from the volume rendering integral, which models the attenuation and emission of light along a ray [G]. Early implementations focused on direct ray casting with simple accumulation [G]. Specialized variants address specific computational or semantic needs, such as source-attenuation reprojection for depth shading [S1, unofficial] and reconstruction validity weighting for classification visualization [S2].

## Sources
[S1] Volumetric rendering of medical data : applications to stereotactic neurosurgery planning, https://doi.org/10.82308/10070, fetched 2026-10-26 (unofficial)
[S2] Volume Data Classification Visualization Based on Probabilistic Classification Model, https://doi.org/10.12677/csa.2019.911223, fetched 2026-10-30
