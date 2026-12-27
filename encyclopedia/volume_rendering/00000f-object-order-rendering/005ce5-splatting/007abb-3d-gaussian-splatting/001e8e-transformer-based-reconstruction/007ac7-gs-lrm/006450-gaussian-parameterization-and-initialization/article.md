# Gaussian Parameterization and Initialization

Also called: GS-LRM Initialization, GS-LRM Parameterization

## Overview
This method defines the decoding strategy and data preprocessing required to transform raw transformer output tokens into valid 3D Gaussian parameters for the GS-LRM architecture [S1]. It maps unconstrained neural network outputs to physically meaningful Gaussian attributes while ensuring training stability through specific bias offsets and normalization constraints [S1].

## How it works

### Inputs and Outputs
**Inputs:**
- Raw output tokens $G_{ij}$ from the transformer decoder, representing a batch of Gaussians [S1].
- Camera parameters (origin $\mathbf{ray}_o$ and direction $\mathbf{ray}_d$) for scene-level reconstruction [S1].
- Scene type indicator (Object-level or Scene-level) determining depth bounds and normalization rules [S1].

**Outputs:**
- A set of 3D Gaussians defined by:
  - Center position $\mathbf{xyz} \in \mathbb{R}^3$ [S1].
  - Scale $\mathbf{s} \in \mathbb{R}^3$ [S1].
  - Rotation $\mathbf{q} \in \mathbb{R}^4$ (unit quaternion) [S1].
  - Opacity $\alpha \in [0, 1]$ [S1].
  - Color $\mathbf{c} \in \mathbb{R}^3$ (SH coefficient) [S1].

### Data Structures
The raw output $G_{ij}$ is decomposed into five distinct components: $G_{rgb}$, $G_{scale}$, $G_{rotation}$, $G_{opacity}$, and $G_{distance}$ [S1].

### Preprocessing: Camera Pose Normalization
Camera pose normalization is applied only for Scene-level GS-LRM [S1]. Object-level GS-LRM skips this step because object sizes are pre-normalized during data generation [S1].
1. Compute Mean Pose: Calculate the mean camera pose by averaging all input camera poses from the input set [S1].
2. Coordinate Frame Alignment: Define the coordinate frame of this mean pose as the world space [S1].
3. Scaling: Scale the camera locations such that they fit within the bounding box $[-1, 1]^3$ in the world space [S1].

### Parameter Decoding Steps

#### 1. Rotation
Predict unnormalized quaternions from $G_{rotation}$ and apply L2-normalization as an activation function to obtain unit quaternions $\mathbf{q}$ [S1].

$$ \mathbf{q} = \frac{G_{rotation}}{\|G_{rotation}\|_2} $$

#### 2. Color (RGB)
Interpret $G_{rgb}$ directly as zero-order Spherical Harmonics (SH) coefficients [S1]. Higher-order SH is not used [S1].

$$ \mathbf{c} = G_{rgb} $$

#### 3. Scale
Apply an exponential activation with a bias offset, followed by clipping [S1]. The bias offset shifts the zero-mean output to produce a scale where $\exp(-2.3) \approx 0.1$ [S1].

$$ \mathrm{scale} = \min \left( \exp(G_{scale} - 2.3), 0.3 \right) $$

- Bias Offset: $2.3$ [S1].
- Max Scale: $0.3$ [S1].

#### 4. Opacity
Apply a sigmoid activation with a bias offset [S1]. The bias offset shifts the zero-mean output to produce an opacity where $\sigma(-2.0) \approx 0.1$ [S1].

$$ \alpha = \sigma(G_{opacity} - 2.0) $$

- Bias Offset: $2.0$ [S1].
- Sigmoid: $\sigma(x) = \frac{1}{1 + e^{-x}}$ [S1].

#### 5. Position (XYZ) and Distance
The center position is parameterized along the camera ray using a distance parameter $t$ derived from $G_{distance}$ [S1].

1. Map Distance to Range: Convert $G_{distance}$ to a normalized weight $\omega \in [0, 1]$ using sigmoid, then map to the range $[d_{near}, d_{far}]$ to get $t$ [S1].

    $$ \omega = \sigma(G_{distance}) $$
    $$ t = (1 - \omega) \cdot d_{near} + \omega \cdot d_{far} $$

2. Compute XYZ: Calculate the 3D position using the ray origin and direction [S1].

    $$ \mathbf{xyz} = \mathbf{ray}_o + t \cdot \mathbf{ray}_d $$

3. Clipping (Object-level only): For Object-level GS-LRM, clip the predicted $\mathbf{xyz}$ coordinates to be inside the cube $[-1, 1]^3$ [S1]. This aligns with the training data rendering setup [S1]. Scene-level GS-LRM does not apply this clipping [S1].

### Parameters and Constants

| Parameter | Object-level Value | Scene-level Value | Description |
| :--- | :--- | :--- | :--- |
| $d_{near}$ | $0.1$ | $0.0$ | Near depth bound for ray parameterization [S1]. |
| $d_{far}$ | $4.5$ | $500$ | Far depth bound. $500$ accounts for large depth variations in indoor/outdoor scenes [S1]. |
| Scale Bias | $2.3$ | $2.3$ | Offset for scale exponential [S1]. |
| Opacity Bias | $2.0$ | $2.0$ | Offset for opacity sigmoid [S1]. |
| Max Scale | $0.3$ | $0.3$ | Upper bound for scale [S1]. |
| Camera Normalization | None | Yes | Mean pose alignment and bounding box scaling [S1]. |
| XYZ Clipping | Yes | No | Clip to $[-1, 1]^3$ [S1]. |

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))

def decode_gaussian_parameters(G_raw, ray_o, ray_d, scene_type='object'):
    """
    Decodes raw transformer output into Gaussian parameters.
    
    Args:
        G_raw: Dictionary containing G_rgb, G_scale, G_rotation, G_opacity, G_distance.
        ray_o: Ray origin (3D vector).
        ray_d: Ray direction (3D vector).
        scene_type: 'object' or 'scene'.
        
    Returns:
        dict: Decoded Gaussian parameters.
    """
    # 1. Rotation: L2-normalize unnormalized quaternion
    q_raw = G_raw['G_rotation']
    norm = math.sqrt(sum(q**2 for q in q_raw))
    q = [q / norm for q in q_raw]
    
    # 2. Color: Direct mapping to zero-order SH
    c = G_raw['G_rgb']
    
    # 3. Scale: Exp with bias, clipped
    scale_raw = G_raw['G_scale']
    scale_unclipped = [math.exp(s - 2.3) for s in scale_raw]
    scale = [min(s, 0.3) for s in scale_unclipped]
    
    # 4. Opacity: Sigmoid with bias
    opacity_raw = G_raw['G_opacity']
    alpha = sigmoid(opacity_raw - 2.0)
    
    # 5. Position: Distance parameterization
    distance_raw = G_raw['G_distance']
    
    # Set depth bounds based on scene type
    if scene_type == 'object':
        d_near = 0.1
        d_far = 4.5
    else: # scene
        d_near = 0.0
        d_far = 500
        
    # Map distance to t
    omega = sigmoid(distance_raw)
    t = (1.0 - omega) * d_near + omega * d_far
    
    # Compute XYZ
    xyz = [ray_o[i] + t * ray_d[i] for i in range(3)]
    
    # 6. Clipping (Object-level only)
    if scene_type == 'object':
        xyz = [max(-1.0, min(1.0, coord)) for coord in xyz]
        
    return {
        'xyz': xyz,
        'scale': scale,
        'rotation': q,
        'opacity': alpha,
        'color': c
    }

def normalize_camera_poses(camera_poses):
    """
    Normalizes camera poses for scene-level GS-LRM.
    Args:
        camera_poses: List of camera pose translation vectors.
    Returns:
        List of normalized camera poses.
    """
    # Compute mean pose translation
    mean_x = sum(p[0] for p in camera_poses) / len(camera_poses)
    mean_y = sum(p[1] for p in camera_poses) / len(camera_poses)
    mean_z = sum(p[2] for p in camera_poses) / len(camera_poses)
    
    # Center poses around mean [G]
    centered_poses = [[p[0] - mean_x, p[1] - mean_y, p[2] - mean_z] for p in camera_poses]
    
    # Find max extent to scale into [-1, 1]^3 [G]
    max_val = 0.0
    for p in centered_poses:
        for coord in p:
            if abs(coord) > max_val:
                max_val = abs(coord)
                
    scale_factor = 1.0 / max_val if max_val > 0 else 1.0
    
    normalized_poses = [[coord * scale_factor for coord in p] for p in centered_poses]
    return normalized_poses
```

### Edge Cases and Pitfalls
- Training Stability: The bias offsets shift the zero-mean transformer output so that initial scale and opacity values are approximately 0.1, which primarily aids training stability [S1].
- Line-shaped Gaussians: Failing to clip XYZ to $[-1, 1]^3$ in object-level reconstruction results in line-shaped Gaussians that spread gradients to multiple pixels, hurting training stability [S1].
- Scene Depth Variation: Scene-level reconstruction requires $d_{far}=500$ to account for large depth variations in indoor and outdoor scenes, whereas object-level uses $d_{far}=4.5$ [S1].
- Camera Normalization: Camera normalization is skipped for object-level GS-LRM because object sizes are pre-normalized during data generation [S1].

## Operating characteristics

### Time and Memory Complexity
Not given in the sources.

### Strengths and Limitations
- Strengths:
  - Ensures training stability through bias offsets that initialize scale and opacity to approximately 0.1 [S1].
  - Uses zero-order spherical harmonics for color, simplifying the model [S1].
  - Adapts to different scene scales via configurable depth bounds and camera normalization [S1].
- Limitations:
  - Zero-order SH limits view-dependent color modeling [S1].

### When to Use
- Use for GS-LRM reconstruction tasks where training stability is critical [S1].
- Use for scene-level reconstruction when large depth variations are present [S1].
- Do not use if view-dependent effects are required without modifying the spherical harmonics order [S1].

## Background

### Origin
The method originates from the GS-LRM (Large Reconstruction Model for 3D Gaussian Splatting) paper by K. Zhang, S. Bi, H. Tan et al. [S1].

### History and Development
Not given in the sources.

## Sources

[S1] GS-LRM: Large Reconstruction Model for 3D Gaussian Splatting, https://doi.org/10.1007/978-3-031-72670-5_1, fetched 2026-10-26
