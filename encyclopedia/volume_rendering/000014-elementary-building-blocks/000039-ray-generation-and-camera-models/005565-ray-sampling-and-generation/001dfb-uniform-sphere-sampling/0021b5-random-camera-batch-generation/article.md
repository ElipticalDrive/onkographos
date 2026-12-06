# Random Camera Batch Generation

Also called: Camera on Sphere

## Overview
Random Camera Batch Generation (COS) is a method for generating training frames by uniformly sampling random camera views directed at the scene center from a user-controlled sphere [S1, unofficial]. It differs from Train/Test Cameras (TTC) by sampling training views from a sphere, whereas TTC uses specific train and test cameras selected by the user [S1, unofficial]. Testing data is extracted from a selected camera [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Scene configuration including `scene.seed`, `scene.frame_current`, `scene.sphere_radius`, `scene.sphere_scale`, `scene.sphere_rotation`, `scene.sphere_location`, and `scene.upper_views` [S1, unofficial]. Batch parameters including `batch_size`, `cam_radius`, `fovy`, `iter_res`, and `cam_near_far` [S2, unofficial].
*   **Outputs:** A batch of camera poses (location, rotation, intrinsics) ready for rendering.

**Data Structures:**
*   **Random Number Generator (RNG):** A seeded pseudo-random number generator initialized with a deterministic seed [S1, unofficial].
*   **Camera Pose:** Defined by position (Cartesian coordinates), look-at direction, up vector, field of view, and clipping planes [G].

**Steps:**

1.  **Seed Initialization:**
    Generate a deterministic seed based on the scene and frame to ensure reproducibility and variation over time [S1, unofficial].
    $$ \text{seed} = (2654435761 \times (\text{scene.seed} + 1)) \oplus (805459861 \times (\text{scene.frame\_current} + 1)) $$
    Initialize the RNG with this seed [S1, unofficial].

2.  **Sample Spherical Coordinates:**
    For each of the `batch_size` cameras, sample spherical coordinates [S1, unofficial].
    *   Sample azimuth $\theta$ uniformly in $[0, 2\pi)$:
        $$ \theta = \text{rng.random()} \times 2\pi $$
    *   Sample polar angle $\phi$ using inverse transform sampling for uniform sphere distribution:
        $$ \phi = \arccos(1 - 2 \times \text{rng.random()}) $$
        *Note: Some implementations sample elevation in $[-\pi/2, \pi/2]$ instead [S2, unofficial].*

3.  **Compute Unit Vector:**
    Convert spherical coordinates to Cartesian unit vector components [S1, unofficial]:
    $$ u_x = \cos(\theta) \sin(\phi) $$
    $$ u_y = \sin(\theta) \sin(\phi) $$
    $$ u_z = \begin{cases} |\cos(\phi)| & \text{if } \text{scene.upper\_views} \text{ is true} \\ \cos(\phi) & \text{otherwise} \end{cases} $$
    Form the unit vector $\mathbf{u} = (u_x, u_y, u_z)$ [S1, unofficial].

4.  **Scale and Transform Position:**
    Scale the unit vector by the sphere radius and scale factors, then apply rotation and translation [S1, unofficial]:
    $$ \mathbf{p}_{\text{local}} = \text{scene.sphere\_radius} \times (\mathbf{u} \odot \text{scene.sphere\_scale}) $$
    $$ \mathbf{R} = \text{EulerToMatrix}(\text{scene.sphere\_rotation}) $$
    $$ \mathbf{p}_{\text{final}} = \mathbf{R} \mathbf{p}_{\text{local}} + \text{scene.sphere\_location} $$
    Optionally add a random offset to camera positions: `eye = camera_pos + torch.rand((batch_size, 1), device=device) * 0.5 - 0.25` [S2, unofficial].

5.  **Define Camera Orientation:**
    *   **Look-at:** Set the look-at direction to the origin (scene center): $\mathbf{at} = (0, 0, 0)$ [S2, unofficial].
    *   **Up Vector:** Set the up vector to the Y-axis: $\mathbf{up} = (0, 1, 0)$ [S2, unofficial].
    *   Compute the camera rotation matrix from the position to the look-at point using the up vector [G].

6.  **Set Intrinsics and Clipping:**
    *   **Field of View:** Set `fovy` (default $45^\circ$ or $\pi/4$ radians) [S2, unofficial].
    *   **Resolution:** Set `iter_res` (default $[2048, 2048]$) [S2, unofficial].
    *   **Clipping Planes:** Set `cam_near_far` (default $[0.1, 1000.0]$) [S2, unofficial].
    *   **Radius:** The effective sampling radius is `cam_radius` (default $3.0$) [S2, unofficial]. If `scene.sphere_radius` is used, it overrides or defines this radius [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def euler_to_rotation_matrix(euler):
    """Convert ZYX Euler angles to a 3x3 rotation matrix [G]."""
    cx, sx = math.cos(euler[0]), math.sin(euler[0])
    cy, sy = math.cos(euler[1]), math.sin(euler[1])
    cz, sz = math.cos(euler[2]), math.sin(euler[2])
    return [
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx]
    ]

def generate_random_camera_batch(scene, batch_size):
    """
    Generates a batch of random camera poses on a sphere.
    
    Args:
        scene: Object containing scene parameters (seed, frame_current, sphere_radius, etc.)
        batch_size: Number of cameras to generate.
        
    Returns:
        cameras: List of camera dictionaries with 'location', 'rotation', 'fovy', 'near', 'far'.
    """
    # 1. Seed Initialization
    seed_val = (2654435761 * (scene.seed + 1)) ^ (805459861 * (scene.frame_current + 1))
    rng = random.Random(seed_val)
    
    cameras = []
    
    # Parameters
    radius = scene.sphere_radius
    scale = scene.sphere_scale
    rotation_euler = scene.sphere_rotation
    location = scene.sphere_location
    upper_views = scene.upper_views
    fovy = math.pi / 4  # Default 45 degrees
    near = 0.1
    far = 1000.0
    
    for _ in range(batch_size):
        # 2. Sample Spherical Coordinates
        theta = rng.random() * 2 * math.pi
        phi = math.acos(1 - 2 * rng.random())
        
        # 3. Compute Unit Vector
        sin_phi = math.sin(phi)
        cos_phi = math.cos(phi)
        
        ux = math.cos(theta) * sin_phi
        uy = math.sin(theta) * sin_phi
        
        uz = abs(cos_phi) if upper_views else cos_phi
            
        unit_vec = [ux, uy, uz]
        
        # 4. Scale and Transform Position
        scaled_vec = [unit_vec[i] * scale[i] for i in range(3)]
        local_pos = [scaled_vec[i] * radius for i in range(3)]
        
        # Apply rotation
        R = euler_to_rotation_matrix(rotation_euler)
        rotated_pos = [
            R[0][0]*local_pos[0] + R[0][1]*local_pos[1] + R[0][2]*local_pos[2],
            R[1][0]*local_pos[0] + R[1][1]*local_pos[1] + R[1][2]*local_pos[2],
            R[2][0]*local_pos[0] + R[2][1]*local_pos[1] + R[2][2]*local_pos[2]
        ]
        
        final_pos = [rotated_pos[i] + location[i] for i in range(3)]
        
        # 5. Define Camera Orientation
        at = [0.0, 0.0, 0.0]
        up = [0.0, 1.0, 0.0]
        
        # Compute camera rotation matrix
        forward = [at[i] - final_pos[i] for i in range(3)]
        norm = math.sqrt(sum(x*x for x in forward))
        forward = [x/norm for x in forward]
        
        right = [
            forward[1]*up[2] - forward[2]*up[1],
            forward[2]*up[0] - forward[0]*up[2],
            forward[0]*up[1] - forward[1]*up[0]
        ]
        norm_r = math.sqrt(sum(x*x for x in right))
        right = [x/norm_r for x in right]
        
        true_up = [
            right[1]*forward[2] - right[2]*forward[1],
            right[2]*forward[0] - right[0]*forward[2],
            right[0]*forward[1] - right[1]*forward[0]
        ]
        
        cam_rot = [right, true_up, [-x for x in forward]]
        
        # 6. Store Camera Data
        cameras.append({
            'location': final_pos,
            'rotation': cam_rot,
            'fovy': fovy,
            'near': near,
            'far': far
        })
        
    return cameras
```

**Edge Cases and Pitfalls:**
*   **Precision:** Clamp the input to $\arccos$ to $[-1, 1]$ to handle floating-point errors near boundaries [G].
*   **Upper Views:** If `scene.upper_views` is true, the z-component is absolute, restricting cameras to the upper hemisphere [S1, unofficial].
*   **Scale Factors:** If `scene.sphere_scale` contains zeros, the resulting positions will collapse to a lower-dimensional subspace [G].

## Subtopics

### [Random List Geometry Generator](19584-random-list-geometry-generator.md)
Generates a batch of $k$ random rays for a $D$-dimensional scanning volume, where origins are placed on the volume boundary and directions are adjusted to point inward. It differs from [Random Camera Batch Generation](2595-random-camera-batch-generation.md) by constraining ray origins to the volume boundary rather than sampling camera positions on a sphere, ensuring all rays intersect the interior.

## Operating characteristics
Not given in the sources.

## Background
Random Camera Batch Generation, often referred to as COS (Camera on Sphere), was introduced in BlenderNeRF, an unofficial implementation of NeRF for Blender [S1, unofficial]. It serves as an alternative to TTC, which relies on user-selected specific cameras [S1, unofficial].

## Sources
[S1] maximeraafat/BlenderNeRF, https://github.com/maximeraafat/BlenderNeRF, fetched 2026-10-26 (unofficial)
[S2] AlexandreBinninger/TetWeave, https://github.com/AlexandreBinninger/TetWeave, fetched 2026-10-27 (unofficial)
