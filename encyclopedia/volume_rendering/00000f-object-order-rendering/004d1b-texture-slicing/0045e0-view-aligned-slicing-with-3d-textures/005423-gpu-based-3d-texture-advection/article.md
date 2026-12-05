# GPU-based 3D Texture Advection

Also called: 3D IBFV, LIC-type visualization

## Overview
GPU-based 3D Texture Advection is a rendering technique that visualizes vector fields by advecting a texture pattern through a 3D volume using view-aligned slicing [S1]. It solves the problem of visualizing unsteady flow structures by maintaining a continuous texture field that evolves according to the flow velocity, rather than compositing discrete splats [S1]. It sets itself apart from its sibling [Texture Advection](18803-texture-advection.md) by operating on a 3D grid volume rather than a continuous polygonal mesh [S1].

## How it works
The method consists of three sequential steps: texture advection, texture injection/blending, and volume rendering [S1].

**Inputs and Outputs:**
*   **Input:** A 3D vector field $F(x, t)$ defined on a grid; a scalar or vector noise texture $I_t$ (injection texture); previous advected texture $T_{t-\Delta t}$; time step $\Delta t$ [S1].
*   **Output:** A rendered image of the volume, where opacity and color are modulated by the advected texture properties (e.g., divergence, curl) [S1].

**Data Structures:**
*   **Vector Field $F$:** Stored as a 3D texture or structured grid [S1]. In the tested implementation, datasets were $128^3$ [S1].
*   **Texture $T$:** A 3D texture storing the advected property field $\rho(x,t)$ [S1].
*   **Injection Texture $I_t$:** A 3D texture containing the noise or seed values to be advected [S1].

**Algorithm Steps:**

1.  **Texture Advection:**
    The volume is advected slice-by-slice. For each point $x(t)$ in the current time step $t$, the source position $x(t-\Delta t)$ is calculated using the first-order Eulerian scheme [S1]:
    $$ x(t - \Delta t) = x(t) - \Delta t \cdot F(x(t), t) $$
    Here, $F(x(t), t)$ is the vector field evaluated at position $x(t)$ at time $t$, and $\Delta t$ is the integration step size [S1]. The value at $x(t-\Delta t)$ is sampled from the previous texture $T_{t-\Delta t}$ using tri-linear interpolation (as supported by the parent method) and stored as the advected component for $T_t$ [S1].

2.  **Texture Injection and Blending:**
    The newly advected texture is blended with an injection texture $I_t$ using multi-component weights $W_t$ and $V_t$ [S1]:
    $$ T_t = W_t \cdot T_{t-\Delta t} + V_t \cdot I_t $$
    Two specific settings for noise texture blending were tested [S1]:
    *   **Affine Combination:** An affine combination of values from $T_{t-\Delta t}$ is used to produce a fully opaque, Line Integral Convolution (LIC)-type volume [S1].
    *   **Space-Variant Scalar Injection:** Space-variant scalar injection weights $V_t$ are applied, as described in 3D IBFV [S1], allowing for variable opacity and feature highlighting [S1].

3.  **Property Evaluation and Rendering:**
    For each fragment rendered via view-aligned slicing, physical properties of the field are computed [S1].
    *   Properties such as velocity magnitude, determinant of the gradient tensor, magnitude of curl, helicity, and divergence are calculated [S1].
    *   Derivatives required for these properties are approximated using central differencing [S1].
    *   These properties are evaluated by the Multi-Dimensional Transfer Function (MDTF) to determine color and opacity [S1].
    *   The final image is generated using direct 3D texture-based volume rendering on the view-aligned slices [S1].

**Parameters:**
*   Integration step size $\Delta t$ [S1].
*   Noise texture blending settings: affine combination weights or space-variant scalar injection weights [S1].

**Edge Cases and Pitfalls:**
Not given in the sources.

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gpu_based_3d_texture_advection(vector_field, noise_texture, prev_texture, dt, grid_shape):
    """
    Performs GPU-based 3D texture advection for volume rendering.
    
    Args:
        vector_field: 3D array or texture representing F(x, t).
        noise_texture: 3D array or texture representing I_t.
        prev_texture: 3D array or texture representing T_{t-dt}.
        dt: Integration step size.
        grid_shape: Tuple (nx, ny, nz) defining the volume dimensions.
        
    Returns:
        current_texture: 3D array representing the newly advected texture T_t.
    """
    current_texture = [0.0] * (grid_shape[0] * grid_shape[1] * grid_shape[2])
    
    for z in range(grid_shape[2]):
        for y in range(grid_shape[1]):
            for x in range(grid_shape[0]):
                pos_current = (x, y, z)
                velocity = vector_field.sample(pos_current)
                pos_source = (pos_current[0] - dt * velocity[0],
                              pos_current[1] - dt * velocity[1],
                              pos_current[2] - dt * velocity[2])
                advected_value = prev_texture.sample(pos_source)
                injection_value = noise_texture.sample(pos_current)
                
                # W_t and V_t are multi-component weights; exact computation not specified in sources [G]
                weight_advect = 1.0
                weight_inject = 0.0
                
                idx = z * grid_shape[1] * grid_shape[0] + y * grid_shape[0] + x
                current_texture[idx] = weight_advect * advected_value + weight_inject * injection_value
                
    return current_texture
```

## Subtopics

### [Texture Advection](18803-texture-advection.md)
Visualizes vector fields by advecting texture on a continuous polygonal mesh. Choose when geometric continuity is preferred over voxel-based storage.

### [GPU-based 3D Texture Advection with Logical-to-Physical Mapping](19774-gpu-based-3d-texture-advection-with-logical-to-physical-mapp.md)
Optimizes the above method by mapping logical 3D grid memory to physical 2D texture memory. Choose when 3D texture update performance is a bottleneck on the target GPU.

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of voxels and time steps, dominated by the texture sampling and blending operations [S1].
*   **Memory Complexity:** Requires storage for the vector field, the advected texture, and the injection texture [S1].
*   **Performance:** Tested on steady (tornado, $128^3$) and unsteady (five jets, 2000 timesteps of $128^3$) datasets [S1]. The use of view-aligned slices leverages hardware-accelerated tri-linear interpolation [S1, 870-view-aligned-slicing-with-3d-textures.md].
*   **Strengths:** Produces LIC-type volumes that clearly show flow direction and structure; supports multi-dimensional transfer functions for rich property visualization [S1].
*   **Limitations:** Not given in the sources.

## Background
The system used for steady and unsteady flow is similar to the one presented by Weiskopf and Ertl [22] [S1]. It utilizes concepts from 3D IBFV [23] [S1]. The datasets were provided by the IDAV at the University of California, Davis [S1].

## Sources
[S1] Multi-dimensional Transfer Functions for Interactive 3D Flow Visualization, https://web.cs.ucdavis.edu/~hamann/ParkBudgeLinsenHamannJoy2004.pdf, fetched 2026-10-27
