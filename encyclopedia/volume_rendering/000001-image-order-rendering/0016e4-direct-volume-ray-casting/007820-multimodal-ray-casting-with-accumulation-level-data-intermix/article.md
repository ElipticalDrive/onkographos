# Multimodal Ray Casting with Accumulation-Level Data Intermixing

Also called: Data Intermixing, Front-to-Back Composition with Multimodal Data, Integrated Visualization, Multimodal Data Fusion in Ray Casting, Multimodal Ray Casting

## Overview
Multimodal Ray Casting with Accumulation-Level Data Intermixing is a direct volume rendering technique that integrates two or more spatially registered, complementary data volumes into a single image by fusing their contributions at the accumulation stage of the ray casting pipeline [S1]. Unlike methods that merge data at the image level or illumination level, this method decouples the determination of optical properties: one volume (typically anatomical, e.g., CT) drives the opacity $\alpha$, while another (typically functional, e.g., MRI or synthetic data) drives the color $\mathbf{c}$ [S1]. This separation allows for precise control over visibility and appearance, solving the problem of visualizing superposed features where structural context and functional information must be simultaneously displayed without one obscuring the other [S1].

## How it works
The method extends the standard front-to-back ray casting algorithm by maintaining two distinct data sources per ray [S1]. It assumes that the input volumes $V_1$ and $V_2$ have already undergone registration (spatial alignment) [S1]. The core innovation is the fusion step, which occurs during the accumulation phase, where samples from both volumes are combined to update the accumulated color and opacity [S1].

### Inputs and Outputs
*   **Inputs**:
    *   $V_1$: The primary volume, typically representing anatomical structure. Used to determine opacity [S1].
    *   $V_2$: The secondary volume, typically representing functional data or texture. Used to determine color [S1].
    *   $f_\alpha$: Opacity transfer function, mapping values from $V_1$ to opacity $\alpha$ [S1].
    *   $f_C$: Color transfer function, mapping values from $V_2$ to color $\mathbf{c}$ [S1].
    *   Ray parameters: Origin $\mathbf{o}$, direction $\mathbf{d}$, entry $t_{near}$, exit $t_{far}$, and step size $\Delta t$ (inherited from [Direct volume ray casting](19-direct-volume-ray-casting.md)) [G].
*   **Outputs**:
    *   Final pixel color $\mathbf{C}_{out}$ [S1].
    *   Final pixel opacity $\alpha_{out}$ [S1].

### Data Structures
For each pixel, the renderer maintains a state variable for the accumulated color and opacity [S1].
*   `acc_color`: A 3-component vector (RGB), initialized to $(0, 0, 0)$ [G].
*   `acc_alpha`: A scalar (A), initialized to $0.0$ [G].
At each sample step $i$, the following local variables are computed:
*   $\mathbf{x}_{1, s_i}$: The spatial coordinate in volume $V_1$ corresponding to sample $i$ [S1].
*   $\mathbf{x}_{2, s_i}$: The spatial coordinate in volume $V_2$ corresponding to sample $i$ [S1].
*   $v_1$: The scalar value $V_1(\mathbf{x}_{1, s_i})$ retrieved via interpolation [G].
*   $v_2$: The scalar value $V_2(\mathbf{x}_{2, s_i})$ retrieved via interpolation [G].
*   $\alpha_i$: The opacity contribution, computed as $f_\alpha(v_1)$ [S1].
*   $\mathbf{c}_i$: The color contribution, computed as $f_C(v_2)$ [S1].

### Algorithm Steps
1.  **Initialization**: For each pixel, initialize `acc_color` = $(0, 0, 0)$ and `acc_alpha` = $0.0$ [G].
2.  **Ray Traversal**: Iterate through sample indices $i = 0$ to $N-1$ along the ray segment $[t_{near}, t_{far}]$ [G].
3.  **Sampling**:
    *   Calculate the 3D position $\mathbf{p}_i$ along the ray [G].
    *   Map $\mathbf{p}_i$ to coordinates in $V_1$ to get $\mathbf{x}_{1, s_i}$ and sample $v_1 = V_1(\mathbf{x}_{1, s_i})$ [S1].
    *   Map $\mathbf{p}_i$ to coordinates in $V_2$ to get $\mathbf{x}_{2, s_i}$ and sample $v_2 = V_2(\mathbf{x}_{2, s_i})$ [S1].
4.  **Transfer Function Evaluation**:
    *   Compute opacity contribution: $\alpha_i = f_\alpha(v_1)$ [S1].
    *   Compute color contribution: $\mathbf{c}_i = f_C(v_2)$ [S1].
5.  **Accumulation (Data Intermixing)**:
    *   Update the accumulated color and opacity using the recursive front-to-back equations specific to multimodal data [S1]:
        $$
        \mathbf{C}_{acc} \leftarrow \mathbf{C}_{acc} + \mathbf{c}_i \cdot \alpha_i \cdot (1 - \alpha_{acc})
        $$
        $$
        \alpha_{acc} \leftarrow \alpha_{acc} + \alpha_i \cdot (1 - \alpha_{acc})
        $$
6.  **Termination**: If $\alpha_{acc} \geq 1.0$ (or a threshold close to 1.0), terminate the ray early [G].
7.  **Output**: The final `acc_color` and `acc_alpha` are written to the image buffer [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def multimodal_ray_casting(ray_origin, ray_direction, t_near, t_far, 
                           volume_v1, volume_v2, 
                           transfer_alpha, transfer_color, 
                           num_samples):
    """
    Renders a single pixel using accumulation-level data intermixing.
    
    Args:
        ray_origin: 3D vector (o)
        ray_direction: 3D vector (d), normalized
        t_near: float, entry point
        t_far: float, exit point
        volume_v1: Volume object for opacity (anatomy)
        volume_v2: Volume object for color (function)
        transfer_alpha: Function mapping v1 -> alpha
        transfer_color: Function mapping v2 -> color (RGB)
        num_samples: int, N
        
    Returns:
        color: 3D vector (RGB)
        alpha: float
    """
    dt = (t_far - t_near) / num_samples
    
    acc_color = [0.0, 0.0, 0.0]
    acc_alpha = 0.0
    
    for i in range(num_samples):
        # Sample at the center of each slab to avoid boundary bias [G]
        t = t_near + (i + 0.5) * dt
        p = ray_origin + ray_direction * t
        
        # Trilinear interpolation of volume values at p [G]
        v1_val = sample_volume(volume_v1, p)
        v2_val = sample_volume(volume_v2, p)
        
        # Compute optical properties from respective volumes
        alpha_i = transfer_alpha(v1_val)
        color_i = transfer_color(v2_val)
        
        # Accumulate using multimodal recursive equations [S1]
        weight = alpha_i * (1.0 - acc_alpha)
        
        acc_color[0] += color_i[0] * weight
        acc_color[1] += color_i[1] * weight
        acc_color[2] += color_i[2] * weight
        
        acc_alpha += weight
        
        # Early termination if fully opaque [G]
        if acc_alpha >= 1.0:
            break
            
    return acc_color, acc_alpha

def sample_volume(volume, p):
    """Performs trilinear interpolation on the volume at point p [G]."""
    # Standard trilinear interpolation implementation [G]
    pass
```

### Parameters and Edge Cases
*   **Registration**: The method strictly requires that $V_1$ and $V_2$ are spatially aligned [S1].
*   **Volume Roles**: $V_1$ is conventionally used for opacity (anatomy) and $V_2$ for color (function), but this is a design choice, not a mathematical constraint [S1].
*   **Precision**: Standard floating-point precision is sufficient for the accumulation steps [G]. However, if $V_1$ has very low opacity values, the color contribution from $V_2$ may be heavily attenuated, potentially requiring tone mapping or exposure adjustment in the final display stage [G].
*   **Degenerate Input**: If $V_1$ is empty or has zero opacity everywhere, the result is a black image (or background color) regardless of $V_2$, as $\alpha_{acc}$ remains 0 and no color is transmitted [S1].

## Subtopics

### Image-Level Fusion
Merges two rendered images at the image level after the ray casting process is complete [S1]. Simpler to implement but lacks the depth-based occlusion benefits of accumulation-level fusion [S1].

### Illumination-Level Fusion
Calculates opacity and color from a multi-volume illumination model at each sampling point [S1].

### Linked Feature Display
Displays modalities in separate windows with linked cursors [S1].

## Operating characteristics
*   **Time Complexity**: $O(N)$ per pixel, where $N$ is the number of samples [G]. The cost is effectively double that of single-volume rendering because two volumes must be sampled and two transfer functions evaluated per step [S1].
*   **Memory Complexity**: $O(V_1 + V_2)$ to store the two input volumes [G].
*   **Strengths**:
    *   Provides intuitive visual separation of structure (via opacity) and function (via color) [S1].
    *   Maintains correct depth occlusion because the accumulation is performed in screen space order [S1].
*   **Limitations**:
    *   Requires registration between modalities [S1].
    *   Does not account for light transport interactions between the two volumes (e.g., scattering from one into the other) [G].

## Background
The technique was introduced in the paper "Visualizing inner structures in multimodal volume data" [S1]. It emerged from the need to visualize complementary medical data, such as CT (anatomy) and MRI (function), in a single integrated view [S1]. The authors proposed "Data Intermixing" as a general framework for integrating multimodal data at different levels of the rendering pipeline, with the accumulation-level approach being a direct extension of Levoy's front-to-back rendering algorithm [S1]. The technique addresses the need to visualize complementary medical data, such as CT and MRI, in a single integrated view [S1].

## Sources
[S1] Visualizing inner structures in multimodal volume data, https://doi.org/10.1109/sibgra.2002.1167123, fetched 2026-10-27
