# Iteratively Increasing Resolution

Also called: Multi-resolution rendering strategy

## Overview
Iteratively Increasing Resolution is a rendering strategy that reduces render times by starting from a lower resolution and gradually increasing it to the target resolution [S1, S2, unofficial]. It solves the problem of high computational cost in iterative intersection algorithms (like sphere tracing) by performing coarse passes first and refining only where necessary [S1, S2, unofficial]. It is distinguished from its siblings by its reliance on cone-tracing to guarantee that no surface intersections are skipped when jumping between resolutions [S1, S2, unofficial].

## How it works
The method operates in an interactive, pass-based manner. Rendering tasks are grouped into passes executed within a single frame or across frames [S1, S2, unofficial]. Screen-sized textures store the state (e.g., distance traveled along the ray) for each pixel, allowing computation to continue incrementally if the camera or scene has not changed [S1, S2, unofficial].

### Inputs and Outputs
- **Inputs**: Signed Distance Function (SDF) or SDFE $f(\mathbf{x})$, ray origin $\mathbf{p}$, ray direction $\mathbf{v}$, current resolution $(\text{width}, \text{height})$, and previous pass state (distance traveled) [S1, S2, unofficial].
- **Outputs**: Final pixel color and depth, updated state textures for the next pass [S1, S2, unofficial].

### Data Structures
- **State Textures**: Two sets of canvas-sized textures are used for ping-ponging (read/write alternation) [S2, unofficial].
    - **Depth/Distance Texture**: Stores the distance traveled along the ray for each pixel [S1, S2, unofficial].
    - **Color/State Texture**: Stores accumulated color or intermediate rendering state [S1, S2, unofficial].
- **Sampling**: Upon resolution change, nearest neighbor sampling is used for depth fetches, while bilinear interpolation is used for color lookups [S1, S2, unofficial].

### Algorithm Steps
1. **Initialization**: Start at a low resolution. Initialize state textures with zero distance or initial ray parameters [S1, S2, unofficial].
2. **Pass Execution**:
    - For each pixel, perform cone-tracing using the current resolution's parameters [S1, S2, unofficial].
    - Update the distance traveled along the ray [S1, S2, unofficial].
    - Store the updated state in the output texture [S1, S2, unofficial].
3. **Resolution Increase**:
    - If the target resolution is not reached, increase the resolution [S1, S2, unofficial].
    - The starting position for each new pixel in the higher resolution is always the closest pixel in the previous resolution [S1, S2, unofficial].
    - Update the resolution parameters $(\text{width}, \text{height})$ and the scaling factor $\alpha$ [S1, S2, unofficial].
4. **Termination**: Stop when the target resolution is reached and the ray has intersected the surface or exited the scene [S1, S2, unofficial].

### Cone-Tracing and Safety
To ensure no surface point is skipped when increasing resolution, the algorithm uses cone-tracing [S1, S2, unofficial]. A cone is defined around the ray such that no surface point lies inside it [S1, S2, unofficial]. This guarantees that for any smaller new cone starting from where the previous cone stopped, no intersection is skipped [S1, S2, unofficial].

The terminating condition for the pixel cone, assuming rectangular pixels, is:
$$ f(\mathbf{p} + t\mathbf{v}) < \frac{\sqrt{2} \cdot t}{\sqrt{\text{width}^2 + \text{height}^2}} $$
where $\text{width} \cdot \text{height}$ is the total number of pixels [S1, S2, unofficial].

### Modified SDFE for Stability
To incorporate the termination condition into the SDFE and avoid special termination checks, a modified one-dimensional SDFE $F(t)$ is used [S1, S2, unofficial].

Let $\alpha$ be a scaling factor derived from the resolution:
$$ \alpha := \frac{\sqrt{2}}{\sqrt{\text{width}^2 + \text{height}^2}} $$
Let $g(t) := f(\mathbf{p} + t\mathbf{v}) - \alpha \cdot t$. Since $f$ is an SDFE, its Lipschitz constant $\text{Lip } f \leq 1$. The Lipschitz constant of $g$ is bounded by:
$$ \text{Lip } g \leq \text{Lip } f + \text{Lip}(t \rightarrow \alpha \cdot t) \leq 1 + \alpha $$
The modified SDFE $F(t)$ is defined as:
$$ F(t) = \frac{f(\mathbf{p} + t\mathbf{v})}{1 + \alpha} - \frac{\alpha}{1 + \alpha} \cdot t $$
This transformation efficiently offsets the surface by a value that increases with distance, ensuring stability and that the algorithm does not overstep the nonzero boundary [S1, S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def iteratively_increasing_resolution(ray_origin, ray_direction, sdf_function, target_width, target_height, max_passes=10):
    """
    Renders a ray using iteratively increasing resolution with cone-tracing.
    
    Args:
        ray_origin: vec3, origin of the ray.
        ray_direction: vec3, direction of the ray.
        sdf_function: function, signed distance function f(x).
        target_width: int, target screen width.
        target_height: int, target screen height.
        max_passes: int, maximum number of resolution passes.
        
    Returns:
        distance: float, total distance traveled.
    """
    # Initialize state
    current_width = max(1, target_width // 4)  # Start at 1/4 resolution
    current_height = max(1, target_height // 4)
    distance_traveled = 0.0
    
    for pass_idx in range(max_passes):
        # Calculate alpha for current resolution
        alpha = math.sqrt(2.0) / math.sqrt(current_width**2 + current_height**2)
        
        # Perform cone-tracing steps using the modified SDFE F(t)
        # F(t) approximates the safe travel distance
        while True:
            current_point = ray_origin + distance_traveled * ray_direction
            f_val = sdf_function(current_point)
            
            # Compute step size from modified SDFE
            step = (f_val - alpha * distance_traveled) / (1.0 + alpha)
            
            if step <= 1e-6:
                # Terminated by cone condition (f < alpha*t) or surface intersection (f <= 0)
                break
                
            distance_traveled += step
            
        # Update state textures (simulated here)
        # In a real implementation, distance_traveled would be written to the depth texture
        
        # Check if resolution should be increased
        if current_width < target_width and current_height < target_height:
            # Increase resolution
            # The starting position for each new pixel is the closest pixel in the previous resolution.
            # This is handled by texture sampling in the next pass.
            current_width = min(target_width, current_width * 2)
            current_height = min(target_height, current_height * 2)
        else:
            # Target resolution reached
            break
            
    return distance_traveled
```

### Edge Cases and Pitfalls
- **Precision**: The transformation $F(t)$ offsets the surface by a value that increases with distance. The Lipschitz constant of $F$ is bounded by $1 + \alpha$, ensuring stability [S2, unofficial]. For low resolutions, $\alpha$ is larger, providing a larger safety margin. For very high resolutions, $\alpha$ becomes small, and the offset becomes negligible [S2, unofficial].
- **Boundaries**: When increasing resolution, nearest neighbor sampling is used for depth fetches, while bilinear interpolation is used for color lookups [S1, S2, unofficial].
- **Degenerate Input**: If the ray does not intersect the surface, the algorithm will terminate when the termination condition $f(\mathbf{p} + t\mathbf{v}) < \alpha \cdot t$ is met, ensuring the ray has exited the scene or passed the surface [S1, S2, unofficial].

## Subtopics

### Single-scale Training and Multi-scale Testing Protocol
A training and evaluation protocol designed to simulate zoom-in effects and test anti-aliasing performance across resolutions by training at a single downsampled resolution and rendering at multiple higher scales [S4, unofficial].
- **Definition**: Train a model on data downsampled by a fixed factor (e.g., 4×) and evaluate at progressively higher resolutions (1×, 2×, and 4× relative to training resolution) [S4, unofficial].
- **Steps**:
    1. Define the dataset's default resolution (e.g., 1352×1014) as the full resolution baseline [S4, unofficial].
    2. Downsample training data by a fixed factor (e.g., 4×) and train the model exclusively on this lower resolution [S4, unofficial].
    3. Evaluate rendering quality at progressively higher resolutions (1×, 2×, and 4× relative to the training resolution) [S4, unofficial].
    4. When comparing against baselines like Mip-Splatting, integrate the baseline into the pipeline and ensure consistency in maximum sampling frequency computation between both methods [S4, unofficial].
- **When to choose**: Use this protocol when evaluating the anti-aliasing capabilities of a rendering method that supports multi-resolution rendering, particularly for Gaussian Splatting variants like 4DGS [S4, unofficial].

## Operating characteristics
- **Time Complexity**: The total render time is reduced because the majority of the scene is processed at lower resolutions. The cost of higher resolution passes is limited to areas where the surface is close or details are fine [S1, S2, unofficial].
- **Memory Complexity**: Requires storage for state textures (depth and color) at the current resolution. Since textures are ping-ponged, the memory usage is proportional to the target resolution [S2, unofficial].
- **Strengths**:
    - Guarantees no intersections are skipped due to cone-tracing [S1, S2, unofficial].
    - Compatible with any sphere tracing variant [S1, S2, unofficial].
- **Limitations**:
    - Requires careful management of state textures and resolution changes [S1, S2, unofficial].
- **When to use**: Use when rendering SDF-based scenes with interactive requirements, where reducing render time is critical and the scene complexity varies spatially [S1, S2, unofficial].
- **When not to use**: Avoid for scenes where the surface is uniformly complex and high resolution is needed everywhere, as the overhead of resolution management may not be justified [S1, S2, unofficial].

## Background
The method was introduced by Csaba Bálint and Gábor Valasek in their 2018 paper "Accelerating Sphere Tracing" [S1, S2, unofficial]. It builds on the concept of sphere tracing introduced by Hart in 1994 [S1, S2, unofficial]. The paper presents two main contributions: improvements to sphere tracing algorithms (relaxed and enhanced sphere tracing) and a multi-resolution rendering strategy that can be used with any sphere tracing variant [S1, S2, unofficial]. The implementation was done in GLSL using a C++ test application [S2, unofficial].

## Sources
[S1] Accelerating Sphere Tracing, https://doi.org/10.2312/egs.20181037, fetched 2026-10-26 (unofficial)
[S2] (PDF) Accelerating Sphere Tracing - ResearchGate, https://www.researchgate.net/publication/329152815_Accelerating_Sphere_Tracing, fetched 2026-11-04 (unofficial)
[S3] Alias-free 4D Gaussian Splatting, https://arxiv.org/abs/2511.18367v1, fetched 2026-10-26 (unofficial)
[S4] Alias-free 4D Gaussian Splatting, https://arxiv.org/abs/2511.18367v1, fetched 2026-10-26 (unofficial)
