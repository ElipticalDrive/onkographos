# Iteratively Increasing Resolution

Also called: Multi-resolution rendering strategy

## Overview
Iteratively Increasing Resolution is a rendering strategy that reduces render times by starting from a lower resolution and gradually increasing it to the target resolution [S1, unofficial][S2, unofficial][S3, unofficial]. It solves the problem of high computational cost in iterative intersection algorithms like sphere tracing by performing coarse passes first and refining where necessary [S1, unofficial][S2, unofficial][S3, unofficial]. It is distinguished from its siblings by its reliance on cone-tracing to guarantee that no surface intersections are skipped when jumping between resolutions [S1, unofficial][S2, unofficial][S3, unofficial].

## How it works
The method operates in an interactive, pass-based manner [S1, unofficial][S2, unofficial][S3, unofficial]. Rendering tasks are grouped into passes executed within a single frame or across frames [S1, unofficial][S2, unofficial][S3, unofficial]. Screen-sized textures store the state (e.g., distance traveled along the ray) for each pixel, allowing computation to continue incrementally if the camera or scene has not changed [S1, unofficial][S2, unofficial][S3, unofficial].

### Inputs and Outputs
- **Inputs**: Signed Distance Function (SDF) or SDFE $f(\mathbf{x})$, ray origin $\mathbf{p}$, ray direction $\mathbf{v}$, current resolution $(\text{width}, \text{height})$, and previous pass state (distance traveled) [S1, unofficial][S2, unofficial][S3, unofficial].
- **Outputs**: Final pixel color and depth, updated state textures for the next pass [S1, unofficial][S2, unofficial][S3, unofficial].

### Data Structures
- **State Textures**: Two sets of canvas-sized textures are used for ping-ponging (read/write alternation) [S1, unofficial][S2, unofficial][S3, unofficial].
- **Depth/Distance Texture**: Stores the distance traveled along the ray for each pixel [S1, unofficial][S2, unofficial][S3, unofficial].
- **Color/State Texture**: Stores accumulated color or intermediate rendering state [S1, unofficial][S2, unofficial][S3, unofficial].
- **Sampling**: Upon resolution change, nearest neighbor sampling is used for depth fetches, while bilinear interpolation is used for color lookups [S1, unofficial][S2, unofficial][S3, unofficial].

### Algorithm Steps
1. **Initialization**: Start at a lower resolution [S1, unofficial][S2, unofficial][S3, unofficial]. Initialize state textures with zero distance or initial ray parameters [G].
2. **Pass Execution**: For each pixel, perform cone-tracing using the current resolution's parameters [S1, unofficial][S2, unofficial][S3, unofficial]. Update the distance traveled along the ray [S1, unofficial][S2, unofficial][S3, unofficial]. Store the updated state in the output texture [S1, unofficial][S2, unofficial][S3, unofficial].
3. **Resolution Increase**: Resolution is changed dynamically between passes to optimize render time [S1, unofficial][S2, unofficial][S3, unofficial]. The starting position for each new pixel in the higher resolution is always the closest pixel in the previous resolution [S1, unofficial][S2, unofficial][S3, unofficial]. Update the resolution parameters $(\text{width}, \text{height})$ and the scaling factor $\alpha$ [S1, unofficial][S2, unofficial][S3, unofficial].
4. **Termination**: Stop when the target resolution is reached and the ray has intersected the surface or exited the scene [S1, unofficial][S2, unofficial][S3, unofficial].

### Cone-Tracing and Safety
To ensure no surface point is skipped when increasing resolution, the algorithm uses cone-tracing [S1, unofficial][S2, unofficial][S3, unofficial]. A cone is defined around the ray such that no surface point lies inside it [S1, unofficial][S2, unofficial][S3, unofficial]. This guarantees that for any smaller new cone starting from where the previous cone stopped, no intersection is skipped [S1, unofficial][S2, unofficial][S3, unofficial].

The terminating condition for the pixel cone, assuming rectangular pixels, is:
$$ f(\mathbf{p} + t\mathbf{v}) < \frac{\sqrt{2} \cdot t}{\sqrt{\text{width}^2 + \text{height}^2}} $$
where $\text{width} \cdot \text{height}$ is the total number of pixels [S1, unofficial][S2, unofficial][S3, unofficial].

### Modified SDFE for Stability
To incorporate the termination condition into the SDFE and avoid special termination checks, a modified one-dimensional SDFE $F(t)$ is used [S1, unofficial][S2, unofficial][S3, unofficial].

Let $\alpha$ be a scaling factor derived from the resolution:
$$ \alpha := \frac{\sqrt{2}}{\sqrt{\text{width}^2 + \text{height}^2}} $$
Let $g(t) := f(\mathbf{p} + t\mathbf{v}) - \alpha \cdot t$ [S1, unofficial][S2, unofficial][S3, unofficial]. Since $f$ is an SDFE, its Lipschitz constant $\text{Lip } f \leq 1$ [S1, unofficial][S2, unofficial][S3, unofficial]. The Lipschitz constant of $g$ is bounded by:
$$ \text{Lip } g \leq \text{Lip } f + \text{Lip}(t \rightarrow \alpha \cdot t) \leq 1 + \alpha $$
The modified SDFE $F(t)$ is defined as:
$$ F(t) = \frac{f(\mathbf{p} + t\mathbf{v})}{1 + \alpha} - \frac{\alpha}{1 + \alpha} \cdot t $$
This transformation efficiently offsets the surface by a value that increases with distance, ensuring stability and that the algorithm does not overstep the nonzero boundary [S1, unofficial][S2, unofficial][S3, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def iteratively_increasing_resolution(ray_origin, ray_direction, sdf_function, target_width, target_height, max_passes=10):
    """
    Renders a ray using iteratively increasing resolution with cone-tracing.
    
    Args:
        ray_origin: tuple(float, float, float), origin of the ray.
        ray_direction: tuple(float, float, float), direction of the ray.
        sdf_function: callable, signed distance function f(x).
        target_width: int, target screen width.
        target_height: int, target screen height.
        max_passes: int, maximum number of resolution passes.
        
    Returns:
        distance: float, total distance traveled.
    """
    # Initialization: Start at a lower resolution [S1, unofficial][S2, unofficial][S3, unofficial]
    current_width = max(1, target_width // 2)
    current_height = max(1, target_height // 2)
    distance_traveled = 0.0
    
    for pass_idx in range(max_passes):
        # Calculate alpha for current resolution [S1, unofficial][S2, unofficial][S3, unofficial]
        alpha = math.sqrt(2.0) / math.sqrt(current_width**2 + current_height**2)
        
        # Perform cone-tracing steps using the modified SDFE F(t)
        while True:
            current_point = (
                ray_origin[0] + distance_traveled * ray_direction[0],
                ray_origin[1] + distance_traveled * ray_direction[1],
                ray_origin[2] + distance_traveled * ray_direction[2]
            )
            f_val = sdf_function(current_point)
            
            # Compute step size from modified SDFE: F(t) = f(p+tv)/(1+alpha) - (alpha/(1+alpha))*t
            step = (f_val / (1.0 + alpha)) - (alpha / (1.0 + alpha)) * distance_traveled
            
            if step <= 1e-6:
                # Terminated by cone condition (f < alpha*t) or surface intersection (f <= 0)
                break
                
            distance_traveled += step
            
        # Update state textures (simulated here)
        # In a real implementation, distance_traveled would be written to the depth texture
        
        # Check if resolution should be increased [S1, unofficial][S2, unofficial][S3, unofficial]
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
- **Precision**: The transformation $F(t)$ offsets the surface by a value that increases with distance. The Lipschitz constant of $F$ is bounded by $1 + \alpha$, ensuring stability [S1, unofficial][S2, unofficial][S3, unofficial]. For low resolutions, $\alpha$ is larger, providing a larger safety margin [G]. For very high resolutions, $\alpha$ becomes small, and the offset becomes negligible [G].
- **Boundaries**: When increasing resolution, nearest neighbor sampling is used for depth fetches, while bilinear interpolation is used for color lookups [S1, unofficial][S2, unofficial][S3, unofficial].
- **Degenerate Input**: If the ray does not intersect the surface, the algorithm will terminate when the termination condition $f(\mathbf{p} + t\mathbf{v}) < \alpha \cdot t$ is met, ensuring the ray has exited the scene or passed the surface [S1, unofficial][S2, unofficial][S3, unofficial].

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
- **Time Complexity**: The total render time is reduced because the majority of the scene is processed at lower resolutions [S1, unofficial][S2, unofficial][S3, unofficial]. Varying resolution between passes often yields shorter rendering times while achieving the same final resolution and perceptually equivalent image quality [S1, unofficial][S2, unofficial][S3, unofficial].
- **Memory Complexity**: Requires storage for two sets of canvas-sized textures for ping-ponging [S1, unofficial][S2, unofficial][S3, unofficial]. The memory usage is fixed at the canvas (target) resolution, not proportional to the intermediate rendering resolutions [S1, unofficial][S2, unofficial][S3, unofficial].
- **Strengths**:
    - Guarantees no intersections are skipped due to cone-tracing [S1, unofficial][S2, unofficial][S3, unofficial].
    - Compatible with any sphere tracing variant [S1, unofficial][S2, unofficial][S3, unofficial].
- **Limitations**:
    - Requires managing screen-sized state textures and dynamic resolution changes between passes [S1, unofficial][S2, unofficial][S3, unofficial].
- **When to use**: Use when rendering SDF-based scenes with interactive requirements, where reducing render time is critical and the scene complexity varies spatially [S1, unofficial][S2, unofficial][S3, unofficial].
- **When not to use**: Avoid for scenes where the surface is uniformly complex and high resolution is needed everywhere, as the overhead of resolution management may not be justified [S1, unofficial][S2, unofficial][S3, unofficial].

## Background
The method was introduced by Csaba Bálint and Gábor Valasek in their 2018 paper "Accelerating Sphere Tracing" [S1, unofficial][S2, unofficial][S3, unofficial]. It builds on the concept of sphere tracing introduced by Hart in 1994 [S1, unofficial][S2, unofficial][S3, unofficial]. The paper presents two main contributions: improvements to sphere tracing algorithms (relaxed and enhanced sphere tracing) and a multi-resolution rendering strategy that can be used with any sphere tracing variant [S1, unofficial][S2, unofficial][S3, unofficial]. The implementation was done in GLSL using a C++ test application [S2, unofficial].

## Sources
[S1] Accelerating Sphere Tracing, https://doi.org/10.2312/egs.20181037, fetched 2026-10-26 (unofficial)
[S2] (PDF) Accelerating Sphere Tracing - ResearchGate, https://www.researchgate.net/publication/329152815_Accelerating_Sphere_Tracing, fetched 2026-11-04 (unofficial)
[S3] Accelerating Sphere Tracing, https://people.inf.elte.hu/csabix/publications/articles/eurographics-2018-shortpaper.pdf, fetched 2026-10-28 (unofficial)
[S4] Alias-free 4D Gaussian Splatting, https://arxiv.org/abs/2511.18367v1, fetched 2026-10-26 (unofficial)
