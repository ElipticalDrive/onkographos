# Multi-Resolution Sphere Tracing

Also called: Gradually increasing resolution

## Overview
Multi-Resolution Sphere Tracing is a rendering strategy that improves performance by gradually increasing the resolution of the sphere tracing process across multiple render passes [S1, S2, unofficial]. It leverages the observation that rays have already been traced far along during lower-resolution passes, reducing the computational load for the final high-resolution steps [S2, unofficial]. Unlike single-resolution sphere tracing, this method trades off initial precision for speed, offering performance gains that depend on the convergence speed of the underlying tracing algorithm [S1, S2, unofficial].

## How it works
The method executes sphere tracing in a sequence of $N$ render passes [S1, S2, unofficial]. Each pass $i$ (where $i=1 \dots N$) operates at a specific resolution ratio $R_i$ and consumes a specific fraction of the total allowed iterations $I_{total}$ [S1, S2, unofficial].

### Inputs and Outputs
*   **Input**: Total iteration budget $I_{total}$, number of resolution steps $N$, ray origin $\mathbf{o}$, ray direction $\mathbf{d}$, distance field function $S(\mathbf{x})$, hit threshold $\epsilon$, and miss threshold $T_{max}$ [G].
*   **Output**: Final surface intersection point or color for each pixel [G].

### Data Structures and Parameters
The method requires two precomputed arrays based on the chosen schedule [S1, S2, unofficial]:
1.  **Resolution Ratios**: An array $R$ of size $N$, where $R_i$ is the resolution of pass $i$ relative to the final target resolution [S1, S2, unofficial].
2.  **Iteration Fractions**: An array $F$ of size $N$, where $F_i$ is the fraction of total iterations allocated to pass $i$ [S1, S2, unofficial].

The specific values for $R$ and $F$ are determined by the number of passes $N$, as detailed below [S1, S2, unofficial].

### Resolution Schedules
The sources provide specific resolution ratios for $N=2, 4, 6$ passes [S1, S2, unofficial]:
*   **Two passes ($N=2$)**: $R = [1/2, 1]$ and $F = [1/8, 7/8]$ [S1, S2, unofficial].
*   **Four passes ($N=4$)**: $R = [1/4, 1/2, 3/4, 1]$ and $F = [1/8, 1/8, 1/8, 5/8]$ [S1, S2, unofficial].
*   **Six passes ($N=6$)**: $R = [1/6, 1/3, 1/2, 2/3, 5/6, 1]$ and $F = [1/8, 1/8, 1/8, 1/8, 1/8, 3/8]$ [S1, S2, unofficial].

For other values of $N$, the sources do not provide a general formula [S1, S2, unofficial]. The pattern suggests that the first $N-1$ passes share the remaining iterations equally after the last pass takes a large portion, but the exact distribution for arbitrary $N$ is not given in the sources [S1, S2, unofficial].

### Algorithm Steps
1.  **Initialize**: Set current ray position $\mathbf{p} = \mathbf{o}$ and normalize the ray direction $\mathbf{d} \leftarrow \mathbf{d} / \|\mathbf{d}\|$ [G].
2.  **Loop over passes** $i$ from $1$ to $N$:
    a.  **Calculate Iterations**: Determine the number of iterations for this pass: $I_i = \lfloor F_i \times I_{total} \rfloor$ [G].
    b.  **Set Resolution**: Configure the renderer or sampling grid to resolution ratio $R_i$ [G].
    c.  **Trace**: Perform sphere tracing for all active rays using $I_i$ iterations [S2, unofficial].
        *   For each ray, start from its current position $\mathbf{p}$.
        *   Execute the standard sphere tracing loop for $I_i$ steps:
            $$ \mathbf{p} \leftarrow \mathbf{p} + S(\mathbf{p}) \frac{\mathbf{d}}{\|\mathbf{d}\|} $$
        *   If $S(\mathbf{p}) < \epsilon$ (hit), mark ray as hit and break loop for this ray [G].
        *   If $S(\mathbf{p}) > T_{max}$ (miss), mark ray as miss and break loop for this ray [G].
    d.  **Update Position**: The final $\mathbf{p}$ after pass $i$ becomes the starting position for pass $i+1$ [G].
3.  **Finalize**: After pass $N$, the rays are at full resolution [G]. Any remaining rays that have not hit or missed are considered incomplete or handled by a fallback strategy [G].

### Pseudocode
```python
def multi_resolution_sphere_trace(ray_o, ray_d, total_iterations, distance_field, epsilon, t_max):
    # Define schedules for N=2, 4, 6 as per sources
    # For general implementation, these arrays must be provided or computed.
    # Here we assume a schedule is provided as input for clarity, 
    # though the sources only specify 2, 4, 6.
    
    # Example schedule for N=2
    resolution_ratios = [0.5, 1.0]
    iteration_fractions = [1/8, 7/8]
    num_passes = len(resolution_ratios)
    
    current_pos = ray_o
    ray_d = ray_d / length(ray_d)  # Normalize direction to fix unit mismatch [G]
    
    for i in range(num_passes):
        # Calculate iterations for this pass
        iterations_this_pass = int(iteration_fractions[i] * total_iterations)
        
        # If no iterations left, break
        if iterations_this_pass <= 0:
            break
            
        # Perform sphere tracing for this pass
        for step in range(iterations_this_pass):
            # Evaluate distance field
            dist = distance_field(current_pos)
            
            # Check for hit
            if dist < epsilon:
                return current_pos, True # Hit
            
            # Check for miss
            if dist > t_max:
                return current_pos, False # Miss
            
            # Advance ray with minimum step guard to prevent zero-step loops [G]
            step_size = max(dist, 1e-4)
            current_pos = current_pos + step_size * ray_d
            
    return current_pos, False # Incomplete or Miss
```

### Edge Cases and Pitfalls
*   **Equal Subdivision**: Subdividing iterations equally into render passes results in inferior performance compared to the optimized patterns (e.g., 1/8, 7/8) [S1, S2, unofficial].
*   **Algorithm Convergence**: Algorithms that converge slower (like basic sphere tracing) expect a smaller gain from the multi-resolution strategy compared to faster-converging algorithms [S1, S2, unofficial].
*   **Precision**: Lower resolution passes may introduce positional errors if the distance field evaluation is coarse [G]. However, since the ray starts closer to the surface in subsequent passes, the impact is mitigated [S2, unofficial].

## Operating characteristics
*   **Performance Gain**: Multi-resolution strategy offers improvement for all algorithms, but the scale depends on the algorithm [S2, unofficial]. Enhanced sphere tracing gains up to 20% with two resolutions [S1, S2, unofficial].
*   **Complexity**: The total number of iterations remains $I_{total}$, but the cost per iteration decreases in earlier passes due to lower resolution [G]. The overhead of managing multiple passes and ray state updates is not quantified in the sources [S1, S2, unofficial].
*   **Strengths**: Reduces computation for final high-resolution steps by leveraging prior tracing progress [S2, unofficial].
*   **Limitations**: Gains are smaller for slow-converging algorithms [S1, S2, unofficial]. The optimal resolution change strategy is subject to further research [S1, S2, unofficial].

## Background
Multi-Resolution Sphere Tracing was presented as part of the paper "Accelerating Sphere Tracing" [S1, S2, unofficial]. The paper introduced two strategies: enhancing the sphere tracing algorithm itself and altering the manner in which it is applied (multi-resolution) [S1, S2, unofficial]. The multi-resolution approach was validated by comparing it to single-pass, single-resolution test cases [S1, S2, unofficial]. The project was supported by the European Union, co-financed by the European Social Fund (EFOP-3.6.3-VEKOP-16-2017-00001) [S1, S2, unofficial].

## Sources
[S1] Accelerating Sphere Tracing, https://doi.org/10.2312/egs.20181037, fetched 2026-10-26 (unofficial)
[S2] (PDF) Accelerating Sphere Tracing - ResearchGate, https://www.researchgate.net/publication/329152815_Accelerating_Sphere_Tracing, fetched 2026-11-04 (unofficial)
