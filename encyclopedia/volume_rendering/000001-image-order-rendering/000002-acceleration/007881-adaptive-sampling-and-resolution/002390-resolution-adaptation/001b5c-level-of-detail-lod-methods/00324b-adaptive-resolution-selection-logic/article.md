# Adaptive Resolution Selection Logic

## Overview
Adaptive Resolution Selection Logic is a method that dynamically adjusts the resolution of an auxiliary texture used in direct isosurface rendering to balance visual fidelity and performance [S1, unofficial]. It differs from sibling methods by analyzing specific artifact indicators (lone and tooth texels) in a rendered auxiliary texture to determine a global resolution reduction factor $n$ for the next frame, rather than using frustum culling or per-pixel refinement [S1, unofficial].

## How it works
**Inputs:**
- Current frame's auxiliary texture $T$ (rendered in the first pass) [S1, unofficial].
- User-defined quality threshold $S_{max}$ [S1, unofficial].
- Current resolution reduction factor $n_i$ [S1, unofficial].

**Outputs:**
- New resolution reduction factor $n_{i+1}$ for the next frame [S1, unofficial].

**Data Structures:**
- Auxiliary Texture $T$: A 2D texture containing the rendered isosurface information [S1, unofficial]. The size of $T$ is determined by $n$ [S1, unofficial]. If $n=1$, $T$ is full resolution; if $n>1$, $T$ is downsampled by a factor of $n$ [S1, unofficial].
- Texel Classification: Each texel in $T$ is classified as:
    - **Lone texel**: A texel containing the isosurface whose neighboring texels do not contain the isosurface [S1, unofficial].
    - **Tooth texel**: A texel containing the isosurface that has only one neighbor that also contains the isosurface [S1, unofficial].

**Steps:**
1. **Render Auxiliary Texture:** In the first pass, render the isosurface into texture $T$ using the current resolution factor $n_i$ [S1, unofficial].
2. **Copy Texture:** Copy texture $T$ from GPU memory to CPU memory [S1, unofficial].
3. **Analyze Texture:** On the CPU, iterate through all texels in $T$ to count the number of lone texels ($N_{lone}$) and tooth texels ($N_{tooth}$) [S1, unofficial].
4. **Calculate Ratio:** Compute the ratio $S_i$ of artifact texels to total texels:
   $$ S_i = \frac{N_{lone} + N_{tooth}}{TotalTexels} $$
   where $TotalTexels$ is the total number of texels in $T$ [S1, unofficial].
5. **Determine Thresholds:** Set $S_{min} = S_{max} / 2$ [S1, unofficial].
6. **Update Resolution Factor:** Calculate $n_{i+1}$ using the following logic:
   $$ n_{i+1} = \begin{cases} n_i & \text{if } S_{min} \le S_i \le S_{max} \\ n_i - 1 & \text{if } S_i > S_{max} \\ n_i + 1 & \text{if } S_i < S_{min} \end{cases} $$
   The range of $n$ is constrained to $[2, 5]$ [S1, unofficial].
7. **Render Final Image:** In the second pass, perform ray casting using the updated resolution factor $n_{i+1}$ (or $n_i$ if unchanged) to visualize the resulting image [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def update_resolution_factor(n_i, S_max, texture_T, width, height):
    """
    Calculate the next resolution factor based on artifact ratio.
    
    Args:
        n_i (int): Current resolution reduction factor.
        S_max (float): User-defined quality threshold.
        texture_T (list of bool): Flattened 2D grid of texels indicating isosurface presence.
        width (int): Width of the texture grid.
        height (int): Height of the texture grid.
        
    Returns:
        int: New resolution reduction factor n_{i+1}.
    """
    S_min = S_max / 2
    n_min = 2
    n_max = 5
    
    N_lone = 0
    N_tooth = 0
    
    # Step 3: Count lone and tooth texels using 8-connected neighborhood [G]
    for y in range(height):
        for x in range(width):
            idx = y * width + x
            if not texture_T[idx]:
                continue  # Skip non-isosurface texels
            
            neighbor_count = 0
            # Check 8-connected neighbors
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < height and 0 <= nx < width:
                        if texture_T[ny * width + nx]:
                            neighbor_count += 1
            
            if neighbor_count == 0:
                N_lone += 1
            elif neighbor_count == 1:
                N_tooth += 1
                
    # Step 4: Calculate ratio
    total_texels = width * height
    if total_texels == 0:
        return n_i  # Edge case: empty texture
        
    S_i = (N_lone + N_tooth) / total_texels
    
    # Step 6: Update resolution factor
    if S_min <= S_i <= S_max:
        n_next = n_i
    elif S_i > S_max:
        n_next = n_i - 1
    else:  # S_i < S_min
        n_next = n_i + 1
        
    # Clamp to valid range [S1, unofficial]
    n_next = max(n_min, min(n_max, n_next))
    
    return n_next
```

**Parameters:**
- $n$: Resolution reduction factor. Range $[2, 5]$. Lower $n$ means higher resolution. $n=1$ represents full size but is outside the standard operational range [S1, unofficial].
- $S_{max}$: User-defined quality threshold [S1, unofficial].
- $S_{min}$: Set to $S_{max} / 2$ [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Texture Dimensions:** The source does not specify whether $T$ must be square; neighbor indexing must correctly account for arbitrary width and height [G].
- **Neighbor Connectivity:** The source mentions "neighboring texels" without specifying 4-connected or 8-connected topology; 8-connected is used here as a standard implementation detail [G].
- **Performance Overhead:** The analysis runs on the CPU in parallel with the second rendering pass, so the frame time increases only by the cost of copying $T$ from GPU to CPU memory [S1, unofficial].

## Subtopics

### [Adaptive Quality Settings](25304-adaptive-quality-settings.md)
Adaptive Quality Settings is a volume rendering configuration that selects between discrete quality presets to manage visual output and interactivity. It differs from [Adaptive Resolution Selection Logic](6726-adaptive-resolution-selection-logic.md) by using global mode selection (Normal, Adaptive, Maximum) rather than dynamic per-pixel or per-tile resolution adaptation.

## Operating characteristics
- **Time Complexity:** The texture analysis and copy steps are $O(N)$ where $N$ is the number of texels in $T$ [S1, unofficial]. The ray casting step scales with the resolution factor $n$ [S1, unofficial].
- **Memory Complexity:** Requires storing the auxiliary texture $T$ and its CPU copy [S1, unofficial].
- **Performance:** The method increases frame time by the GPU-to-CPU copy cost but can reduce subsequent ray casting costs by lowering $n$ when quality is high [S1, unofficial].
- **Strengths:** Simple to implement, adaptive to scene complexity, and reduces aliasing artifacts [S1, unofficial].
- **Limitations:** Depends on CPU-GPU data transfer, may introduce latency in resolution changes, and requires careful tuning of $S_{max}$ [S1, unofficial].

## Background
The method was proposed in the paper "Adaptive Algorithm for Accelerating Direct Isosurface Rendering on GPU" [S1, unofficial]. It is used in direct isosurface rendering to accelerate performance by adapting the resolution of the auxiliary texture based on the visual quality of the rendered image [S1, unofficial].

## Sources
[S1] Adaptive Algorithm for Accelerating Direct Isosurface Rendering on GPU, https://doi.org/10.11989/jest.1674-862x.71013102, fetched 2026-10-30 (unofficial)
