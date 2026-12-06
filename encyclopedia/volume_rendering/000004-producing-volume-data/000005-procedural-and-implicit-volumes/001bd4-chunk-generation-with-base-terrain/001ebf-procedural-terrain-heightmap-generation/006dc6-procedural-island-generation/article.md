# Procedural Island Generation
## Overview
An algorithm to generate island heightmaps using flares, noise, erosion simulation, and slope-based coloring [S1, unofficial]. It ensures the generated terrain is surrounded by water by applying a radial distance-based multiplier, then enhances natural features through noise multiplication and power-law exaggeration [S1, unofficial].

## How it works
**Inputs:**
- Grid resolution $N \times N$ (square grid) [G].
- Island center $(c_x, c_y)$, typically $(0.5, 0.5)$ in normalized coordinates $[0, 1]$ [G].
- Island radius $R$, typically $0.5$ [G].
- Flare power $f > 0$ [S1, unofficial].
- Noise function $\text{Noise}(u, v)$ (e.g., cubic, Perlin, or simplex noise with octaves) [S1, unofficial].
- Exaggeration multiplier $m > 1$ [S1, unofficial].
- Exaggeration power $p > 1$ [S1, unofficial].
- Slope influence power $x \in [0, 1]$ [S1, unofficial].
- Color gradient function $\text{Gradient}(h)$ mapping height $h \in [0, 1]$ to color [S1, unofficial].

**Outputs:**
- Heightmap $H$ of size $N \times N$ with values in $[0, 1]$ [S1, unofficial].
- Colored island image [S1, unofficial].

**Data Structures:**
- 2D array `heightmap[N][N]` of floats [G].
- 2D array `normal[N][N]` of 3D vectors for slope calculation [G].

**Steps:**

1. **Apply Flare:** For each pixel $(i, j)$ at normalized coordinates $(u, v) \in [0, 1]^2$, calculate distance to center $d = \sqrt{(u - c_x)^2 + (v - c_y)^2}$, normalize to $d_{norm} = \min(1.0, d / R)$, and compute flare value $F = \left(\frac{\cos(\pi \cdot d_{norm}) + 1}{2}\right)^f$ [S1, unofficial]. Set `heightmap[i][j] = F` [S1, unofficial]. This ensures height is $1$ at the center and $0$ outside the island radius, surrounding the island with water [S1, unofficial].

2. **Add Noise:** For each pixel $(i, j)$, sample noise $n = \text{Noise}(u, v)$ and multiply: `heightmap[i][j] *= n` [S1, unofficial]. Coherent noise adds natural variation to the flared base [S1, unofficial].

3. **Exaggerate Features:** For each pixel $(i, j)$, let $h = \text{heightmap}[i][j]$ [S1, unofficial]. Apply power and multiplier: $h' = m \cdot h^p$ [S1, unofficial]. Since $h \in [0, 1]$ and $p > 1$, valleys shrink more than peaks, exaggerating mountains [S1, unofficial]. The multiplier $m > 1$ restores overall height scale [S1, unofficial].

4. **Cap Heights:** For each pixel $(i, j)$, if `heightmap[i][j] > 1.0`, set `heightmap[i][j] = 1.0` [S1, unofficial]. The source notes that heightmap values can exceed $1$ after exaggeration, and they are capped by subtracting $h - 1$ from the height value [S1, unofficial].

5. **Slope-Based Coloring:** For each pixel $(i, j)$, compute surface normal $\vec{n}$ using finite differences [G]. Let $\vec{u} = (0, 1, 0)$ be the upward unit vector [G]. Calculate modified height $h_{mod} = \left(h^{\vec{n} \cdot \vec{u}}\right)^x$ [S1, unofficial]. Sample color $C = \text{Gradient}(h_{mod})$ [S1, unofficial]. The dot product $\vec{n} \cdot \vec{u}$ ranges from $0$ to $1$; applying it as a power to $h$ increases the sampled height toward $1$ when the terrain is steep [S1, unofficial]. Lowering $x$ reduces the influence of terrain slope on the gradient sampling point [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def procedural_island_generation(N, f, m, p, x, noise_func, gradient_func):
    """
    Generate an island heightmap and color it.
    
    Args:
        N: Grid resolution (N x N).
        f: Flare power.
        m: Exaggeration multiplier (> 1).
        p: Exaggeration power (> 1).
        x: Slope influence power ([0, 1]).
        noise_func: Function noise_func(u, v) returning coherent noise.
        gradient_func: Function gradient_func(h) returning color for height h.
    
    Returns:
        colored_image: N x N list of RGB tuples.
    """
    heightmap = [[0.0] * N for _ in range(N)]
    normals = [[[0.0, 0.0, 0.0] for _ in range(N)] for _ in range(N)]
    
    # Step 1 & 2: Apply Flare and Noise
    for i in range(N):
        for j in range(N):
            u = i / (N - 1)
            v = j / (N - 1)
            d = math.sqrt((u - 0.5)**2 + (v - 0.5)**2)
            d_norm = min(1.0, d / 0.5)
            flare = ((math.cos(math.pi * d_norm) + 1) / 2) ** f
            heightmap[i][j] = flare * noise_func(u, v)
            
    # Step 3: Exaggerate Features
    for i in range(N):
        for j in range(N):
            h = heightmap[i][j]
            h = max(0.0, min(1.0, h))
            heightmap[i][j] = m * (h ** p)
            
    # Step 4: Cap Heights
    for i in range(N):
        for j in range(N):
            if heightmap[i][j] > 1.0:
                heightmap[i][j] = 1.0
                
    # Step 5: Compute Normals and Slope-Based Coloring
    u_vec = [0.0, 1.0, 0.0]
    colored_image = [[(0, 0, 0) for _ in range(N)] for _ in range(N)]
    
    for i in range(N):
        for j in range(N):
            h = heightmap[i][j]
            if 0 < i < N - 1 and 0 < j < N - 1:
                dx = heightmap[i][j + 1] - heightmap[i][j - 1]
                dy = heightmap[i + 1][j] - heightmap[i - 1][j]
                n = [-dx, -dy, 1.0]
                norm_len = math.sqrt(n[0]**2 + n[1]**2 + n[2]**2)
                normals[i][j] = [n[0] / norm_len, n[1] / norm_len, n[2] / norm_len]
            else:
                normals[i][j] = u_vec
                
            n = normals[i][j]
            dot = n[1]  # n . u_vec where u_vec = (0, 1, 0)
            
            if h == 0.0:
                h_mod = 0.0
            else:
                h_mod = (h ** dot) ** x
                
            colored_image[i][j] = gradient_func(h_mod)
            
    return colored_image
```

**Parameters:**
- $f$: Controls island edge sharpness. Increasing $f$ makes the island more pointy; decreasing it increases surface area [S1, unofficial].
- $m$: Multiplier $> 1$ to restore height after power law reduction [S1, unofficial].
- $p$: Power $> 1$ to exaggerate mountains [S1, unofficial].
- $x$: Slope influence power in $[0, 1]$. Lowering $x$ reduces the influence of terrain slope on gradient sampling [S1, unofficial].

**Edge Cases:**
- **Negative Noise:** If noise is negative, the flare multiplication results in negative heights. The source does not specify noise range, so clamping to $0$ is recommended [G].
- **Boundary Normals:** Normals at grid boundaries are undefined. Defaulting to the up vector is necessary [G].
- **Zero Height:** $0^{\text{dot}}$ is $0$, which is safe. However, if $h=0$ and dot=0, $0^0$ is undefined. The implementation handles this explicitly [G].

## Operating characteristics
- **Time Complexity:** $O(N^2)$ for grid traversal. Noise evaluation and normal computation are constant time per pixel [G].
- **Memory Complexity:** $O(N^2)$ for heightmap and normal storage [G].
- **Strengths:** Simple to implement, produces visually pleasing island shapes with water boundaries, computationally inexpensive, and easy to deploy on low-tech platforms [S1, unofficial].
- **Limitations:** Lacks geological realism as erosion is simulated via a power law rather than physical simulation [S1, unofficial].
- **When to Use:** Quick preview generation, low-tech platforms, and overview rendering of larger areas [S1, unofficial].
- **When Not to Use:** Not given in the sources.

## Background
Described by Job Talle in "Layered voxel rendering" [S1, unofficial]. The technique was noted as surprisingly easy to deploy on low-tech platforms, making it useful for quick preview purposes and rendering overviews of larger areas [S1, unofficial]. It generates decorated heightmaps that are translated into three-dimensional terrain, often decorated with trees and huts [S1, unofficial].

## Sources
[S1] Job Talle | Layered voxel rendering, https://jobtalle.com/layered_voxel_rendering.html, fetched 2026-10-28 (unofficial)
