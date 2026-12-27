# X-Ray Visualization

Also called: Average Density Projection, X-Ray Rendering, n-D X-ray projection

## Overview
X-Ray Visualization is a volume rendering technique that projects 3D (or n-D) data onto a 2D image by computing average density values along viewing rays [S1, unofficial][S2]. It simplifies the user interface for high-dimensional data exploration by making depth ordering irrelevant, thereby eliminating the need for occlusion exploration [S1, unofficial]. The method produces a grey-scale image where pixel intensity corresponds to the computed average density [S2].

## How it works
**Inputs and Outputs:**
- **Input:** A 3D scalar field (volume data), a viewing direction defined by rotation angles, and a step size for ray marching [S2].
- **Output:** A 2D grey-scale image where pixel intensity corresponds to the average density along the ray [S2].

**Data Structures:**
- **Volume Data:** A regular grid of scalar values representing density [S2].
- **View Parameters:** Rotation angles for X, Y, and Z axes in degrees, typically ranging from -360 to 360 [S2].

**Steps:**
1. **View Transformation:** Rotate the coordinate system or a system of $n$ axis vectors to set the viewing direction in n-D space [S1, unofficial].
2. **Ray Casting:** For each pixel, cast a ray through the volume data in the desired viewing direction [S2]. The ray is parameterized as $r(t) = \mathbf{o} + t\mathbf{d}$, where $\mathbf{o}$ is the camera origin and $\mathbf{d}$ is the normalized direction vector [G].
3. **Sampling:** March along the ray in discrete steps within the volume bounds, sampling density values at each step [S2].
4. **Average Calculation:** Compute the average density along the ray segment inside the volume [S2].
5. **Visualization:** Map the computed average density to a grey-scale intensity value for the corresponding pixel [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def xray_visualization(volume, bounds, width, height, step_size, ray_d):
    # volume: 3D array of scalars, shape (D, H, W)
    # bounds: (min_x, max_x, min_y, max_y, min_z, max_z)
    # step_size: float, distance between consecutive samples
    # ray_d: normalized direction vector [dx, dy, dz]
    image = [[0.0] * width for _ in range(height)]
    
    for y in range(height):
        for x in range(width):
            # Ray origin at pixel plane, direction transformed by view rotation [G]
            ray_o = [float(x), float(y), 0.0]
            
            density_sum = 0.0
            sample_count = 0
            t = 0.0
            
            # Calculate ray segment intersection with volume bounding box
            t_min = max((bounds[0] - ray_o[0]) / ray_d[0], (bounds[2] - ray_o[1]) / ray_d[1], (bounds[4] - ray_o[2]) / ray_d[2])
            t_max = min((bounds[1] - ray_o[0]) / ray_d[0], (bounds[3] - ray_o[1]) / ray_d[1], (bounds[5] - ray_o[2]) / ray_d[2])
            
            # March along ray within bounds
            while t <= t_max:
                pos = [ray_o[i] + t * ray_d[i] for i in range(3)]
                
                # Sample density at current position
                ix = max(0, min(len(volume[0][0]) - 1, int(pos[0])))
                iy = max(0, min(len(volume[0]) - 1, int(pos[1])))
                iz = max(0, min(len(volume) - 1, int(pos[2])))
                density = volume[iz][iy][ix]
                density_sum += density
                sample_count += 1
                
                t += step_size
            
            # Compute average density along the ray segment
            avg_density = density_sum / sample_count if sample_count > 0 else 0.0
            image[y][x] = avg_density
    return image
```

**Parameters:**
- **View Rotation:** Angles for X, Y, and Z axes in degrees (-360 to 360) [S2].
- **Step Size:** Not explicitly defined in sources, but implied to follow standard volume rendering raycasting conventions [S2].

**Edge Cases:**
- **Empty Rays:** If a ray does not intersect the volume, the average density is zero [G].
- **High-Dimensional Data:** For n>3, the method simplifies the interface by ignoring ordering, which reveals useful topological information despite the lack of depth cues [S1, unofficial].

## Subtopics

### n-D X-ray Projection
Extends the method to dimensions greater than 3, allowing users to explore high-dimensional data by rotating axis vectors without dealing with complex occlusion logic [S1, unofficial].

### Medical X-Ray Visualization
Applies the average density projection to medical imaging data, producing grey-scale images that highlight dense structures like bones or teeth [S2].

## Operating characteristics
- **Time Complexity:** $O(W \cdot H \cdot N)$, where $W$ and $H$ are image dimensions and $N$ is the number of samples per ray [G].
- **Memory Complexity:** $O(V)$, where $V$ is the size of the volume data [G].
- **Strengths:** Simplifies user interface for high-dimensional data; eliminates occlusion exploration [S1, unofficial].
- **Limitations:** Lacks depth cues [S1, unofficial].
- **When to Use:** When exploring high-dimensional data where occlusion exploration is cumbersome [S1, unofficial].
- **When Not to Use:** When precise depth ordering or occlusion cues are required, as the method explicitly ignores ordering [S1, unofficial].

## Background
The method was introduced by Bajaj et al. for n-dimensional volume rendering, aiming to simplify the user interface by performing X-ray projections where ordering is irrelevant [S1, unofficial]. It was demonstrated that this approach can reveal useful topological information in n-D space despite the lack of depth cues [S1, unofficial]. The implementation described by Lidy uses a raycasting algorithm similar to standard volume rendering but computes average density values for visualization [S2].

## Sources
[S1] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S2] VOLUME RENDERING Application by Thomas Lidy, https://www.cg.tuwien.ac.at/courses/Visualisierung/2001-2002/Ergebnisse/Beispiel1/LidyT/description.html, fetched 2026-10-29
