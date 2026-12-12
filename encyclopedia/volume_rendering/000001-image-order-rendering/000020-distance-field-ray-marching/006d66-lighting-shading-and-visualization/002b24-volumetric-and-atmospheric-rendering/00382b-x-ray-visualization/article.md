# X-Ray Visualization

Also called: Average Density Projection, X-Ray Rendering, n-D X-ray projection

## Overview
X-Ray Visualization is a volume rendering technique that projects n-dimensional data onto a 2D image by computing the average density along viewing rays [S2]. It simplifies the user interface for high-dimensional (n>3) data exploration by making depth ordering irrelevant, thereby eliminating the need for occlusion exploration [S1, unofficial]. The method produces a grey-scale image where pixel intensity corresponds to the computed average density [S2].

## How it works
**Inputs and Outputs:**
- **Input:** An n-dimensional scalar field (volume data), a viewing direction defined by rotating axis vectors, and a step size for ray marching [S1, unofficial][S2].
- **Output:** A 2D grey-scale image where pixel intensity corresponds to the average density along the ray [S2].

**Data Structures:**
- **Volume Data:** A regular grid of scalar values representing density [S2].
- **View Parameters:** Rotation angles for X, Y, and Z axes in degrees, typically ranging from -360 to 360 [S2].

**Steps:**
1. **View Transformation:** Define the viewing direction by rotating the coordinate system or a system of $n$ axis vectors to change the viewpoint in n-D space [S1, unofficial].
2. **Ray Casting:** For each pixel, cast a ray through the volume data in the desired viewing direction [S2]. The ray is parameterized as $r(t) = \mathbf{o} + t\mathbf{d}$, where $\mathbf{o}$ is the camera origin and $\mathbf{d}$ is the normalized direction vector [G].
3. **Sampling:** March along the ray in discrete steps. At each step, sample the scalar density value from the volume data at the current ray position [S2].
4. **Average Calculation:** Compute the average density for the ray by dividing the sum of sampled density values by the number of samples taken within the volume bounds [S2].
5. **Visualization:** Map the computed average density to a grey-scale intensity value for the corresponding pixel [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def xray_visualization(volume, bounds, width, height, step_size):
    # volume: 3D list of scalars, shape (D, H, W)
    # bounds: (min_x, max_x, min_y, max_y, min_z, max_z)
    # step_size: float, distance between consecutive samples
    image = [[0.0] * width for _ in range(height)]
    
    for y in range(height):
        for x in range(width):
            # Standard ray generation for pixel (x, y) assuming a front-facing camera [G]
            ray_o = [float(x), float(y), 0.0]
            ray_d = [0.0, 0.0, -1.0]
            
            density_sum = 0.0
            sample_count = 0
            t = 0.0
            
            # March until ray exits volume bounds
            while t < 1000.0: # Maximum march distance [G]
                pos = [ray_o[i] + t * ray_d[i] for i in range(3)]
                
                # Explicit bounds check to prevent out-of-range indexing
                if (bounds[0] <= pos[0] <= bounds[1] and
                    bounds[2] <= pos[1] <= bounds[3] and
                    bounds[4] <= pos[2] <= bounds[5]):
                    # Clamp indices to valid grid range before sampling
                    ix = max(0, min(len(volume[0][0]) - 1, int(pos[0])))
                    iy = max(0, min(len(volume[0]) - 1, int(pos[1])))
                    iz = max(0, min(len(volume) - 1, int(pos[2])))
                    density = volume[iz][iy][ix]
                    density_sum += density
                    sample_count += 1
                
                t += step_size
            
            if sample_count > 0:
                avg_density = density_sum / sample_count
            else:
                avg_density = 0.0
                
            image[y][x] = avg_density # Direct mapping to grey-scale intensity [S2]
    return image
```

**Parameters:**
- **View Rotation:** Angles for X, Y, and Z axes in degrees (-360 to 360) [S2].
- **Step Size:** Not explicitly defined in sources, but implied to be similar to volume rendering raycasting [S2].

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
- **Strengths:** Simplifies user interface for high-dimensional data; eliminates occlusion exploration; fast computation as it avoids complex compositing and shading [S1, unofficial][S2].
- **Limitations:** Lacks depth cues [S1, unofficial].
- **When to Use:** When exploring high-dimensional data where occlusion exploration is cumbersome [S1, unofficial].
- **When Not to Use:** When depth perception or occlusion details are critical [S1, unofficial].

## Background
The method was introduced by Bajaj et al. for n-dimensional volume rendering, aiming to simplify the user interface by performing X-ray projections where ordering is irrelevant [S1, unofficial]. It was demonstrated that this approach can reveal useful topological information in n-D space despite the lack of depth cues [S1, unofficial]. The implementation described by Lidy uses a raycasting algorithm similar to standard volume rendering but computes average density values for visualization [S2].

## Sources
[S1] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S2] VOLUME RENDERING Application by Thomas Lidy, https://www.cg.tuwien.ac.at/courses/Visualisierung/2001-2002/Ergebnisse/Beispiel1/LidyT/description.html, fetched 2026-10-29
