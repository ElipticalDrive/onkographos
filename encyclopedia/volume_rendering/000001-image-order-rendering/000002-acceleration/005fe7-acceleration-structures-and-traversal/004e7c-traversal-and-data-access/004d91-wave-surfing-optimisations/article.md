# Wave Surfing Optimisations

Also called: 2D raycasting, Wave surfing algorithm

## Overview
Wave Surfing Optimisations is a technique for accelerating the rendering of 3D landscapes (terrains) by reducing computation time in the rendering loop when the landscape is flat, specifically by minimizing time spent in interpolation between drawing operations [S1, unofficial]. It is a simplified variant of ray-based approaches used for real-time visualization of 3D models on low-end hardware [S2]. It sets itself apart from standard 3D volume rendering acceleration structures by operating directly on a 2D height map to exploit terrain geometry coherence rather than traversing a full 3D voxel grid [S1, unofficial][S2].

## How it works
**Inputs and Outputs:**
- Input: A height map representing the landscape, a camera position, and a viewing direction [S1, unofficial][S2].
- Output: A rendered image of the terrain [S1, unofficial][S2].

**Data Structures:**
- Height Map: A 2D array of elevation values [S1, unofficial].

**Steps:**
1. **Ray Casting Setup:** For each pixel (or column of pixels) in screen space, cast a ray into the scene [G].
2. **Traversal with Variable Step Size:** Traverse the height map along the ray's path [S1, unofficial]. To optimize performance, the step size through the height map can be increased as the distance from the camera increases [S1, unofficial]. This discards more information for distant voxels, making them "more vague" [S1, unofficial].
3. **Interpolation Reduction:** The core optimization is to reduce the number of interpolation operations performed between drawing steps [S1, unofficial]. In a naive implementation, every column of voxels might be processed; Wave Surfing aims to skip or batch these operations when the landscape is flat [S1, unofficial].
4. **Rendering:** Draw the visible voxels or terrain segments [S1, unofficial].

**Formulas:**
- The traversal complexity is stated as $O(n)$, where $n$ is the number of steps through the height map [S1, unofficial].
- The sources mention that a hierarchical visibility scheme (e.g., quadtree) could achieve $O(\log n)$ discard of invisible voxels, but Wave Surfing itself is described as taking "nearly constant steps" in the best case for flat landscapes [S1, unofficial].

**Parameters:**
- Step Size: Can be variable, increasing with distance from the camera [S1, unofficial].
- Typical values for step size or terrain resolution are not given in the sources [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Flat Landscapes:** The rendering loop performs very badly if the landscape is completely flat, because every single column of voxels is higher than the previous and must be drawn [S1, unofficial].
- **Large Mountains:** Variable step sizes can cause problems if large mountains are completely skipped or rendered incorrectly due to the increased step size in the distance [S1, unofficial].
- **Hierarchical Alternative:** A simple quadtree could be stored like mipmaps, containing the maximum value of all subpixels, to allow for $O(\log n)$ discard of invisible voxels, which is considered ideal but not part of the basic Wave Surfing technique [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def wave_surfing_render(height_map, camera_pos, screen_w, screen_h):
    image = [[0.0] * screen_w for _ in range(screen_h)]
    for y in range(screen_h):
        for x in range(screen_w):
            # Ray setup not specified in sources [G]
            ray_o = camera_pos
            ray_d = (0.0, 0.0, 1.0)
            t = 0.0
            step = 1.0
            while t < 1000.0:
                pos_x = ray_o[0] + ray_d[0] * t
                pos_y = ray_o[1] + ray_d[1] * t
                mx, my = int(pos_x), int(pos_y)
                if 0 <= mx < len(height_map[0]) and 0 <= my < len(height_map):
                    h = height_map[my][mx]
                    if ray_o[2] + ray_d[2] * t <= h:
                        image[y][x] = compute_color(h, t)
                        break
                # Step size increases with distance from camera [S1, unofficial]
                t += step * (1.0 + t * 0.01)
    return image

def compute_color(h, t):
    # Color computation not specified in sources [G]
    return (0.0, 0.0, 0.0)
```

## Subtopics

### Variable Step Size
A sub-technique where step size increases with distance, trading accuracy for speed in the distance [S1, unofficial]. It sets itself apart by dynamically adjusting resolution [S1, unofficial]. Choose it when performance is critical and distant details are less important [S1, unofficial].

### Hierarchical Visibility (Quadtree)
An alternative optimization mentioned as ideal for $O(\log n)$ performance [S1, unofficial]. It sets itself apart by using a tree structure for culling [S1, unofficial]. Choose it when flat landscapes cause performance issues with basic Wave Surfing [S1, unofficial].

## Operating characteristics
- **Time Complexity:** The basic technique is $O(n)$, where $n$ is the number of steps through the height map [S1, unofficial]. A hierarchical alternative could achieve $O(\log n)$ [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Measured Performance:** Used in early computer games on low-end hardware, enabling real-time visualization of 3D terrains [S2].
- **Scaling:** Performance degrades on completely flat landscapes where every column must be drawn [S1, unofficial].
- **Strengths:** Reduces interpolation overhead, suitable for low-end hardware [S1, unofficial][S2].
- **Limitations:** Poor performance on flat landscapes; variable step sizes can cause problems with large mountains [S1, unofficial].
- **When to use:** Real-time terrain rendering on hardware with limited processing power [S2].
- **When not to use:** Not given in the sources [S1, unofficial].

## Background
- **Origin:** The technique is associated with the development of realtime voxel landscape engines, particularly in the context of early 3D games [S1, unofficial][S2].
- **History:** It was used in games such as Comanche (1992), Delta Force (1998), Armored Fist (1994), Blade Runner (1997), and Hexplore (1998) [S2]. It was also used in early consoles like Amiga, Nintendo, and Gameboy with software rasterization [S2].
- **Usage:** Primarily used for terrain visualization in early 3D games and simulations where polygon-based rendering was not yet feasible or efficient on the target hardware [S2].

## Sources
[S1] flipcode - Realtime Voxel Landscape Engines, https://www.flipcode.com/archives/Realtime_Voxel_Landscape_Engines-Part_4_Level_of_Detail_and_Optimisation.shtml, fetched 2026-10-30 (unofficial)
[S2] Simplified voxel based visualization, https://ojs.uni-miskolc.hu/index.php/psaie/article/view/3824, fetched 2026-10-31
