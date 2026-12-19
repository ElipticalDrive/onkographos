# Parallel Bricking

Also called: Bricking with Parallel Volume Rendering

## Overview
Parallel Bricking is a method for rendering volumetric datasets that exceed available GPU memory by partitioning the data into blocks, rendering each block in a separate pass or process, and constructing the final image by orderly compositing (back-to-front) the rendered images [S1, unofficial]. The method distributes the rendering workload across multiple processes or GPUs to handle large datasets [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A large volumetric dataset $V$ with dimensions $D_x \times D_y \times D_z$ [G].
- Output: A final 2D image $I_{final}$ [G].

**Data Structures:**
The volume is divided into $N$ non-overlapping bricks $B_0, B_1, \dots, B_{N-1}$ [G]. Each brick $B_i$ contains a subset of voxels from $V$ [G]. The bricks are sorted in back-to-front order relative to the view direction to ensure correct alpha compositing [S1, unofficial].

**Steps:**
1. **Partitioning:** Divide $V$ into $N$ bricks using a uniform grid strategy [G].
2. **Parallel Rendering:** For each brick $B_i$, assign it to a rendering process or GPU and perform volume rendering to generate an intermediate image $I_i$ using ray casting or texture-based projection [G].
3. **Compositing:** Collect all intermediate images $I_i$ and sort them back-to-front based on their spatial position relative to the camera [S1, unofficial].
4. **Final Composition:** Alpha composite the sorted intermediate images to produce $I_{final}$ using the standard over operator [G]:
   $$ C_{out} = C_{in} + (1 - \alpha_{in}) C_{brick} $$
   $$ \alpha_{out} = \alpha_{in} + (1 - \alpha_{in}) \alpha_{brick} $$
   where $C$ is the color vector (RGBA) and $\alpha$ is the opacity scalar [G].

**Parameters:**
- Number of bricks $N$: Determined by available GPU memory and desired parallelism [G].
- Brick dimensions: Typically chosen to fit within GPU memory limits [G].

**Edge Cases and Pitfalls:**
- **Seam Artifacts:** Discontinuous data sampling and gradient computation at brick edges cause visible seams in the final image [S1, unofficial]. This is a primary quality issue.
- **Ordering:** Incorrect back-to-front sorting leads to incorrect alpha blending [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def parallel_bricking(volume, view_direction, brick_size):
    # Step 1: Partition volume into bricks (uniform grid)
    bricks = []
    for z in range(0, volume.depth, brick_size):
        for y in range(0, volume.height, brick_size):
            for x in range(0, volume.width, brick_size):
                bricks.append(volume.slice(x, y, z, brick_size))
                
    # Step 2: Sort bricks back-to-front relative to camera
    sorted_bricks = sorted(bricks, key=lambda b: dot(b.center, view_direction), reverse=True)
    
    # Step 3: Render each brick in parallel to get intermediate images
    intermediate_images = []
    for brick in sorted_bricks:
        img = brick.raycast(view_direction)
        intermediate_images.append(img)
        
    # Step 4: Composite images back-to-front
    if not intermediate_images:
        return [[(0.0, 0.0, 0.0, 0.0) for _ in range(W)] for _ in range(H)]
        
    final_image = intermediate_images[0]
    for i in range(1, len(intermediate_images)):
        prev = final_image
        curr = intermediate_images[i]
        final_image = alpha_composite(prev, curr)
        
    return final_image

def alpha_composite(img1, img2):
    # img1 is background, img2 is foreground. Both are (H, W, 4) arrays.
    # Returns (H, W, 4) array with RGBA values.
    result = []
    for y in range(len(img1)):
        row = []
        for x in range(len(img1[0])):
            c1, a1 = img1[y][x][:3], img1[y][x][3]
            c2, a2 = img2[y][x][:3], img2[y][x][3]
            # Standard over operator for RGBA
            out_a = a1 + a2 * (1.0 - a1)
            out_c = [c1[j] + c2[j] * (1.0 - a1) for j in range(3)]
            row.append(tuple(out_c + [out_a]))
        result.append(row)
    return result
```

## Subtopics

### [Supervolume Rendering](14498-supervolume-rendering.md)
A software-based method for rendering volumetric datasets that exceed the hardware's maximum single-pass dimension limits (typically 256 voxels per axis) by partitioning the data into smaller, renderable blocks. It differs from hardware-accelerated bricking by relying on software to manage the partitioning, data duplication, and final compositing of intermediate base planes, rather than using dedicated hardware compositors.

## Operating characteristics
- Time complexity: Not given in the sources.
- Memory complexity: Not given in the sources.
- Strengths: Enables rendering of very large datasets by distributing workload across multiple processes or GPUs [S1, unofficial].
- Limitations: Seam artifacts at brick boundaries reduce image quality due to discontinuous sampling and gradient computation [S1, unofficial].
- When to Use: When dataset size exceeds GPU memory and parallel hardware is available [G].
- When Not to Use: When high visual quality without seams is critical and seam correction is not feasible [G].

## Background
Parallel Bricking is a common approach to volume render big datasets, as described in literature on parallel volume rendering in tools like ParaView [S1, unofficial]. It addresses the limitation of GPU memory by distributing the rendering workload across multiple processes or GPUs [S1, unofficial].

## Sources
[S1] Correcting Sampling Seams in Parallel Rendered Volumes, https://www.kitware.com/sampling-seams-in-parallel-rendered-volumes/, fetched 2026-10-29 (unofficial)
