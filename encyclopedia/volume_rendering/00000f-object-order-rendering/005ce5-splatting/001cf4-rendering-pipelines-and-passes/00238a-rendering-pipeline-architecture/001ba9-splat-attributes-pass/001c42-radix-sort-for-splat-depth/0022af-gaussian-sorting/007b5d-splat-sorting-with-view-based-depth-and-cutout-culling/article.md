# Splat Sorting with View-Based Depth and Cutout Culling


## Overview
This method sorts 3D Gaussian splats by their depth relative to the camera view to enable front-to-back rendering, while optionally culling splats that lie outside a defined cutout volume (box or sphere) [S1, unofficial]. It distinguishes itself from general-purpose sorting algorithms by using a 16-bit single-pass counting sort optimized for the specific depth distribution of splats, and by integrating view-based depth calculation with spatial culling in a single pass [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:**
  - `matrices`: A `Float32Array` of size $16 \times N$, where $N$ is the number of splats. Each $4 \times 4$ matrix represents the transformation of a splat [S1, unofficial]. The position of the $i$-th splat is stored at indices $16i+12, 16i+13, 16i+14$ [S1, unofficial]. The element at $16i+15$ is used for filtering [S1, unofficial].
  - `view`: A `Float32Array` of size 4, representing the view vector derived from the camera's model-view matrix [S1, unofficial].
  - `cutout`: An optional `Float32Array` of size 16, representing a $4 \times 4$ matrix defining a local coordinate system for culling [S1, unofficial].
- **Outputs:**
  - `depthIndex`: A `Uint32Array` of size $M$ (where $M \le N$), containing the indices of the valid splats sorted by depth from front to back [S1, unofficial].

**Data Structures:**
- `depthList`: `Float32Array` of size $N$, storing the calculated depth for each splat [S1, unofficial].
- `sizeList`: `Int32Array` of size $N$, noted to share the buffer with `depthList` in the source implementation, used to store the 16-bit depth bucket index [S1, unofficial].
- `validIndexList`: `Int32Array` of size $N$, storing the original indices of valid splats [S1, unofficial].
- `counts0`: `Uint32Array` of size $256 \times 256 = 65536$, used for histogram counting [S1, unofficial].
- `starts0`: `Uint32Array` of size $256 \times 256 = 65536$, used for prefix sums (start positions) [S1, unofficial].

**Parameters:**
- `threshold`: A small negative constant, typically $-0.0001$, used to filter out small, transparent splats behind the camera [S1, unofficial].
- `cutoutSpaceBounds`: The cutout volume is defined as a unit cube $[-0.5, 0.5]$ in the cutout space [S1, unofficial].

**Steps:**
1. **Initialization:**
   - Set `threshold = -0.0001` [S1, unofficial].
   - Initialize `maxDepth = -Infinity`, `minDepth = Infinity`, `validCount = 0` [S1, unofficial].
   - Allocate `depthList`, `sizeList`, `validIndexList` of size $N$ [S1, unofficial].
   - If `matrices` is undefined, return an empty sorted index array (size 1) [S1, unofficial].

2. **Depth Calculation and Culling:**
   - Loop over all splats $i$ from $0$ to $N-1$:
     - Calculate depth using the view vector and the 4th row of the splat's matrix:
       $$ \text{depth} = \text{view}[0] \cdot \text{matrices}[16i+12] + \text{view}[1] \cdot \text{matrices}[16i+13] + \text{view}[2] \cdot \text{matrices}[16i+14] + \text{view}[3] $$
       [S1, unofficial]
     - If `cutout` is defined:
       - Extract position: $p_x = \text{matrices}[16i+12]$, $p_y = \text{matrices}[16i+13]$, $p_z = \text{matrices}[16i+14]$ [S1, unofficial].
       - Transform to cutout space using `mul(cutout, p_x, -p_y, p_z)` [S1, unofficial].
       - Check if the transformed position $(x, y, z)$ is outside the unit cube: if $x < -0.5$ or $x > 0.5$ or $y < -0.5$ or $y > 0.5$ or $z < -0.5$ or $z > 0.5$, set `cutoutArea = false` [S1, unofficial].
     - Filter splats:
       - If $\text{depth} < 0$ AND $\text{matrices}[16i+15] > \text{threshold} \cdot \text{depth}$ AND (`cutout` is undefined OR `cutoutArea` is true):
         - `depthList[validCount] = depth`
         - `validIndexList[validCount] = i`
         - `validCount++`
         - Update `maxDepth = max(maxDepth, depth)` and `minDepth = min(minDepth, depth)` [S1, unofficial].

3. **16-bit Single-Pass Counting Sort:**
   - Calculate `depthInv`:
     $$ \text{depthInv} = \frac{256 \times 256 - 1}{\text{maxDepth} - \text{minDepth}} $$
     [S1, unofficial]
   - Allocate `counts0` of size 65536 [S1, unofficial].
   - For each valid splat $j$ from $0$ to `validCount`-1:
     - Calculate bucket index:
       $$ \text{sizeList}[j] = \left\lfloor (\text{depthList}[j] - \text{minDepth}) \cdot \text{depthInv} \right\rfloor $$
       [S1, unofficial]
     - Increment `counts0[sizeList[j]]` [S1, unofficial].

4. **Prefix Sum:**
   - Initialize `starts0` of size 65536 [S1, unofficial].
   - `starts0[0] = 0` (implicit) [S1, unofficial].
   - For $k$ from $1$ to $65535$:
     $$ \text{starts0}[k] = \text{starts0}[k-1] + \text{counts0}[k-1] $$
     [S1, unofficial]

5. **Placement:**
   - Initialize `depthIndex` of size `validCount` [S1, unofficial].
   - For each valid splat $j$ from $0$ to `validCount`-1:
     - `depthIndex[starts0[sizeList[j]]++] = validIndexList[j]` [S1, unofficial]
   - Return `depthIndex` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sort_splats(matrices, view, cutout=None):
    if matrices is None:
        return [0]  # Per source [S1, unofficial]
    
    vertex_count = len(matrices) // 16
    threshold = -0.0001
    
    max_depth = -float('inf')
    min_depth = float('inf')
    valid_count = 0
    
    depth_list = [0.0] * vertex_count
    valid_index_list = [0] * vertex_count
    size_list = [0] * vertex_count
    
    for i in range(vertex_count):
        depth = (view[0] * matrices[16*i + 12] +
                 view[1] * matrices[16*i + 13] +
                 view[2] * matrices[16*i + 14] +
                 view[3])
        
        cutout_area = True
        if cutout is not None:
            px = matrices[16*i + 12]
            py = matrices[16*i + 13]
            pz = matrices[16*i + 14]
            cutout_pos = mul(cutout, px, -py, pz)
            if (cutout_pos[0] < -0.5 or cutout_pos[0] > 0.5 or
                cutout_pos[1] < -0.5 or cutout_pos[1] > 0.5 or
                cutout_pos[2] < -0.5 or cutout_pos[2] > 0.5):
                cutout_area = False
        
        if depth < 0 and matrices[16*i + 15] > threshold * depth and cutout_area:
            depth_list[valid_count] = depth
            valid_index_list[valid_count] = i
            valid_count += 1
            if depth > max_depth: max_depth = depth
            if depth < min_depth: min_depth = depth
    
    if valid_count == 0:
        return []  # Guard against division by zero [G]
    
    depth_inv = (256 * 256 - 1) / (max_depth - min_depth)
    counts0 = [0] * 65536
    
    for j in range(valid_count):
        size_list[j] = int((depth_list[j] - min_depth) * depth_inv)
        counts0[size_list[j]] += 1
    
    starts0 = [0] * 65536
    for k in range(1, 65536):
        starts0[k] = starts0[k-1] + counts0[k-1]
        
    depth_index = [0] * valid_count
    for j in range(valid_count):
        depth_index[starts0[size_list[j]]] = valid_index_list[j]
        starts0[size_list[j]] += 1
        
    return depth_index

def mul(e, x, y, z):
    w = 1.0 / (e[3] * x + e[7] * y + e[11] * z + e[15])
    return [
        (e[0] * x + e[4] * y + e[8] * z + e[12]) * w,
        (e[1] * x + e[5] * y + e[9] * z + e[13]) * w,
        (e[2] * x + e[6] * y + e[10] * z + e[14]) * w
    ]
```

**Edge Cases and Pitfalls:**
- **Y-Axis Inversion:** When transforming to cutout space, the Y-axis is inverted ($p_y \rightarrow -p_y$) [S1, unofficial]. The source notes uncertainty about why this is done, indicating it may be a specific implementation detail or a potential bug source [S1, unofficial].
- **Undefined Matrices:** If `matrices` is undefined when the sort is called, an empty sorted index array (size 1) is returned [S1, unofficial].
- **Depth Range:** The calculation of `depthInv` assumes `maxDepth != minDepth` [S1, unofficial]. If all valid splats have the same depth, this would result in division by zero [S1, unofficial]. The source does not explicitly handle this case, but it is a potential pitfall [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
- **Time Complexity:** The algorithm performs a single pass over all splats for depth calculation and culling ($O(N)$), followed by a counting sort with a fixed bucket size of $256 \times 256 = 65536$ ($O(M + K)$, where $M$ is the number of valid splats and $K$ is the bucket size) [S1, unofficial]. Overall, it is $O(N + K)$ [S1, unofficial].
- **Memory Complexity:** The algorithm uses auxiliary arrays of size $N$ (`depthList`, `sizeList`, `validIndexList`) and fixed-size arrays of size 65536 (`counts0`, `starts0`) [S1, unofficial]. Overall, it is $O(N + K)$ [S1, unofficial].

**Measured Performance:**
- Not given in the sources.

**Scaling:**
- The algorithm scales linearly with the number of splats $N$ [S1, unofficial].

**Strengths and Limitations:**
- **Strengths:** The 16-bit single-pass counting sort is efficient for the specific depth distribution of splats [S1, unofficial]. The integration of culling reduces the number of splats to be sorted [S1, unofficial].
- **Limitations:** The fixed bucket size of 65536 may not be optimal for all depth ranges [S1, unofficial]. The Y-axis inversion in cutout transformation is undocumented and may be incorrect [S1, unofficial].

**When to Use:**
- Use this method when sorting Gaussian splats for front-to-back rendering with optional spatial culling [S1, unofficial].

**When Not to Use:**
- Not given in the sources.

## Background
This method is an implementation detail from the `aframe-gaussian-splatting` project, an unofficial adaptation of 3D Gaussian Splatting for A-Frame [S1, unofficial]. It is not derived from a peer-reviewed paper but is part of a specific software implementation [S1, unofficial].

## Sources
[S1] quadjr/aframe-gaussian-splatting, https://github.com/quadjr/aframe-gaussian-splatting, fetched 2026-11-04 (unofficial)
