# Ray Projection via Multiple-Write Bus

Also called: VMWB Projection, Voxel Multiple-Write Bus Projection

## Overview
The Ray Projection via Multiple-Write Bus (VMWB) is a hardware-accelerated mechanism for selecting the front-most non-transparent voxel along a ray in a Cubic Frame Buffer (CFB) [S1, book]. It solves the conflict resolution problem inherent in parallel volume rendering by using a dedicated bus to race $n$ processing units against each other, identifying the closest voxel in logarithmic time [S1, book]. Unlike software-based ray casting which iterates through voxels sequentially, VMWB performs this selection in parallel across the entire beam, leveraging the skewed memory organization of its parent method to ensure conflict-free data fetch [S1, book].

## How it works
**Inputs and Outputs:**
*   **Input:** A full beam of $n$ voxels fetched from the CFB along a viewing direction [S1, book]. Each voxel contains a value (e.g., color or intensity) and a depth index [S1, book].
*   **Output:** Two values for the single closest non-transparent voxel: its value and its depth (distance) [S1, book]. These values are passed directly to the shading unit [S1, book].

**Data Structures and Layout:**
The system consists of $n$ identical processing modules indexed $0, 1, \dots, n-1$ [S1, book].
*   **Module Composition:** Each module includes a transparency unit, a local address unit, and a connection to the Voxel Multiple-Write Bus (VMWB) [S1, book].
*   **Interconnection:** Modules are interconnected via a barrel shifter, enabling fast memory-to-memory transfer of beams in $O(\log n)$ time [S1, book].
*   **Voxel Placement:** Upon fetching a beam, each voxel is placed into its associated processing unit [S1, book].

**Algorithm Steps:**
1.  **Fetch:** Retrieve a full beam of $n$ voxels from the CFB along the current viewing direction [S1, book].
2.  **Distribute:** Place each voxel into its corresponding processing unit ($0$ to $n-1$) [S1, book].
3.  **Broadcast Parameters:** Broadcast transparency control parameters, interval control parameters, and depth control parameters to all modules [S1, book].
4.  **Filter and Race:** Units holding non-transparent voxels race for the VMWB [S1, book]. Interval and depth control parameters are compared with locally computed depth measures to generate depth sections or slices [S1, book].
5.  **Bitwise Comparison:** The racing units compare their depth index bit after bit, starting from the most significant bit [S1, book].
6.  **Selection:** The unit holding the voxel with the smallest depth index (closest to the observer) succeeds after $\log n$ steps [S1, book].
7.  **Output:** The winning unit outputs the voxel's value and depth to the shading unit [S1, book].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def vmwb_projection(beam, n):
    """
    Simulates the VMWB hardware race to select the closest non-transparent voxel.
    
    Args:
        beam: List of n voxel dicts with keys 'value', 'depth_index', 'is_transparent'.
        n: Number of voxels in the beam (and number of processing units).
        
    Returns:
        Tuple of (value, depth) for the closest valid voxel, or (None, None) if none.
    """
    valid_voxels = []
    # Step 1 & 2: beam contains n voxels, each assigned to unit index i
    # Step 3: Parameters are broadcast globally
    # Step 4: Filter transparent voxels and apply interval/depth control parameters
    for voxel in beam:
        if not voxel['is_transparent']:
            # Interval and depth control parameters are compared with locally computed 
            # depth measures (Equation 3) to generate depth sections or slices [G]
            valid_voxels.append(voxel)
    if not valid_voxels:
        return None, None
    # Step 5 & 6: Hardware races units by comparing depth index bit-by-bit from MSB [S1, book]
    # This logical reduction finds the minimum depth index [G]
    closest = min(valid_voxels, key=lambda v: v['depth_index'])
    # Step 7: Output
    return closest['value'], closest['depth_index']
```

**Parameters:**
*   **Transparency Control Parameters:** Thresholds or masks for voxel opacity broadcast to all modules [S1, book].
*   **Interval Control Parameters:** Broadcast parameters compared with locally computed depth measures to generate depth sections or slices [S1, book].
*   **Depth Control Parameters:** Broadcast parameters compared with locally computed depth measures to generate depth sections or slices [S1, book].
*   **Typical Values:** Not given in the sources.

**Edge Cases and Pitfalls:**
*   **All Transparent:** If all voxels in the beam are transparent or filtered out, no unit wins and the mechanism returns no output [G].
*   **Precision:** The bit-by-bit comparison assumes fixed-point or integer depth indices [G].
*   **Degenerate Input:** The method assumes a full beam of $n$ voxels is available [G].

## Subtopics

### Cubic Frame Buffer (CFB)
The CFB is a dense, banked $n^3$ voxel grid that serves as the memory substrate for the VP3 system [S1, book]. It sets itself apart from sparse representations by guaranteeing conflict-free parallel access when combined with linear skewing schemes [S1, book]. Choose it when hardware-accelerated parallel projection is required on specialized architectures [S1, book]. See [Skewed Memory Organization for Conflict-Free Ray Access](2351-skewed-memory-organization-for-conflict-free-ray-access.md).

## Operating characteristics
*   **Time Complexity:** The selection of the closest voxel takes $O(\log n)$ time per beam due to the bit-by-bit comparison [S1, book]. The overall projection time for orthographic projections is $O(n^2 \log n)$ or effectively $O(n^2)$ with the skewing optimization [S1, book]. Arbitrary parallel projections take $O(n^2 \log n)$ time [S1, book].
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Conflict-free access; parallel selection; logarithmic selection time [S1, book].
*   **Limitations:** Hardware complexity requiring $n$ modules and a barrel shifter; image distortion if rotation is used for non-orthographic views [S1, book].
*   **When to Use:** High-performance volume rendering on specialized hardware (VP3) where $n$ is manageable and orthographic or principal diagonal views are required [S1, book].
*   **When Not to Use:** General-purpose CPUs without specialized bus logic; scenes requiring frequent arbitrary rotations that cause CFB distortion [S1, book].

## Background
The VMWB projection mechanism was developed for the VP3 (Viewing and Rendering Processor) as part of a volume visualization system [S1, book]. The system uses a Cubic Frame Buffer (CFB) and relies on linear skewing schemes (e.g., $k = (5x + 2y + z) \bmod 517$) to provide conflict-free access to 26 parallel directions, which include six orthographic, eight corner, and twelve edge projections [S1, book]. Arbitrary parallel projections can be generated by first transforming (rotating) the scene and then viewing it through a principal orthographic direction [S1, book]. With this technique, however, the CFB image is distorted each time a rotation is performed [S1, book].

## Sources
[S1] Viewing and Rendering Processor for a Volume Visualization System, https://doi.org/10.2312/eggh/eggh89/171-178, fetched 2026-10-26 (book)
