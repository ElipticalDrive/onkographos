# Volume Sculpting

Also called: Clay or wax-like sculpting

## Overview
Volume sculpting is a free-form interactive modeling technique that treats a voxel-based solid material as the primary data structure, allowing users to explore inner structures by gradually removing material [S1, unofficial][S2, book]. It addresses the difficulty of modeling topologically complex objects in traditional CAD systems and the need for scientists and physicians to dissect volumetric datasets [S1, unofficial][S2, book]. Unlike surface-based sculpting which manipulates meshes, volume sculpting operates directly on volume buffers, enabling localized Boolean operations that support real-time interaction through localized rendering [S1, unofficial][S2, book].

## How it works
**Inputs and Outputs:**
*   **Input:** A source volume buffer representing the object; a tool definition (either a pre-existing volume-sampled tool or a parametric tool generated via UI); user interaction parameters (position, orientation, scale) [S1, unofficial][S2, book].
*   **Output:** A modified volume buffer with material removed [S1, unofficial][S2, book].

**Data Structures:**
*   **Object Volume:** A 3D array or multi-resolution structure (e.g., octree) where each voxel stores a scalar value [S2, book].
*   **Tool Volume:** A 3D array representing the shape of the sculpting tool (e.g., a chisel or saw blade) [S1, unofficial][S2, book].

**Steps:**
1.  **Tool Selection/Generation:** For **Carving**, load a pre-existing volume-sampled tool [S1, unofficial][S2, book]. For **Sawing**, generate a volume-sampled tool on-the-fly using a user interface [S1, unofficial][S2, book].
2.  **Positioning:** Position the tool volume relative to the object volume in world space [S1, unofficial][S2, book].
3.  **Sculpting Operation:** For **Carving**, perform a Boolean subtraction between the object volume and the tool volume to chip or chisel the object bit by bit [S1, unofficial][S2, book]. For **Sawing**, remove a whole chunk of material at once by applying the on-the-fly tool subtraction [S1, unofficial][S2, book].
4.  **Aliasing Prevention:** Employ 3D splatting during tool application to prevent object space aliasing and achieve interactive speed [S1, unofficial][S2, book].
5.  **Rendering:** Employ localized rendering to reproject only the pixels affected by the sculpting action (carving or sawing) [S1, unofficial][S2, book].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
from typing import List, Tuple, Dict

Voxel = Tuple[int, int, int, float]  # (x, y, z, value)

def volume_sculpt(object_buffer: Dict[Tuple[int, int, int], float], 
                  tool_buffer: List[Voxel], 
                  tool_transform: List[List[float]], 
                  mode: str) -> Dict[Tuple[int, int, int], float]:
    # Step 1: Tool Generation
    if mode == 'sawing':
        # Sources do not specify the exact on-the-fly generation algorithm [G]
        tool_buffer = generate_tool_on_the_fly()

    # Step 2: Positioning & Step 3: Boolean Subtraction
    for ox, oy, oz, _ in tool_buffer:
        # Apply 4x4 transformation matrix to voxel position
        tx = tool_transform[0][0]*ox + tool_transform[0][1]*oy + tool_transform[0][2]*oz + tool_transform[0][3]
        ty = tool_transform[1][0]*ox + tool_transform[1][1]*oy + tool_transform[1][2]*oz + tool_transform[1][3]
        tz = tool_transform[2][0]*ox + tool_transform[2][1]*oy + tool_transform[2][2]*oz + tool_transform[2][3]

        # Round to nearest integer grid coordinates
        ix, iy, iz = round(tx), round(ty), round(tz)
        obj_pos = (ix, iy, iz)

        # Boolean subtraction: remove material where tool overlaps
        if obj_pos in object_buffer:
            object_buffer[obj_pos] = 0.0

    # Step 4: 3D Splatting
    # Sources do not specify the exact splatting kernel implementation [G]
    apply_3d_splatting(tool_buffer, tool_transform, object_buffer)

    # Step 5: Localized Rendering
    affected_region = compute_affected_region(tool_buffer, tool_transform)
    render_volume(affected_region, object_buffer)

    return object_buffer

def generate_tool_on_the_fly() -> List[Voxel]:
    # Standard knowledge: generates a volume-sampled tool (e.g., cylinder for saw) from UI parameters [G]
    return [(0, 0, 0, 1.0)]

def apply_3d_splatting(tool_buffer: List[Voxel], tool_transform: List[List[float]], object_buffer: Dict[Tuple[int, int, int], float]) -> None:
    # Standard knowledge: projects tool influence to screen space and blends to prevent aliasing [G]
    pass

def compute_affected_region(tool_buffer: List[Voxel], tool_transform: List[List[float]]) -> Tuple[int, int, int, int, int, int]:
    xs, ys, zs = [], [], []
    for ox, oy, oz, _ in tool_buffer:
        tx = tool_transform[0][0]*ox + tool_transform[0][1]*oy + tool_transform[0][2]*oz + tool_transform[0][3]
        ty = tool_transform[1][0]*ox + tool_transform[1][1]*oy + tool_transform[1][2]*oz + tool_transform[1][3]
        tz = tool_transform[2][0]*ox + tool_transform[2][1]*oy + tool_transform[2][2]*oz + tool_transform[2][3]
        xs.append(round(tx))
        ys.append(round(ty))
        zs.append(round(tz))
    return (min(xs), min(ys), min(zs), max(xs), max(ys), max(zs))

def render_volume(region: Tuple[int, int, int, int, int, int], object_buffer: Dict[Tuple[int, int, int], float]) -> None:
    # Standard knowledge: volume rendering pass over the specified region [G]
    pass
```

**Parameters:**
*   **Tool Shape:** Defined by the tool volume. For carving, this is a static volume. For sawing, it is generated dynamically [S1, unofficial][S2, book].
*   **Iso-value:** The threshold for surface extraction. The displayed surface evolves with a given iso-value [G].

**Edge Cases and Pitfalls:**
*   **Aliasing:** Without 3D splatting, object space aliasing occurs, leading to jagged edges and non-interactive performance [S1, unofficial][S2, book].
*   **Performance:** Naive iteration over the entire volume is too slow. Localized rendering is necessary for real-time interaction [S1, unofficial][S2, book]. Flat 3D arrays consume significant memory for high-resolution volumes; multi-resolution structures like octrees are preferred for sparse data [S2, book].

## Subtopics

### [Virtual Volume Sculpting (Reverse Engineering)](21583-virtual-volume-sculpting-reverse-engineering.md)
A reverse engineering methodology that generates a volumetric representation by subtractively modeling a virtual voxel block using a tracked probe, rather than directly digitizing surface points. It differs from conventional reverse engineering by producing a volume representation directly and eliminating point cloud processing. Unlike mass-spring models, it uses material removal rate to define force. It builds on [Volume Sculpting](11209-volume-sculpting.md) by applying freehand haptic interaction to reverse engineering workflows.

## Operating characteristics
*   **Time Complexity:** Interactive speed is achieved through localized operations [S1, unofficial][S2, book].
*   **Memory Complexity:** Depends on the data structure. Flat 3D arrays consume $O(N^3)$ memory, while multi-resolution structures like octrees reduce this significantly for sparse data [S2, book].
*   **Strengths:** Handles topologically complex objects; allows exploration of inner structures; intuitive metaphor for artists and scientists [S1, unofficial][S2, book].
*   **Limitations:** Requires significant memory for high-resolution volumes; flat arrays are inefficient for sparse data [S2, book].
*   **When to use:** When modeling topologically complex objects or when the user needs to explore and modify inner structures of volumetric data (e.g., medical imaging, scientific visualization) [S1, unofficial][S2, book].
*   **When not to use:** Not given in the sources.

## Background
Volume sculpting was introduced as a response to the limitations of surface-based sculpting and CAD systems in handling topologically complex objects [S1, unofficial][S2, book]. It is motivated by the need for scientists and physicians to explore inner structures of volumetric datasets by gradually removing material [S1, unofficial][S2, book]. The technique is based on the metaphor of sculpting and painting a voxel-based solid material [S1, unofficial][S2, book]. Earlier systems used flat 3D arrays, but multi-resolution data structures like octrees were later adopted to improve efficiency [S2, book].

## Sources
[S1] Volume Visualization: Principles and Advances, https://courses.cs.duke.edu/spring03/cps296.8/papers/KaufmanVolumeVisualization.pdf, fetched 2026-10-28 (unofficial)
[S2] Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
