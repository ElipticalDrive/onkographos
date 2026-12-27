# NMC Tessellation Design Principles

Also called: NMC cube tessellation, NMC-lite

## Overview
NMC Tessellation Design Principles define the topological and geometric rules for constructing triangle meshes within a unit cube for Neural Marching Cubes (NMC) [S1]. The method ensures that the resulting mesh correctly separates vertices of different signs while adhering to a specific set of available vertices (edge, face, and interior) [S1]. It distinguishes itself from standard Marching Cubes by utilizing a richer vertex set and a reduced set of 37 unique topological cases derived from symmetry reduction [S1]. A variant, NMC-lite, employs a simpler tessellation scheme with fewer vertices and triangles [S1].

## How it works
**Inputs and Outputs**
- **Input:** A $N \times N \times N$ grid of scalar values defining the implicit function, processed per cube [S1]. For each cube, the input includes 15 binary values (8 vertex signs, 6 face signs, 1 tunnel flag) [S1].
- **Output:** A triangle mesh representing the isosurface within the cube, composed of triangles formed by the defined vertex set [S1].

**Data Structures**
The cube representation consists of a boolean part (local mesh topology) and a float part (vertex positions) [S1]. The vertex set for a single cube includes:
1. **12 Edge Vertices ($v^{e_i}$):** Located on the edges of the cube. Each requires 1 degree of freedom (float) [S1].
2. **24 Face Vertices ($v_j^{f_i}$):** Located on the faces of the cube ($6 \text{ faces} \times 4 \text{ vertices/face}$). Each requires 2 degrees of freedom (floats) [S1].
3. **8 Interior Vertices ($v_j^{c_i}$):** Located inside the cube. Each requires 3 degrees of freedom (floats) [S1].

The total number of floats per cube for positions is $12 \times 1 + 24 \times 2 + 8 \times 3 = 84$ [S1]. For data preparation of the whole grid, the source specifies an $N \times N \times N \times 5$ array for the boolean part and an $N \times N \times N \times 51$ array for the float part [S1].

**Topological Case Enumeration**
1. Start with $2^{15} = 32,768$ possible cases based on 15 binary values [S1].
2. Apply symmetries: rotational, mirroring, and inversion (inverting all vertex and face signs) [S1].
3. Remove invalid cases with respect to the tunnel flag [S1].
4. Result: 37 unique topological cases [S1].

**Tessellation Guidelines**
The mesh is constructed by tessellating the six faces and then connecting interior vertices according to the following rules [S1]:
1. **Face Tessellation:** Use predefined face tessellations to generate triangles on the cube's faces [S1].
2. **Interior Connection:**
   - **If a tunnel exists:** The tunnel must contain the small center cube formed by the eight interior vertices [S1].
   - **If no tunnel exists:** Connect all available face vertices to their corresponding interior vertices [S1].
3. **Quality Constraint:** Avoid long, degenerate triangles [S1].

**NMC-lite Variant**
NMC-lite replaces the full NMC tessellation design with the tessellation scheme from Lopes and Brodlie (2003) [S1]. This variant uses fewer vertices and triangles [S1]. The neural network and training data must be specifically prepared and trained for this reduced tessellation design [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def nmc_tessellate(cube_data):
    """
    cube_data: dict containing
        - vertex_signs: list of 8 booleans (corners)
        - face_signs: list of 6 booleans (faces)
        - tunnel_flag: boolean
        - scalar_values: list of 8 floats (corners)
    Returns: list of triangles (each triangle is a list of 3 vertex indices)
    """
    # 1. Determine unique topological case index
    case_index = get_unique_case_index(
        vertex_signs=cube_data['vertex_signs'],
        face_signs=cube_data['face_signs'],
        tunnel_flag=cube_data['tunnel_flag']
    )
    
    # 2. Retrieve predefined tessellation for the case
    # The sources do not provide the exact symmetry reduction or template lookup logic [G].
    tessellation = get_tessellation_template(case_index)
    
    # 3. Generate vertex positions
    vertices = compute_vertex_positions(cube_data, tessellation)
    
    # 4. Construct triangles
    triangles = []
    for triangle_indices in tessellation['triangles']:
        v0 = vertices[triangle_indices[0]]
        v1 = vertices[triangle_indices[1]]
        v2 = vertices[triangle_indices[2]]
        triangles.append([v0, v1, v2])
        
    return triangles

def get_unique_case_index(vertex_signs, face_signs, tunnel_flag):
    """
    Enumerates the 37 unique cases by applying symmetries.
    Returns an index into the 37-case lookup table.
    """
    # The sources do not provide the exact symmetry reduction algorithm [G].
    # Placeholder implementation returns a dummy index for unimplemented cases.
    return 0

def get_tessellation_template(case_index):
    """
    Returns the predefined triangle connectivity for the given case.
    """
    # The sources do not provide the exact template lookup table [G].
    # Returns a valid structure to prevent runtime errors.
    return {'triangles': []}

def compute_vertex_positions(cube_data, tessellation):
    """
    Computes the 3D coordinates of the 12 edge, 24 face, and 8 interior vertices.
    """
    vertices = []
    # Edge vertices: 1 float each (e.g., interpolation along edge)
    for i in range(12):
        # The sources do not specify the exact interpolation formula for edge vertices [G].
        vertices.append([0.0, 0.0, 0.0])
    
    # Face vertices: 2 floats each (e.g., interpolation on face)
    for i in range(24):
        # The sources do not specify the exact interpolation formula for face vertices [G].
        vertices.append([0.0, 0.0, 0.0])
        
    # Interior vertices: 3 floats each (e.g., neural network prediction)
    for i in range(8):
        # The sources do not specify the exact prediction method for interior vertices [G].
        vertices.append([0.0, 0.0, 0.0])
        
    return vertices
```

## Operating characteristics
- **Complexity:** The number of unique cases is reduced to 37, simplifying the lookup and processing compared to the full 32,768 cases [S1]. However, the per-cube vertex count (44 vertices) is higher than standard Marching Cubes (12 vertices), leading to higher memory usage per cube [S1].
- **Performance:** NMC-lite offers improved performance over full NMC due to fewer vertices and triangles, at the cost of potentially lower geometric fidelity or different topological handling [S1].
- **Strengths:** The design allows for complex topologies (tunnels) and smooth surfaces via interior vertices [S1]. The symmetry reduction makes the case enumeration manageable [S1].
- **Limitations:** The method requires a neural network to predict interior vertex positions, adding computational overhead during inference [S1]. The tessellation design is specific to the NMC framework and not directly compatible with standard Marching Cubes implementations without adaptation [S1].

## Background
The NMC Tessellation Design Principles were introduced in the "Neural Marching Cubes" paper by [S1]. The method builds upon the idea of using neural networks to predict vertex positions, extending the classic Marching Cubes algorithm [S1]. The specific tessellation guidelines and the 37-case reduction are key contributions of this work [S1]. The NMC-lite variant references the earlier work by Lopes and Brodlie (2003) for a simpler tessellation scheme [S1].

## Sources
[S1] Neural marching cubes, https://doi.org/10.1145/3478513.3480518, fetched 2026-10-26
