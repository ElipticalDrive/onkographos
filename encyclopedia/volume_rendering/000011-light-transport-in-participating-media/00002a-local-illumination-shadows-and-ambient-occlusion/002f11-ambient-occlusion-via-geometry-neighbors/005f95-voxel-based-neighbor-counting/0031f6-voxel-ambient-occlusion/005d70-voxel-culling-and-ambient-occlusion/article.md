# Voxel Culling and Ambient Occlusion

Also called: Moore/Von Neumann Neighbourhood Culling, Sparse Voxel Rendering with AO

## Overview
This method renders only visible voxel faces by culling internal voxels and applying ambient occlusion based on the presence of neighbouring voxels [S1, unofficial]. It distinguishes itself from sibling methods by using a Moore neighbourhood to determine visibility and a Von Neumann neighbourhood mask for occlusion calculations, implemented via instance rendering with precomputed neighbour masks [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A voxel grid organized into chunks of size `CHUNK_SIZE` (128) [S1, unofficial].
- Input: A list of visible voxels, each storing a linear index and a Von Neumann neighbour mask [S1, unofficial].
- Output: Rendered scene with visible voxel faces and ambient occlusion applied [S1, unofficial].

**Data Structures:**
- `VON_NEUMANN_MASK`: A constant `u32` bitmask (4281360) representing the 6 Von Neumann neighbours (indices 4, 10, 12, 14, 16, 22 in the Moore neighbourhood) [S1, unofficial].
- `visible_voxels`: A buffer storing pairs of `(linear_index, neighbours_mask)` for each visible voxel [S1, unofficial].
- `TRI_VERTICES` and `TRI_NORMALS`: Standard unit-cube face vertex offsets and normal vectors for 6 faces × 2 triangles, defined as [G].

**Numbered Steps:**
1. Compute the Moore neighbourhood for each voxel position using `moore_neighbourhood(pos)` [S1, unofficial].
2. Check if the voxel is visible: it must be `VOXEL_FULL` AND (on the chunk boundary OR have at least one empty Von Neumann neighbour) [S1, unofficial].
3. If visible, atomically increment a counter and store the voxel's linear index and Von Neumann neighbour mask in the `visible_voxels` buffer [S1, unofficial].
4. In the vertex shader, for each instance (voxel), calculate the occlusion factor by counting the number of set bits in the intersection of the current face's Moore mask and the voxel's Von Neumann mask, then dividing by 3.0 [S1, unofficial].
5. Calculate lighting intensity as the diffuse component (`max(dot(norm, light_dir), 0.0)`) minus the ambient occlusion term (`AMBIENT * occlusion`) [S1, unofficial].

**Formulas:**
- Occlusion Factor: $O = \frac{\text{countOneBits}(m \ \& \ n)}{3.0}$, where $m$ is the Moore mask for the specific triangle face and $n$ is the Von Neumann neighbour mask of the voxel [S1, unofficial].
- Lighting Intensity: $I = \max(\mathbf{n} \cdot \mathbf{l}, 0.0) - \text{AMBIENT} \times O$, where $\mathbf{n}$ is the face normal, $\mathbf{l}$ is the normalized light direction, and AMBIENT is 0.25 [S1, unofficial].

**Parameters:**
- `CHUNK_SIZE`: 128 [S1, unofficial].
- `AMBIENT`: 0.25 [S1, unofficial].

**Edge Cases and Pitfalls:**
- The Moore neighbourhood linear index calculation assumes a specific ordering of the 27 neighbours [S1, unofficial].
- The `moore_to_von_neumann` function hardcodes the mapping from Moore indices to Von Neumann indices [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants
CHUNK_SIZE = 128
AMBIENT = 0.25
VON_NEUMANN_MASK = 4281360  # Bitmask for Von Neumann neighbours (indices 4, 10, 12, 14, 16, 22)
VOXEL_FULL = 1
LIGHT_POS = (20.0, 8.0, 20.0)

# Standard unit-cube face data (6 faces, 2 triangles each, 12 vertices)
# Vertices are relative to voxel center [-1, 1]^3
TRI_VERTICES = [
    (-1,-1,-1), (1,-1,-1), (1,1,-1), (-1,-1,-1), (1,1,-1), (-1,1,-1),  # Front (z=-1)
    (-1,-1,1), (1,-1,1), (1,1,1), (-1,-1,1), (1,1,1), (-1,1,1),       # Back (z=1)
    (-1,-1,-1), (1,-1,-1), (1,-1,1), (-1,-1,-1), (1,-1,1), (-1,-1,1), # Bottom (y=-1)
    (-1,1,-1), (1,1,-1), (1,1,1), (-1,1,-1), (1,1,1), (-1,1,1),       # Top (y=1)
    (-1,-1,-1), (-1,1,-1), (-1,1,1), (-1,-1,-1), (-1,1,1), (-1,-1,1), # Left (x=-1)
    (1,-1,-1), (1,1,-1), (1,1,1), (1,-1,-1), (1,1,1), (1,-1,1)        # Right (x=1)
]
TRI_NORMALS = [
    (0,0,-1), (0,0,-1), (0,0,-1), (0,0,-1), (0,0,-1), (0,0,-1),
    (0,0,1), (0,0,1), (0,0,1), (0,0,1), (0,0,1), (0,0,1),
    (0,-1,0), (0,-1,0), (0,-1,0), (0,-1,0), (0,-1,0), (0,-1,0),
    (0,1,0), (0,1,0), (0,1,0), (0,1,0), (0,1,0), (0,1,0),
    (-1,0,0), (-1,0,0), (-1,0,0), (-1,0,0), (-1,0,0), (-1,0,0),
    (1,0,0), (1,0,0), (1,0,0), (1,0,0), (1,0,0), (1,0,0)
]

def linear_index(v):
    """Convert 3D chunk coordinates to linear index."""
    return v[0] + v[1] * CHUNK_SIZE + v[2] * CHUNK_SIZE * CHUNK_SIZE

def is_boundary(v):
    """Check if voxel is on a chunk boundary."""
    return v[0] == 0 or v[0] == CHUNK_SIZE - 1 or \
           v[1] == 0 or v[1] == CHUNK_SIZE - 1 or \
           v[2] == 0 or v[2] == CHUNK_SIZE - 1

def has_empty_neighbour(von_neumann_mask):
    """Check if any Von Neumann neighbour is empty."""
    return von_neumann_mask != VON_NEUMANN_MASK

def moore_linear_index(v):
    """Compute linear index in the 3x3x3 Moore neighbourhood.
    v is relative to face center, range [-1, 1]."""
    # Clamp to [-1, 1] to handle negative normals correctly
    x = max(-1, min(1, v[0]))
    y = max(-1, min(1, v[1]))
    z = max(-1, min(1, v[2]))
    return (x + 1) + 3 * (y + 1) + 9 * (z + 1)

def moore_neighbour_mask(face_normal):
    """Compute Moore mask for a specific face using the face normal."""
    c = (1, 1, 1)
    n = face_normal
    # Select 3 Moore neighbours adjacent to the face
    idx_i = moore_linear_index((c[0] - c[0]*n[0], c[1], c[2]))
    idx_j = moore_linear_index((c[0], c[1] - c[1]*n[1], c[2]))
    idx_k = moore_linear_index((c[0], c[1], c[2] - c[2]*n[2]))
    return (1 << idx_i) | (1 << idx_j) | (1 << idx_k)

def count_one_bits(mask):
    """Count set bits in a u32 mask."""
    return bin(mask).count('1')

def is_visible(v, von_neumann_mask):
    """Check if a voxel is visible."""
    i = linear_index(v)
    return (voxels[i] == VOXEL_FULL) and (is_boundary(v) or has_empty_neighbour(von_neumann_mask))

# Vertex shader logic (per instance)
def vertex_shader(voxel_index, neighbours_mask, vertex_index):
    # Convert chunk linear index to 3D position
    s = CHUNK_SIZE * CHUNK_SIZE
    z = voxel_index // s
    y = (voxel_index % s) // CHUNK_SIZE
    x = (voxel_index % s) % CHUNK_SIZE
    translation = (x, y, z)

    v = TRI_VERTICES[vertex_index]
    n = TRI_NORMALS[vertex_index]
    m = moore_neighbour_mask(n)
    occlusion = count_one_bits(m & neighbours_mask) / 3.0

    frag_pos = (v[0] + translation[0], v[1] + translation[1], v[2] + translation[2])
    norm = n
    light_dir = ((LIGHT_POS[0]-frag_pos[0]), (LIGHT_POS[1]-frag_pos[1]), (LIGHT_POS[2]-frag_pos[2]))
    length = (light_dir[0]**2 + light_dir[1]**2 + light_dir[2]**2)**0.5
    light_dir = (light_dir[0]/length, light_dir[1]/length, light_dir[2]/length)

    intensity = max(norm[0]*light_dir[0] + norm[1]*light_dir[1] + norm[2]*light_dir[2], 0.0)
    intensity -= AMBIENT * occlusion
    return intensity

# Fragment shader logic
def fragment_shader(intensity):
    return (AMBIENT + intensity) * (0.3, 0.2, 0.1)
```

## Operating characteristics
- Time complexity: Not given in the sources [S1, unofficial].
- Memory complexity: Not given in the sources [S1, unofficial].
- Performance: Not given in the sources [S1, unofficial].
- Strengths: Not given in the sources [S1, unofficial].
- Limitations: Not given in the sources [S1, unofficial].
- When to use: Not given in the sources [S1, unofficial].
- When not to use: Not given in the sources [S1, unofficial].

## Background
This method is derived from the `wgpu-voxel-terrain` project by statusfailed, which implements a voxel terrain renderer using WebGPU [S1, unofficial]. It builds on the concept of voxel ambient occlusion by incorporating neighbour-based culling and occlusion calculations [S1, unofficial].

## Sources
[S1] statusfailed/wgpu-voxel-terrain, https://github.com/statusfailed/wgpu-voxel-terrain, fetched 2026-10-27 (unofficial)
