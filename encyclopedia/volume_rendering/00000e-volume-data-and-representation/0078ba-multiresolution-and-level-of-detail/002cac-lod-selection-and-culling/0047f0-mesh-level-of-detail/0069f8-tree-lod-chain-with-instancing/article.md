# Tree LOD Chain with Instancing

Also called: Canonical crowns, Tree LOD stages

## Overview
A multi-stage Level of Detail (LOD) system for volumetric trees, chosen by projected size per tree or chunk, ranging from full voxels to baked heightfields, using instancing for distant stages to reduce CPU overhead [S1, unofficial]. It sets itself apart from discrete mesh variants by selecting bands based on projected tile size on screen (pixels per tile at that distance) rather than raw camera distance, and employing canonical crowns for mid-range instancing to ensure consistent visual transitions between window trees and horizon instances [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Tree voxel data (DF bounds, species, seed), camera position, camera FOV, window resolution [S1, unofficial].
- Output: Rendered tree geometry (meshes or heightfield contributions) with appropriate LOD stage [S1, unofficial].

**Data Structures:**
- `TreeEntity`: Contains `species_id`, `seed`, `df_bounds` (min/max coordinates, height, radius, center, distance to camera), and `visibility_range` (tuple of distances for stage transitions) [G].
- `SpeciesData`: Contains a list of `canonical_crowns` (meshes) and `variants` (per-voxel-stage variants) [G].
- `LODStage`: Enum or integer identifying the current detail level (1–5) [G].

**Parameters:**
- `DWARF_EYE_LOD_NEAR`: Override for the near band edge distance [S1, unofficial].
- `DWARF_EYE_OCCLUSION`: Flag to disable GPU occlusion culling on the camera (set to 0 to disable) [S1, unofficial].
- `FOV`: Horizontal field of view in radians [S1, unofficial].
- `WindowHeight`: Height of the viewport in pixels [S1, unofficial].
- `TileSize`: Size of a voxel chunk/tile in world units [S1, unofficial].
- `BANDS`: Number of LOD bands (typically 3–5) [S1, unofficial].
- `px`: Pixels per world unit at distance 1 [S1, unofficial].

**Steps:**
1. **Calculate Projected Size:** For each tree, calculate the projected size of its bounding box or chunk on the screen [S1, unofficial]. The band is chosen by projected tile size on screen (pixels per tile at that distance), not raw distance [S1, unofficial].
   - Formula for near band edge $N$ (in blocks/tiles):
     $$ N = \frac{h}{2 \cdot 2 \cdot \text{px} \cdot \tan(\text{fov}/2)} \cdot 0.25 \cdot \text{tile} $$
     Where $h$ is window height, $\text{px}$ is pixels per unit at distance 1, and $\text{tile}$ is tile size [S1, unofficial].
   - If `DWARF_EYE_LOD_NEAR` is set, use it to override the near band edge calculation [S1, unofficial].
2. **Determine LOD Stage:** Based on the projected size or distance, assign one of 5 stages [S1, unofficial].
   - Stage 1: Full voxels with cutout leaves [S1, unofficial].
   - Stage 2: Quarter-resolution voxels with opaque leaves, greedy-merged into one mesh per chunk [S1, unofficial].
   - Stage 3: One canonical crown per species, a few dozen triangles, instanced [S1, unofficial].
   - Stage 4: A green box, twelve triangles, instanced [S1, unofficial].
   - Stage 5: Nothing per tree; canopy colour and height baked into the coarse heightfield [S1, unofficial].
3. **Mesh Generation/Selection:**
   - For Stages 1 and 2: Generate or retrieve voxel meshes [S1, unofficial]. Stage 2 meshes are quarter-resolution and opaque, merged per chunk [S1, unofficial].
   - For Stage 3: Select a canonical crown from `SpeciesData` based on species [S1, unofficial]. Scale it to the tree's DF height and radius [S1, unofficial].
   - For Stage 4: Use a simple green box mesh (12 triangles) [S1, unofficial].
   - For Stage 5: No mesh is generated for the tree; its contribution is handled by the heightfield [S1, unofficial].
4. **Instancing:**
   - For Stages 3 and 4, use GPU instancing [S1, unofficial]. Replace per-tree rasters with a few dozen variants per species, instanced and clipped to each tree's DF bounds [S1, unofficial].
   - Identical mesh+material entities batch in the engine (e.g., Bevy) [S1, unofficial].
5. **Crossfading:**
   - Use `VisibilityRange` per entity to manage transitions between stages [S1, unofficial]. Apply dithered crossfade between stages to avoid visible popping artifacts [S1, unofficial].
   - Band edges are one map over `BANDS` to allow for smooth transitions [S1, unofficial].
6. **Occlusion Culling:**
   - Use engine-side GPU occlusion culling (e.g., Bevy's `OcclusionCulling` with `DepthPrepass`) if `DWARF_EYE_OCCLUSION` is not set to disable it [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class TreeEntity:
    def __init__(self, species_id, seed, df_bounds, visibility_range, distance):
        self.species_id = species_id
        self.seed = seed
        self.df_bounds = df_bounds
        self.visibility_range = visibility_range
        self.distance = distance

class DFBounds:
    def __init__(self, height, radius, center):
        self.height = height
        self.radius = radius
        self.center = center

def render_tree(entity, camera_fov, window_height, tile_size, px, dw_near_override, species_data):
    # Step 1: Calculate projected size and determine LOD stage
    fov = camera_fov
    h = window_height
    # Formula from source: N = h / (2 * 2 * px * tan(fov/2)) * 0.25 * tile
    N = (h / (2 * 2 * px * math.tan(fov / 2))) * 0.25 * tile
    
    # Determine stage based on projected size thresholds (exact thresholds are engine-defined)
    projected_size = (tile_size / entity.distance) * (h / (2 * math.tan(fov / 2)))
    if projected_size > 2.0:
        stage = 1
    elif projected_size > 1.0:
        stage = 2
    elif projected_size > 0.5:
        stage = 3
    elif projected_size > 0.25:
        stage = 4
    else:
        stage = 5
        
    # Override if DWARF_EYE_LOD_NEAR is set
    if dw_near_override is not None and entity.distance < dw_near_override:
        stage = 1
        
    # Step 2 & 3: Get or generate mesh
    if stage == 1:
        mesh = generate_full_voxel_mesh(entity.species_id, entity.seed)
        material = create_cutout_material()
    elif stage == 2:
        mesh = generate_quarter_voxel_mesh(entity.species_id, entity.seed)
        material = create_opaque_material()
    elif stage == 3:
        crown = get_canonical_crown(entity.species_id)
        scale_factor = entity.df_bounds.height / crown.base_height
        mesh = scale_mesh(crown, scale_factor)
        material = create_species_material(entity.species_id)
    elif stage == 4:
        mesh = create_green_box_mesh()
        material = create_green_material()
    else: # Stage 5
        return HeightfieldContribution(entity.df_bounds, entity.species_id)
        
    # Step 4: Instancing for stages 3 and 4
    if stage in [3, 4]:
        return InstancedRenderCommand(mesh, material, entity.df_bounds.center, entity.df_bounds.radius)
    else:
        return MeshRenderCommand(mesh, material, entity.df_bounds.center, entity.df_bounds.radius)

# Helper definitions to ensure self-contained pseudocode
def generate_full_voxel_mesh(species, seed):
    # Retrieves or generates full-resolution voxel mesh with cutout leaves from disk tiles
    return Mesh()

def generate_quarter_voxel_mesh(species, seed):
    # Retrieves or generates quarter-resolution voxel mesh with opaque leaves, merged per chunk
    return Mesh()

def get_canonical_crown(species):
    # Returns a pre-baked canonical crown mesh for the species
    class Crown:
        base_height = 1.0
    return Crown()

def scale_mesh(mesh, factor):
    # Applies uniform scale to mesh vertices
    mesh.scale *= factor
    return mesh

def create_cutout_material(): return Material(type="cutout")
def create_opaque_material(): return Material(type="opaque")
def create_species_material(species): return Material(type="species", color="green")
def create_green_box_mesh(): return Mesh(12_triangles=True)
def create_green_material(): return Material(type="green")
def InstancedRenderCommand(mesh, material, center, scale): return {"type": "instanced", "mesh": mesh, "material": material, "center": center, "scale": scale}
def MeshRenderCommand(mesh, material, center, scale): return {"type": "mesh", "mesh": mesh, "material": material, "center": center, "scale": scale}
class HeightfieldContribution:
    def __init__(self, bounds, species): self.bounds = bounds; self.species = species
class Mesh:
    def __init__(self, **kwargs): self.kwargs = kwargs; self.scale = 1.0
class Material:
    def __init__(self, **kwargs): self.kwargs = kwargs
```

**Edge Cases and Pitfalls:**
- Instancing at full detail saves worker CPU, upload, and VRAM, but not frame time; GPU cost is per triangle and pixel, and near trees are already merged per chunk [S1, unofficial]. Frame time is cut by reducing cutout overdraw and triangle count [S1, unofficial].
- Transparency holds to about 13.6 blocks at 720p [S1, unofficial].
- Quake-style precomputed visibility does not fit an open, growing world [S1, unofficial].
- The cache holds tiles, not meshes, so every band is re-meshed on demand from what is on disk [S1, unofficial].

## Subtopics

### [L-System Detail Scalar LOD](20525-l-system-detail-scalar-lod.md)
Replaces discrete stages with a continuous detail scalar for smooth crossfading.

## Operating characteristics
- **Time Complexity:** Mesh generation is on-demand from disk tiles, so it depends on tile access time [S1, unofficial]. Instancing reduces CPU overhead for distant trees [S1, unofficial].
- **Memory Complexity:** Held triangles increase with more bands (e.g., ~40% for extra band), but drawn triangles decrease significantly [S1, unofficial].
- **Performance:** Measured on a 3000-chunk forest at 720p: 24.5 M triangles drawn down to 4.2 M; FPS unchanged because 720p is not geometry bound [S1, unofficial]. User measurement at their window size: 120+ fps with near/mid bands, up from 19 fps with 32.6 M triangles [S1, unofficial].
- **Strengths:** Reduces triangle count and overdraw for distant trees [S1, unofficial]. Instancing improves CPU efficiency for mid-range trees [S1, unofficial].
- **Limitations:** Geometry bound scenes may not see FPS improvements if the bottleneck is pixel shading [S1, unofficial]. Transparency handling has limits (approx. 13.6 blocks at 720p) [S1, unofficial].

## Background
Originated from discussions and implementations in the Dwarf Eye engine, specifically addressing tree rendering optimization in large open worlds [S1, unofficial]. The approach was refined through user feedback and engine-side development, integrating with Bevy's rendering capabilities [S1, unofficial].

## Sources
[S1] Simplify cached fine chunks far from the camera into a mid-detail surface, https://github.com/aaronsb/dwarf-eye/issues/10, fetched 2026-10-26 (unofficial)
