# Multi-Level Acceleration Structures (mLAS/nLAS)

Also called: Three-Level Acceleration Structure Hierarchy, mLAS, nLAS, µLAS

## Overview
Multi-Level Acceleration Structures (mLAS/nLAS) is a hierarchical instancing method that uses a three-level RTX acceleration structure tree to render complex, large-scale biological scenes without explicitly storing massive atomic models in memory [S1]. Unlike standard NVIDIA OptiX 7 multi-level instancing, which requires pre-defined and stored transformation matrices for all instances at every level, this method virtually instantiates instances by computing transformation matrices on the fly, while inserting BLAS nodes as intermediate levels to gain control over ray traversal termination [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Proxy geometries (defining biological compartments), Wang tiles (containing full atomistic detail), and molecular types (defined by atom positions and radii) [S1].
*   **Outputs:** A three-level BVH hierarchy (µLAS, mLAS, nLAS) optimized for GPU ray tracing [S1].

**Data Structures:**
The hierarchy consists of three distinct acceleration structures (AS), each being a GPU-hardware-accelerated BVH [S1].

1.  **Micro Level AS (µLAS):**
    *   **Role:** Root of the hierarchy [S1].
    *   **Content:** Contains all polygonal mesh instances defining the shape, size, and position of biological entities (compartments) [S1].
    *   **Leaf Node Layout:** Represents an **extruded prism** [S1].
    *   **Pointer:** Points to the root of one or more mLAS structures [S1].

2.  **Meso Level AS (mLAS):**
    *   **Role:** Intermediate level. One AS is created per Wang tile [S1].
    *   **Content:** Describes the position, rotation, and type of each molecular instance within a Wang tile model [S1].
    *   **Leaf Node Layout:** Represents the molecule's **Axis-Aligned Bounding Box (AABB)** [S1].
    *   **Pointer:** Points to the root of the specific nLAS structure for that molecule type [S1].

3.  **Nano Level AS (nLAS):**
    *   **Role:** Lowest level. One AS is created per molecular type [S1].
    *   **Content:** Contains the position of a molecule's atoms (represented as spheres with variable radii based on atom type) [S1].
    *   **Leaf Node Layout:** Represents the atomic geometry (spheres) [S1].
    *   **Pointer:** None (terminal geometry) [S1].

**Numbered Steps:**
1.  **Construct nLAS:** For each unique molecular type, build an RTX acceleration structure containing the atomic spheres [S1].
2.  **Construct mLAS:** For each Wang tile, build an RTX acceleration structure [S1]. Populate it with leaf nodes representing the AABBs of the molecular instances contained within that tile [S1]. Each leaf node must store or allow mapping to the corresponding nLAS root [S1].
3.  **Construct µLAS:** Build the root RTX acceleration structure [S1]. Populate it with leaf nodes representing the extruded prisms that define the biological compartments [S1]. Each leaf node must store or allow mapping to the corresponding mLAS root(s) [S1].
4.  **Ray Traversal Setup:** Configure the ray tracer to traverse the µLAS [S1]. When a ray hits a leaf node in µLAS, the system identifies the associated mLAS [S1].
5.  **Traversal Control via BLAS:** The mLAS and nLAS structures act as BLASes within the hierarchy [S1]. Because standard RTX abstraction limits traversal control to leaf nodes, using these intermediate AS levels allows the shader to terminate traversal at the instance level (e.g., if clipped by a plane) before descending to the next level [S1].
6.  **Virtual Instantiation:** When traversing from µLAS to mLAS, or mLAS to nLAS, transformation matrices are computed on the fly rather than retrieved from pre-stored arrays [S1]. This enables the virtual instantiation of Wang tiles and molecules [S1].

**Formulas and Mapping:**
*   **µLAS to mLAS Mapping:** The mapping from a µLAS leaf (extruded prism) to an mLAS root is determined by the spatial relationship of the biological compartment [S1]. The specific algorithm for this mapping is not fully detailed in the sources, but it relies on the geometric definition of the compartment [S1].
*   **mLAS to nLAS Mapping:** The mapping from an mLAS leaf (molecule AABB) to an nLAS root is direct, using the **Molecule ID** [S1].
    $$ \text{nLAS}_{\text{root}} = \text{Lookup}(\text{mLAS}_{\text{leaf}}.\text{MoleculeID}) $$

**Parameters:**
*   **Hierarchy Depth:** Fixed at three levels (µLAS $\rightarrow$ mLAS $\rightarrow$ nLAS) [S1].
*   **Geometry Types:** Extruded prisms (µLAS leaves), AABBs (mLAS leaves), Spheres (nLAS leaves) [S1].

**Edge Cases and Pitfalls:**
*   **Traversal Control Limitation:** Standard NVIDIA RTX acceleration structures abstract the BVH completely, providing no control over TLAS instance-level or BVH internal node traversal [S1]. This method mitigates this by incorporating BLASes as intermediate nodes, allowing traversal termination at the instance level (e.g., for clipping) [S1].
*   **Memory Constraints:** The method is designed specifically because models are too large to be stored explicitly in memory [S1]. Explicit storage of all atomic positions for the entire scene is avoided [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def check_clipping_plane(ray, hit_point, plane_normal, plane_dist):
    """Returns True if the hit point is on the clipped side of the plane."""
    return (hit_point.x * plane_normal.x + hit_point.y * plane_normal.y + hit_point.z * plane_normal.z) > plane_dist

class RayTracingContext:
    def __init__(self, ulas, mlas_dict, nlas_dict, clipping_plane=None):
        self.ulas = ulas  # Micro Level AS (Root)
        self.mlas_dict = mlas_dict  # Map: CompartmentID -> Meso Level AS
        self.nlas_dict = nlas_dict  # Map: MoleculeID -> Nano Level AS
        self.clipping_plane = clipping_plane  # Optional: (normal, distance)

    def trace_ray(self, ray):
        # 1. Traverse µLAS (hardware BVH traversal abstracted)
        hit = self._hardware_bvh_traverse(self.ulas, ray)
        
        if hit is None:
            return None
            
        # 2. Identify the compartment (extruded prism leaf)
        compartment_id = hit.instance_id
        
        # 3. Get the corresponding mLAS for this compartment
        # Mapping from µLAS leaf to mLAS root is based on compartment geometry
        mlas = self.mlas_dict.get(compartment_id)
        if mlas is None:
            return None
            
        # 4. Traverse mLAS (hardware BVH traversal abstracted)
        mlas_hit = self._hardware_bvh_traverse(mlas, ray)
        
        if mlas_hit is None:
            return None
        
        # 5. Check clipping at intermediate BLAS level
        if self.clipping_plane is not None:
            if check_clipping_plane(ray, mlas_hit.point, *self.clipping_plane):
                return None  # Terminate traversal at instance level
                
        # 6. Identify the molecule (AABB leaf)
        molecule_id = mlas_hit.instance_id
        
        # 7. Direct mapping from mLAS leaf to nLAS root using Molecule ID
        nlas = self.nlas_dict.get(molecule_id)
        if nlas is None:
            return None
            
        # 8. Traverse nLAS to find atomic intersection (hardware BVH traversal abstracted)
        nlas_hit = self._hardware_bvh_traverse(nlas, ray)
        
        return nlas_hit

    def _hardware_bvh_traverse(self, as_node, ray):
        # Stub for hardware-accelerated BVH traversal
        # Returns hit object with .instance_id and .point attributes
        pass
```

## Operating characteristics
*   **Memory Efficiency:** Significantly reduces memory usage by avoiding explicit storage of large atomic models [S1]. Models are virtually instantiated [S1].
*   **Performance:** Enables interactive visualization of complex biological scenes with unprecedented amounts of atoms at high framerates [S1].
*   **Hardware Dependency:** Relies on NVIDIA RTX GPU hardware acceleration for BVH traversal [S1].
*   **Limitations:** Requires careful management of the three-level hierarchy [S1]. The abstraction of the BVH by NVIDIA drivers limits traversal control unless intermediate BLAS levels are used [S1].

## Background
*   **Origin:** The method was introduced in the "Nanouniverse" project, which aims to render complex biological scenes containing unprecedented amounts of atoms [S1].
*   **Development:** It was developed to overcome the limitations of NVIDIA OptiX 7's multi-level instancing, which required pre-defined transformation matrices and offered limited traversal control [S1].
*   **Usage:** Used for the interactive visualization of large-scale biological structures, such as cellular compartments and molecular assemblies [S1].

## Sources
[S1] Nanouniverse: Virtual Instancing of Structural Detail and Adaptive Shell Mapping., https://doi.org/10.1109/tvcg.2025.3618914, fetched 2026-10-26
