# World-Space Voxel Resolution for Remeshing

Also called: Honor world-space voxel resolution independently of the active object's transform

## Overview
This method ensures that voxel resolution is defined in world units rather than the mesh's local coordinate frame, preventing resolution artifacts caused by object scale transforms [S1, unofficial]. It differs from standard implementations by explicitly decoupling the voxel grid construction from the object's local coordinate system, ensuring that a specified world-space feature size results in consistent geometric fidelity regardless of the object's scale, rotation, or shear [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of source objects with potentially non-uniform scales, rotations, and translations; a target world-space voxel size or feature/error target; and a chosen output object frame [S1, unofficial].
*   **Outputs:** A remeshed mesh in the output object frame, preserving geometric validity and fidelity [S1, unofficial].

**Data Structures:**
*   `JoinAttempt`: A record containing `requested_world_size`, `execution_transform`, `resolved_grid_size`, `world_bounds`, `native_runtime`, and `realized_quality/cost` [S1, unofficial].

**Steps:**
1.  **Define Execution Frame:** Establish a rigid, unit-scale working frame for remeshing and explicit requested/resolved voxel units [S1, unofficial].
2.  **Transform Operands:** Transform all joined operands coherently into the execution frame, preserving evaluated geometry and correcting reflected winding when evaluated meshes cross reflected world transforms [S1, unofficial].
3.  **Construct Evaluated Mesh:** Build an owned evaluated mesh in the working frame, rather than passing a scalar voxel size through an arbitrary affine scale [S1, unofficial].
4.  **Remesh:** Perform the voxel remeshing operation within the working frame [S1, unofficial].
5.  **Map Result:** Transform the resulting mesh from the working frame into the chosen output object frame [S1, unofficial].
6.  **Validate and Commit:** Preserve source objects until the attempt is admitted and committed; use geometric validity and fidelity checks rather than connectivity scores alone to accept the result [S1, unofficial].
7.  **Record Provenance:** Record all parameters and results in the `JoinAttempt` structure; preserve explicit mode/fallback provenance and do not silently call an anisotropic result isotropic or overwrite source geometry during recovery from a failed remesh [S1, unofficial].

**Formulas:**
*   **Scale Conversion:** For uniform scale $s$, the local voxel size $v_{\text{local}}$ converts to world voxel size $v_{\text{world}} = v_{\text{local}} \times s$ [S1, unofficial]. Dividing by one scale component or a mean is incorrect for non-uniform scale or shear [S1, unofficial].

**Parameters:**
*   **Voxel Size:** The absolute floor for voxel size is a documented numerical/runtime limit or a scale-aware policy, not an accidental change in shape quality after unit conversion [S1, unofficial].
*   **Default Resolution:** Calculated as $\max(\text{world\_bounds\_extent}) / 64$ [S1, unofficial].
*   **Automatic Resolution:** Derived from declared world-space feature/error targets and a work/memory plan [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Non-Uniform Scale/Shear:** Unsupported or singular transforms must be rejected explicitly [S1, unofficial].
*   **Reflected Transforms:** Winding order must be corrected to preserve solid volume when negative scale components are present [S1, unofficial].
*   **Fidelity Acceptance:** A nonempty output alone is not sufficient for fidelity acceptance; geometric validity checks are required [S1, unofficial].
*   **Thin Features:** Narrow gaps or thin features may be lost if the voxel size exceeds the feature size in world units [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def remesh_with_world_space_resolution(objects, target_world_voxel_size, output_object_frame):
    # 1. Define rigid, unit-scale working frame
    working_frame = [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
    
    # 2 & 3. Transform operands into working frame and build evaluated mesh
    transformed_vertices = []
    transformed_normals = []
    for obj in objects:
        # Not given in the sources.
        mesh = obj.get_evaluated_mesh()
        world_matrix = obj.get_world_matrix()
        # Check for reflection to correct winding
        det = (world_matrix[0][0]*(world_matrix[1][1]*world_matrix[2][2]-world_matrix[1][2]*world_matrix[2][1]) -
               world_matrix[0][1]*(world_matrix[1][0]*world_matrix[2][2]-world_matrix[1][2]*world_matrix[2][0]) +
               world_matrix[0][2]*(world_matrix[1][0]*world_matrix[2][1]-world_matrix[1][1]*world_matrix[2][0]))
        flip_normals = det < 0
        
        for v, n in zip(mesh.vertices, mesh.normals):
            tv = [sum(world_matrix[i][j]*v[j] for j in range(3)) + world_matrix[i][3] for i in range(3)]
            tn = [sum(world_matrix[i][j]*n[j] for j in range(3)) for i in range(3)]
            if flip_normals:
                tn = [-x for x in tn]
            transformed_vertices.append(tv)
            transformed_normals.append(tn)
            
    # Compute bounds in working frame
    bounds_min = [min(v[i] for v in transformed_vertices) for i in range(3)]
    bounds_max = [max(v[i] for v in transformed_vertices) for i in range(3)]
    
    # 4. Remesh in working frame using world-space voxel size
    # Grid dimensions derived from world bounds and target voxel size
    grid_size = [int((bounds_max[i] - bounds_min[i]) / target_world_voxel_size) + 1 for i in range(3)]
    
    # Voxel kernel constructs grid from size and positions
    # Not given in the sources.
    remeshed_mesh = None 
    
    # 5. Map result to output object frame
    output_matrix = output_object_frame.get_world_matrix()
    final_vertices = [transform_point(output_matrix, v) for v in remeshed_mesh.vertices]
    final_normals = [transform_vector(output_matrix, n) for n in remeshed_mesh.normals]
    final_mesh = type('Mesh', (), {'vertices': final_vertices, 'normals': final_normals})()
    
    # 6. Validate and commit
    # Not given in the sources.
    # if not is_geometrically_valid(final_mesh): raise RemeshError("Geometric validity check failed")
        
    # 7. Record provenance
    attempt_record = JoinAttempt(
        requested_world_size=target_world_voxel_size,
        execution_transform=working_frame,
        resolved_grid_size=grid_size,
        world_bounds=[bounds_min, bounds_max],
        native_runtime=0.0,
        realized_quality=0.0
    )
    return final_mesh

def transform_point(m, v): return [sum(m[i][j]*v[j] for j in range(3)) + m[i][3] for i in range(3)]
def transform_vector(m, v): return [sum(m[i][j]*v[j] for j in range(3)) for i in range(3)]
class JoinAttempt:
    def __init__(self, requested_world_size, execution_transform, resolved_grid_size, world_bounds, native_runtime, realized_quality):
        self.requested_world_size = requested_world_size
        self.execution_transform = execution_transform
        self.resolved_grid_size = resolved_grid_size
        self.world_bounds = world_bounds
        self.native_runtime = native_runtime
        self.realized_quality = realized_quality
class RemeshError(Exception): pass
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Ensures consistent resolution across objects with different scales; prevents artifacts from non-uniform scaling; robust handling of reflected transforms [S1, unofficial].
*   **Limitations:** Requires explicit handling of complex transforms; rejection of unsupported transforms may limit applicability [S1, unofficial].
*   **When to Use:** When consistent world-space resolution is critical, such as in multi-object scenes with varying scales, or when importing geometry with non-uniform transforms [S1, unofficial].

## Background
This method addresses a limitation in standard voxel remeshing implementations where the voxel size parameter is interpreted in the mesh's local coordinate frame, leading to inconsistent resolution when objects are scaled [S1, unofficial]. The approach was proposed to ensure that voxel resolution is defined in world units, independent of the active object's transform [S1, unofficial].

## Sources
[S1] Honor world-space voxel resolution independently of the active object's transform, https://github.com/doublemover/blendslop/issues/104, fetched 2026-10-28 (unofficial)
