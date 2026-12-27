# Mesh Transformation via Embree RTC

Also called: xformRtcMeshOnly

## Overview
This method applies a 4x4 transformation matrix to mesh vertices within an Embree ray tracing scene buffer while preserving the original positions in the source mesh [G]. It updates the geometry in place to handle dynamic scene transformations [G].

## How it works
**Inputs:**
- A 4x4 transformation matrix $M$ [G].
- A pointer to the original mesh vertex positions $\mathbf{v}_{orig}$ [G].
- The vertex count $N$ [G].

**Outputs:**
- Updated Embree geometry buffer $\mathbf{v}_{rtc}$ with transformed positions [G].
- Updated bounding volume information for the scene [G].

**Data Structures:**
- $\mathbf{v}_{rtc}$: Array of $N$ vertices, each a 3-component float vector $(x, y, z)$ [G].
- $\mathbf{v}_{orig}$: Array of $N$ original vertex positions [G].
- $M$: 4x4 transformation matrix stored in column-major layout [G].

**Steps:**
1. Retrieve the vertex buffer pointer from the Embree geometry using `rtcGetGeometryBufferData` (Not given in the sources).
2. Initialize a running sum vector $\mathbf{avgPt} = (0, 0, 0)$ and a maximum distance variable $maxlen = 0$ [G].
3. Iterate $i$ from $0$ to $N-1$:
   a. Reset the current vertex in the RTC buffer to the original position: $\mathbf{v}_{rtc}[i] = \mathbf{v}_{orig}[i]$ [G].
   b. Perform homogeneous transformation: $\mathbf{v} = M \times [\mathbf{v}_{orig}[i].x, \mathbf{v}_{orig}[i].y, \mathbf{v}_{orig}[i].z, 1]^T$ [G].
   c. Update the RTC buffer with the transformed coordinates: $\mathbf{v}_{rtc}[i].x = \mathbf{v}.x$, $\mathbf{v}_{rtc}[i].y = \mathbf{v}.y$, $\mathbf{v}_{rtc}[i].z = \mathbf{v}.z$ [G].
   d. Accumulate the transformed position into the running average: $\mathbf{avgPt} \leftarrow \mathbf{avgPt} + \mathbf{v}$ [G].
   e. Compute the distance $d$ from the current transformed vertex to the running average centroid $\mathbf{c} = \mathbf{avgPt} / (i + 1)$: $d = \|\mathbf{v} - \mathbf{c}\|$ [G].
   f. Update the maximum distance if $d > maxlen$: $maxlen = \max(maxlen, d)$ [G].
4. After the loop, compute the final centroid $\mathbf{cp} = \mathbf{avgPt} / N$ [G].
5. Commit the geometry and scene updates in Embree to reflect the new bounding volumes (Not given in the sources).

**Parameters:**
- Typical values are not given in the sources.

**Edge Cases and Pitfalls:**
- Precision: Floating-point accumulation in $\mathbf{avgPt}$ may introduce drift for large $N$ [G].
- Boundaries: Vertices exactly on the transformation boundary may cause jitter if the matrix is not applied consistently [G].
- Pitfall: The incremental computation of $maxlen$ during the loop is incorrect because the centroid $\mathbf{c}$ changes with every iteration, leading to an inaccurate bounding radius estimate [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def transform_mesh_embree(M, v_orig, v_rtc, N):
    # 1. Get vertex buffer pointer (Embree API call, not in sources)
    # v_rtc = rtcGetGeometryBufferData(geometry, RTC_BUFFER_TYPE_VERTEX)
    
    # 2. Initialize running sum and max distance
    avgPt = [0.0, 0.0, 0.0]
    maxlen = 0.0
    
    for i in range(N):
        # 3a. Reset to original
        v_rtc[i].x = v_orig[i].x
        v_rtc[i].y = v_orig[i].y
        v_rtc[i].z = v_orig[i].z
        
        # 3b. Homogeneous transformation v = M * [x, y, z, 1]
        vx, vy, vz = v_orig[i].x, v_orig[i].y, v_orig[i].z
        v_tmp_x = M[0]*vx + M[4]*vy + M[8]*vz + M[12]
        v_tmp_y = M[1]*vx + M[5]*vy + M[9]*vz + M[13]
        v_tmp_z = M[2]*vx + M[6]*vy + M[10]*vz + M[14]
        
        # 3c. Update buffer
        v_rtc[i].x = v_tmp_x
        v_rtc[i].y = v_tmp_y
        v_rtc[i].z = v_tmp_z
        
        # 3d. Accumulate averagePt += v
        avgPt[0] += v_tmp_x
        avgPt[1] += v_tmp_y
        avgPt[2] += v_tmp_z
        
        # 3e. Compute distance to running centroid avgPt / (i+1)
        count = i + 1
        cx = avgPt[0] / count
        cy = avgPt[1] / count
        cz = avgPt[2] / count
        
        dx = v_tmp_x - cx
        dy = v_tmp_y - cy
        dz = v_tmp_z - cz
        d = (dx*dx + dy*dy + dz*dz)**0.5
        
        # 3f. Update maxlen
        if d > maxlen:
            maxlen = d
            
    # 4. Compute final centroid cp = averagePt / vertex count
    cp_x = avgPt[0] / N
    cp_y = avgPt[1] / N
    cp_z = avgPt[2] / N
    
    # 5. Commit geometry and scene (Embree API calls, not in sources)
    # rtcCommitGeometry(geometry)
    # rtcCommitScene(scene)
```

## Subtopics

### [Mesh Transformation](6214-mesh-transformation.md)
Applies a 4x4 transformation matrix to mesh vertices and normals to update geometry in place or return a new list of transformed meshes. It differs from generic matrix multiplication by explicitly handling position vectors (w=1) versus normal vectors (w=0) and managing bounding volume invalidation [G].

## Operating characteristics
Time complexity is $O(N)$ where $N$ is the number of vertices, as each vertex is transformed and the bounding volume is updated [G]. Memory complexity is $O(1)$ auxiliary space beyond the input buffers [G]. The method is efficient for dynamic scenes but requires committing the geometry to Embree after transformation, which incurs a synchronization cost [G]. The inaccurate bounding volume calculation (pitfall) may lead to over- or under-estimation of the scene bounds, potentially affecting ray traversal efficiency [G].

## Background
The method originates from implementations within the Embree ray tracing ecosystem [G]. It is used in contexts requiring dynamic mesh updates within Embree-based rendering pipelines [G].

## Sources
[S1] whu-lyh/flod, https://github.com/whu-lyh/flod, fetched 2026-10-27 (unofficial)
