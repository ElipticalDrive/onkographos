# Incremental Surface Extraction
## Overview
An algorithm for extracting surfaces incrementally from the vertex hierarchy created by the Isosurface Compression Method (ICM) representation [S1, unofficial]. It uses a timestamp field to unify vertex tree modification and view-dependent vertex refinement events [S1, unofficial]. It operates on a pre-computed vertex tree, allowing for topology-preserving refinement and collapse [S1, unofficial].
## How it works
The method relies on the ICM representation, which organizes isosurface vertices into a hierarchy [S1, unofficial]. The extraction process is driven by a timestamp field that tracks state changes during modification and refinement events [S1, unofficial].

**Inputs:** ICM vertex hierarchy data structure, current isovalue, and view-dependent parameters [G].
**Outputs:** A set of triangles forming the isosurface [G].

**Data Structures:**
- **Vertex Hierarchy:** A tree structure where nodes represent vertices, storing position, connectivity, and a timestamp [S1, unofficial].
- **Timestamp Field:** A field used to track the state of vertices during modification and refinement events [S1, unofficial].

**Steps:**
1. **Initialize:** Load the ICM vertex hierarchy [S1, unofficial].
2. **Evaluate:** Use the timestamp field to track vertex tree modification and view-dependent refinement events [S1, unofficial].
3. **Refine/Collapse:** Apply the dynamic, topology-preserving vertex refinement/collapse framework [S1, unofficial]. Vertices are refined or collapsed based on error minimization and recursive subdivision [S1, unofficial].
4. **Extract:** Generate the surface from the active vertices in the hierarchy [G].

## Subtopics

### [Time-Critical Isosurface Refinement](24369-time-critical-isosurface-refinement.md)
A progressive algorithm constructing a multi-resolution isosurface hierarchy through successive refinements for online construction and smoothing. It sets itself apart from off-line decimation by building the hierarchy on-line. Choose it for dynamic scenarios requiring view-dependent updates.

## Operating characteristics
- **Strengths:** Topology-preserving, supports view-dependent refinement, handles dynamic updates via timestamp field [S1, unofficial].
- **Limitations:** Requires pre-computation of the ICM hierarchy [S1, unofficial].
- **When to use:** Large isosurfaces requiring dynamic updates or CSG operations [S1, unofficial].

## Background
Proposed in the context of multiresolution isosurface modeling and rendering [S1, unofficial]. The ICM representation is also effective for solid modeling using CSG operations, using simple binary operations for connectivity information [S1, unofficial]. The method combines error minimization and recursive subdivision for representative vertices [S1, unofficial].

## Sources
[S1] Multiresolution isosurface modeling and rendering, https://openalex.org/W2534430728, fetched 2026-10-26 (unofficial)
