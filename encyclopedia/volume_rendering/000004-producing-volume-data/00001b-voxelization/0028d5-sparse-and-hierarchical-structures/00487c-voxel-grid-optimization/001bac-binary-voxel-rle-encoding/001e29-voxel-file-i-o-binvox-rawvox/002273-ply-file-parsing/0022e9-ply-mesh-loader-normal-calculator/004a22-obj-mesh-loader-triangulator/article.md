# OBJ Mesh Loader & Triangulator
Also called: OBJ Mesh Loading and Triangulation, tinyobj OBJ Loader
## Overview
Reads an OBJ file, extracts vertex positions and face indices, and ensures all polygons are triangulated [S1, unofficial]. It differs from [PLY Mesh Loader & Normal Calculator](2859-ply-mesh-loader-normal-calculator.md) by parsing the Wavefront OBJ format rather than PLY, and specifically handles the triangulation step which the parent method does not perform [S1, unofficial][G].
## How it works
Inputs: OBJ file path. Outputs: Triangulated vertex positions and face indices [S1, unofficial].
Data structures: `vertices` list of 3D floats (3 fields per vertex); `faces` list of integer indices; `triangles` list of 3-tuple indices [G].
Numbered steps:
1. Initialize configuration with triangulation enabled [S1, unofficial].
2. Parse the OBJ file, reading vertex declarations (`v`) and face declarations (`f`) [G].
3. Convert 1-based face indices to 0-based, handling negative indices by wrapping to the end of the vertex list [G].
4. Fan-triangulate each face with more than three vertices into a list of triangles [G].
5. Return the flattened vertex array and triangle index array [G].
Formulas: Index conversion uses $i_{0} = i_{1} - 1$ for positive indices, and $i_{0} = i_{1} + V$ for negative indices, where $V$ is the total vertex count [G].
Parameters: `triangulate` flag (default `true`) [S1, unofficial].
Edge cases: Negative indices wrap around; non-triangle faces fan-triangulated; comments and empty lines skipped [G].
Pseudocode:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def load_obj_triangulate(filepath):
    vertices = []
    faces = []
    with open(filepath, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if not parts or parts[0].startswith('#'):
                continue
            if parts[0] == 'v':
                vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif parts[0] == 'f':
                face = []
                for idx_str in parts[1:]:
                    idx = int(idx_str.split('/')[0]) - 1
                    if idx < 0:
                        idx += len(vertices)
                    face.append(idx)
                faces.append(face)
    triangles = []
    for face in faces:
        if len(face) < 3:
            continue
        v0 = face[0]
        for i in range(1, len(face) - 1):
            triangles.append([v0, face[i], face[i + 1]])
    return vertices, triangles
```
## Subtopics

### [OBJ Mesh Export](14775-obj-mesh-export.md)
Writes a 3D mesh to an OBJ file, supporting optional per-vertex RGB colors. It converts internal mesh representations into the standard Wavefront OBJ text format. Unlike [PLY File Parsing](12665-ply-file-parsing.md) which handles binary/ASCII PLY, this method specifically targets the simpler OBJ structure. It differs from [PLY Mesh Loader & Normal Calculator](2859-ply-mesh-loader-normal-calculator.md) by being an exporter rather than a loader, and from [OBJ Mesh Loader & Triangulator](12664-obj-mesh-loader-triangulator.md) by writing rather than reading. Choose it when OBJ export is required [G].

## Operating characteristics
Time and memory complexity: Not given in the sources [S1, unofficial].
Measured performance: Not given in the sources [S1, unofficial].
Strengths: Simple API, built-in triangulation [S1, unofficial].
Limitations: Relies on external library (tinyobj) in the reference implementation [S1, unofficial].
When to use: When OBJ format is required and triangulation is needed [G].
When not: When PLY is preferred or custom parsing is required [G].
## Background
Origin: Not given in the sources [S1, unofficial].
History: Uses the tinyobj library for parsing in the reference implementation [S1, unofficial].
Usage: Used in mesh-to-volume conversion pipelines [S1, unofficial].
## Sources
[S1] zzilch/Mesh2Volume, https://github.com/zzilch/Mesh2Volume, fetched 2026-10-26 (unofficial)
