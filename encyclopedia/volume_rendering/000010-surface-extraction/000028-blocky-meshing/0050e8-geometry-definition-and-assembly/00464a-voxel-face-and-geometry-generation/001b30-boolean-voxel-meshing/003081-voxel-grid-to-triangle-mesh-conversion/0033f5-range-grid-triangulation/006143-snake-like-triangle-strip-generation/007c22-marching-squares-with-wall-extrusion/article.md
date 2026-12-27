# Marching Squares with Wall Extrusion

Also called: SquareGrid Triangulation

## Overview
A procedural mesh generation technique that converts a 2D binary grid map into a 3D surface mesh using the Marching Squares algorithm, followed by a vertical extrusion step to create walls for cave boundaries [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A 2D integer array `map` of size $W \times H$ containing binary values (0 for empty, 1 for wall), and a `squareSize` (float) defining the physical dimensions of each grid cell [S1, unofficial].
- Output: A Unity `Mesh` object containing vertices and triangles for the top surface, and a separate `Mesh` object for the vertical walls [S1, unofficial].

**Data Structures:**
1. **SquareGrid**: Contains a 2D array `squares` of `Square` objects. The constructor takes an `int[,] map` and a `float squareSize`, and creates a `ControlNode` array of size `(map width, map height)` [S1, unofficial].
2. **Square**: Contains four `ControlNode` references (`topLeft`, `topRight`, `bottomRight`, `bottomLeft`) representing corners, four `Node` references (`centerTop`, `centerRight`, `centerBottom`, `centerLeft`) representing edge midpoints, and an `int configuration` [S1, unofficial].
3. **ControlNode** (inherits `Node`): Contains a `bool active`, `Node aboveNode`, `Node rightNode`, and a `position` [S1, unofficial]. The `aboveNode` is positioned at `position + Vector3.forward * size/2`, and `rightNode` at `position + Vector3.right * size/2` [S1, unofficial].
4. **Triangle**: Struct with `int vertexIndexA`, `vertexIndexB`, `vertexIndexC`, an `int[] vertices` array of size 3 for indexing, and a method `Contains(int vertexIndex)` returning true if the index matches any of the three [S1, unofficial].
5. **Global Lists**: `vertices` (stores unique vertex positions), `triangles` (stores vertex indices for the top mesh), `triangleDictionary` (maps vertex index to adjacent triangles for adjacency tracking), `checkedVertices` (tracks processed vertices during outline tracing), and `outlines` (stores loops of vertex indices for wall generation) [S1, unofficial].

**Numbered Steps:**
1. **Initialize Data Structures**: Clear `vertices`, `triangles`, `triangleDictionary`, `checkedVertices`, and `outlines`. Create the `SquareGrid` from the input map and `squareSize` [S1, unofficial].
2. **Iterate Grid**: Loop through every square in `squareGrid.squares` using nested loops for $x$ from 0 to `squareGrid.squares.GetLength(0)` and $y$ from 0 to `squareGrid.squares.GetLength(1)`, calling `TriangulateSquare` for each [S1, unofficial].
3. **Triangulate Square**: Determine the square's `configuration` integer $C$ (0–15) based on the `active` status of its four corners. The configuration formula is $C = 8 \cdot A_{TL} + 4 \cdot A_{TR} + 2 \cdot A_{BR} + 1 \cdot A_{BL}$, where $A$ is 1 if active and 0 otherwise [S1, unofficial].
4. **Mesh From Points**: Based on the configuration, call `MeshFromPoints` with specific `Node` arguments (corners and edge midpoints) to define the polygon vertices for that square case [S1, unofficial].
5. **Assign Vertices**: For each point, if its `vertexIndex` is -1, assign it the current count of the global `vertices` list, add its position to the list, and update `vertexIndex` [S1, unofficial].
6. **Create Triangles**: Connect the first point to subsequent pairs: if `points.Length >= 3`, create triangle $(0,1,2)$; if $\ge 4$, $(0,2,3)$; if $\ge 5$, $(0,3,4)$; if $== 6$, $(0,4,5)$ [S1, unofficial].
7. **Finalize Top Mesh**: Assign the generated `vertices` and `triangles` to a Unity `Mesh` object and call `RecalculateNormals` [S1, unofficial].
8. **Create Wall Mesh**: Call `CalculateMeshOutlines` to identify boundary edges. For each outline loop, iterate through consecutive pairs of vertices $(i, i+1)$. Create a quad by adding four vertices to `wallVertices`: top-left (`outline[i]`), top-right (`outline[i+1]`), bottom-left (`outline[i] - up * wallHeight`), bottom-right (`outline[i+1] - up * wallHeight`). Add two triangles for each quad using indices from `startIndex`: Triangle 1 $(startIndex+0, startIndex+2, startIndex+3)$, Triangle 2 $(startIndex+3, startIndex+1, startIndex+0)$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vec3:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = x, y, z
    def __add__(self, other): return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)
    def __sub__(self, other): return Vec3(self.x - other.x, self.y - other.y, self.z - other.z)
    def __mul__(self, s): return Vec3(self.x * s, self.y * s, self.z * s)

UP = Vec3(0, 1, 0)

class Node:
    def __init__(self, position, active=False, size=1.0):
        self.position = position
        self.vertexIndex = -1
        self.active = active
        self.size = size
        self.aboveNode = None
        self.rightNode = None

class Square:
    def __init__(self, topLeft, topRight, bottomRight, bottomLeft, size):
        self.topLeft = topLeft
        self.topRight = topRight
        self.bottomRight = bottomRight
        self.bottomLeft = bottomLeft
        self.centerTop = Node((topLeft.position + topRight.position) * 0.5, size=size)
        self.centerRight = Node((topRight.position + bottomRight.position) * 0.5, size=size)
        self.centerBottom = Node((bottomRight.position + bottomLeft.position) * 0.5, size=size)
        self.centerLeft = Node((bottomLeft.position + topLeft.position) * 0.5, size=size)
        self.configuration = 0

class Triangle:
    def __init__(self, a, b, c):
        self.a = a
        self.b = b
        self.c = c
        self.vertices = [a, b, c]
    def Contains(self, idx):
        return idx in self.vertices

class SquareGrid:
    def __init__(self, squares, width, height):
        self.squares = squares
        self.width = width
        self.height = height

def create_square_grid(map_data, square_size):
    width = len(map_data)
    height = len(map_data[0])
    nodes = [[Node(Vec3(x * square_size, 0, y * square_size), active=bool(map_data[x][y]), size=square_size) for y in range(height)] for x in range(width)]
    for x in range(width):
        for y in range(height):
            if x + 1 < width: nodes[x][y].rightNode = nodes[x+1][y]
            if y + 1 < height: nodes[x][y].aboveNode = nodes[x][y+1]
    squares = [[None for _ in range(height-1)] for _ in range(width-1)]
    for x in range(width-1):
        for y in range(height-1):
            squares[x][y] = Square(nodes[x][y], nodes[x+1][y], nodes[x+1][y+1], nodes[x][y+1], square_size)
    return SquareGrid(squares, width-1, height-1)

def generate_mesh(map_data, square_size):
    square_grid = create_square_grid(map_data, square_size)
    vertices = []
    triangles = []
    triangle_dictionary = {}
    checked_vertices = []
    outlines = []
    
    for x in range(square_grid.width):
        for y in range(square_grid.height):
            triangulate_square(square_grid.squares[x][y], vertices, triangles, triangle_dictionary, checked_vertices)
            
    calculate_mesh_outlines(vertices, triangles, triangle_dictionary, checked_vertices, outlines)
    create_wall_mesh(vertices, outlines, wall_height=5.0)

def triangulate_square(square, vertices, triangles, triangle_dictionary, checked_vertices):
    config = 0
    if square.topLeft.active: config += 8
    if square.topRight.active: config += 4
    if square.bottomRight.active: config += 2
    if square.bottomLeft.active: config += 1
    square.configuration = config
    
    points = []
    if config == 0: pass
    elif config == 1: points = [square.centerLeft, square.centerBottom, square.bottomLeft]
    elif config == 2: points = [square.bottomRight, square.centerBottom, square.centerRight]
    elif config == 4: points = [square.topRight, square.centerRight, square.centerTop]
    elif config == 8: points = [square.topLeft, square.centerTop, square.centerLeft]
    elif config == 3: points = [square.centerRight, square.bottomRight, square.bottomLeft, square.centerLeft]
    elif config == 6: points = [square.centerTop, square.topRight, square.bottomRight, square.centerBottom]
    elif config == 9: points = [square.topLeft, square.centerTop, square.centerBottom, square.bottomLeft]
    elif config == 12: points = [square.topLeft, square.topRight, square.centerRight, square.centerLeft]
    elif config == 5: points = [square.centerTop, square.topRight, square.centerRight, square.centerBottom, square.bottomLeft, square.centerLeft]
    elif config == 10: points = [square.topLeft, square.centerTop, square.centerRight, square.bottomRight, square.centerBottom, square.centerLeft]
    elif config == 7: points = [square.centerTop, square.topRight, square.bottomRight, square.bottomLeft, square.centerLeft]
    elif config == 11: points = [square.topLeft, square.centerTop, square.centerRight, square.bottomRight, square.bottomLeft]
    elif config == 13: points = [square.topLeft, square.topRight, square.centerRight, square.centerBottom, square.bottomLeft]
    elif config == 14: points = [square.topLeft, square.topRight, square.bottomRight, square.centerBottom, square.centerLeft]
    elif config == 15:
        points = [square.topLeft, square.topRight, square.bottomRight, square.bottomLeft]
        checked_vertices.append(square.topLeft.vertexIndex)
        checked_vertices.append(square.topRight.vertexIndex)
        checked_vertices.append(square.bottomRight.vertexIndex)
        checked_vertices.append(square.bottomLeft.vertexIndex)
        
    mesh_from_points(points, vertices, triangles, triangle_dictionary)

def mesh_from_points(points, vertices, triangles, triangle_dictionary):
    assign_vertices(points, vertices)
    if len(points) >= 3: create_triangle(points[0], points[1], points[2], triangles, triangle_dictionary)
    if len(points) >= 4: create_triangle(points[0], points[2], points[3], triangles, triangle_dictionary)
    if len(points) >= 5: create_triangle(points[0], points[3], points[4], triangles, triangle_dictionary)
    if len(points) == 6: create_triangle(points[0], points[4], points[5], triangles, triangle_dictionary)

def assign_vertices(points, vertices):
    for point in points:
        if point.vertexIndex == -1:
            point.vertexIndex = len(vertices)
            vertices.append(point.position)

def create_triangle(a, b, c, triangles, triangle_dictionary):
    triangles.append(a.vertexIndex)
    triangles.append(b.vertexIndex)
    triangles.append(c.vertexIndex)
    triangle = Triangle(a.vertexIndex, b.vertexIndex, c.vertexIndex)
    add_triangle(a.vertexIndex, triangle, triangle_dictionary)
    add_triangle(b.vertexIndex, triangle, triangle_dictionary)
    add_triangle(c.vertexIndex, triangle, triangle_dictionary)

def add_triangle(vertex_index, triangle, triangle_dictionary):
    if vertex_index not in triangle_dictionary:
        triangle_dictionary[vertex_index] = []
    triangle_dictionary[vertex_index].append(triangle)

def calculate_mesh_outlines(vertices, triangles, triangle_dictionary, checked_vertices, outlines):
    for vertex_index in range(len(vertices)):
        if vertex_index not in checked_vertices:
            next_vertex = get_connected_outline_vertex(vertex_index, triangle_dictionary, checked_vertices)
            if next_vertex is not None:
                outline = [vertex_index]
                follow_outline(next_vertex, outline, checked_vertices, triangle_dictionary)
                outline.append(vertex_index)
                outlines.append(outline)

def follow_outline(current_vertex, outline, checked_vertices, triangle_dictionary):
    outline.append(current_vertex)
    checked_vertices.append(current_vertex)
    next_vertex = get_connected_outline_vertex(current_vertex, triangle_dictionary, checked_vertices)
    if next_vertex is not None:
        follow_outline(next_vertex, outline, checked_vertices, triangle_dictionary)

def get_connected_outline_vertex(vertex_index, triangle_dictionary, checked_vertices):
    if vertex_index not in triangle_dictionary:
        return None
    for triangle in triangle_dictionary[vertex_index]:
        for v in triangle.vertices:
            if v != vertex_index and v not in checked_vertices:
                if is_outline_edge(vertex_index, v, triangle_dictionary):
                    return v
    return None

def is_outline_edge(vertex_a, vertex_b, triangle_dictionary):
    count = 0
    if vertex_a in triangle_dictionary:
        for triangle in triangle_dictionary[vertex_a]:
            if vertex_b in triangle.vertices:
                count += 1
    return count == 1

def create_wall_mesh(vertices, outlines, wall_height=5.0):
    wall_vertices = []
    wall_triangles = []
    for outline in outlines:
        for i in range(len(outline) - 1):
            start_index = len(wall_vertices)
            wall_vertices.append(vertices[outline[i]])
            wall_vertices.append(vertices[outline[i+1]])
            wall_vertices.append(vertices[outline[i]] - UP * wall_height)
            wall_vertices.append(vertices[outline[i+1]] - UP * wall_height)
            wall_triangles.extend([start_index + 0, start_index + 2, start_index + 3])
            wall_triangles.extend([start_index + 3, start_index + 1, start_index + 0])
```

**Parameters:**
- `wallHeight`: The vertical height of the extruded walls. Typical value: 5.0 [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Vertex Reuse**: The algorithm uses a global vertices list and assigns indices only if `vertexIndex` is -1. This ensures shared vertices between adjacent squares are merged into a single vertex in the final mesh, allowing for smooth normals and correct outline detection [S1, unofficial].
- **Outline Closure**: The `FollowOutline` function is recursive. The main loop in `CalculateMeshOutlines` adds the start vertex to the outline list after the recursive `FollowOutline` returns, ensuring the loop is closed by appending the start vertex at the end [S1, unofficial].
- **Boundary Conditions**: The source code applies a border of walls around the map before meshing to ensure the outer edges are treated as boundaries [S1, unofficial].

## Operating characteristics
- **Time Complexity**: Not given in the sources. [S1, unofficial]
- **Memory Complexity**: Not given in the sources. [S1, unofficial]
- **Measured Performance**: Not given in the sources. [S1, unofficial]
- **Strengths**: Not given in the sources. [S1, unofficial]
- **Limitations**: Not given in the sources. [S1, unofficial]
- **When to use**: Not given in the sources. [S1, unofficial]
- **When not to use**: Not given in the sources. [S1, unofficial]

## Background
Originated from a Unity tutorial on procedural cave generation [S1, unofficial]. The method combines the classic Marching Squares algorithm (introduced by Lorensen and Cline in 1987 for isosurface extraction) [G] with a custom wall extrusion step tailored for game development in Unity. It is used for generating 2D cave maps that are then rendered as 3D environments [S1, unofficial].

## Sources
[S1] Datedsandwich/procedural-cave-generation, https://github.com/Datedsandwich/procedural-cave-generation, fetched 2026-11-04 (unofficial)
