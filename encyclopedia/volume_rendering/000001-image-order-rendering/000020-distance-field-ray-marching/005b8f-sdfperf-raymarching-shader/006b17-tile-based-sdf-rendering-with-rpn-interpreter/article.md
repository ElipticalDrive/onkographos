# Tile-based SDF Rendering with RPN Interpreter

Also called: Chunked SDF rendering, SDF interpreter with command buffers

## Overview
This method renders large worlds composed of Signed Distance Functions (SDFs) by partitioning the scene into tiles, pruning irrelevant primitives per tile, and evaluating the remaining SDF expression in the fragment shader using a Reverse Polish Notation (RPN) interpreter [S1, unofficial]. It solves the problem of shader compilation latency and memory constraints when dealing with complex, large-scale SDF scenes [S1, unofficial]. Unlike [SDFPerf Raymarching Shader](16929-sdfperf-raymarching-shader.md), which generates static shader code, this approach uses a dynamic interpreter pattern with command and operand buffers, allowing for on-the-fly simplification and avoiding the prohibitive cost of recompiling shaders for every tile [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A world defined by a set of SDF primitives, their transformations, and a tile partitioning scheme [S1, unofficial].
*   **Output:** A rendered image where each tile displays the SDF evaluation for that region [S1, unofficial].

**Data Structures:**
The shader requires two input buffers per tile:
1.  **Command Buffer:** An integer array containing opcodes (e.g., `union`, `add`, `multiply`, `point_primitive`, `segment_primitive`) [S1, unofficial].
2.  **Operand Buffer:** A float array containing numerical values, such as primitive parameters and transformation matrices, consumed by the commands [S1, unofficial].

**Algorithm Steps:**
1.  **Define Usefulness Bounds:** Assign each primitive a finite distance beyond which its contribution to the SDF is considered zero [S1, unofficial]. Select or modify the distance-to-height mapping curve so it reaches zero at a finite distance [S1, unofficial].
2.  **Tile Partitioning:** Split the world into tiles (chunks) small enough to fit within the shader's memory constraints for the command and operand buffers [S1, unofficial].
3.  **Pruning:** For each tile, identify primitives whose usefulness bounds do not intersect the tile and remove them from the local SDF expression [S1, unofficial].
4.  **Tree Simplification:** Simplify the remaining operation tree by applying algebraic identities to eliminate zero contributions [S1, unofficial]. Specifically, replace $x \times 0$ with $0$ and $x + 0$ with $x$ until no further simplification is possible [S1, unofficial].
5.  **RPN Conversion (CPU):** Rewrite the simplified SDF expression into Reverse Polish Notation (RPN) and generate the corresponding integer command buffer and float operand buffer for the tile [S1, unofficial].
6.  **Shader Execution (GPU):** In the fragment shader, execute a loop over the command buffer [S1, unofficial]. Maintain a stack of float values [S1, unofficial]. For each command, consume operands from the float buffer as needed, perform the operation, and push the result back onto the stack [S1, unofficial]. The final value on the stack is the SDF value for the fragment [S1, unofficial].

**Parameters:**
*   **Stack Size:** The maximum depth of the evaluation stack must be determined during the simplification phase and fixed in the shader implementation [S1, unofficial]. It must be reasonably small to fit within shader memory limits [S1, unofficial].

**Pitfalls:**
*   **Shader Compilation Time:** Generating unique shader code for each tile (e.g., via string concatenation) is prohibitively slow for large unions; compiling an SDF consisting of thousands of circles takes over 30 seconds [S1, unofficial]. The RPN interpreter approach avoids this by using a single generic shader program [S1, unofficial].
*   **Stack Overflow:** If the simplification step is insufficient, the stack depth may exceed the fixed size allocated in the shader, leading to incorrect results or crashes [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants for command opcodes (integer values)
UNION = 0
ADD = 1
MULTIPLY = 2
POINT_PRIMITIVE = 3
SEGMENT_PRIMITIVE = 4

# CPU Side: Tile Processing
def process_tile(primitives, tile_bounds):
    # Step 1 & 3: Prune primitives based on usefulness bounds
    active_primitives = []
    for prim in primitives:
        # Sources do not specify the exact bounding intersection algorithm [S1, unofficial]
        if intersects_bounds(prim.usefulness_bounds, tile_bounds):
            active_primitives.append(prim)

    # Step 4: Simplify the operation tree
    # Replace x * 0 with 0 and x + 0 with x until no further simplification is possible [S1, unofficial]
    # Sources do not specify the tree simplification algorithm [S1, unofficial]
    simplified_tree = simplify_tree(build_sdf_tree(active_primitives))

    # Step 5: Convert to RPN and generate buffers
    # Sources do not specify the RPN conversion algorithm [S1, unofficial]
    rpn_commands, operands = convert_to_rpn(simplified_tree)

    return rpn_commands, operands

# GPU Side: Fragment Shader Interpreter
# Globals: command_buffer (list[int]), operand_buffer (list[float])
# Globals: cmd_idx (int), op_idx (int), stack (list[float]), stack_ptr (int)
# Input: current_fragment_pos (vec3)

def evaluate_sdf():
    stack_ptr = 0
    cmd_idx = 0
    op_idx = 0

    while cmd_idx < len(command_buffer):
        cmd = command_buffer[cmd_idx]
        cmd_idx += 1

        if cmd == UNION:
            b = stack[stack_ptr - 1]
            a = stack[stack_ptr - 2]
            stack[stack_ptr - 2] = min(a, b)
            stack_ptr -= 1
        elif cmd == ADD:
            b = stack[stack_ptr - 1]
            a = stack[stack_ptr - 2]
            stack[stack_ptr - 2] = a + b
            stack_ptr -= 1
        elif cmd == MULTIPLY:
            b = stack[stack_ptr - 1]
            a = stack[stack_ptr - 2]
            stack[stack_ptr - 2] = a * b
            stack_ptr -= 1
        elif cmd == POINT_PRIMITIVE:
            # Read 3D center and 1D radius from operand buffer
            center = [operand_buffer[op_idx], operand_buffer[op_idx + 1], operand_buffer[op_idx + 2]]
            op_idx += 3
            radius = operand_buffer[op_idx]
            op_idx += 1
            # Push result onto stack [G]
            stack[stack_ptr] = length(subtract(current_fragment_pos, center)) - radius
            stack_ptr += 1
        elif cmd == SEGMENT_PRIMITIVE:
            # Read two 3D points and 1D radius
            p1 = [operand_buffer[op_idx], operand_buffer[op_idx + 1], operand_buffer[op_idx + 2]]
            op_idx += 3
            p2 = [operand_buffer[op_idx], operand_buffer[op_idx + 1], operand_buffer[op_idx + 2]]
            op_idx += 3
            radius = operand_buffer[op_idx]
            op_idx += 1
            # Push result onto stack [G]
            stack[stack_ptr] = distance_to_segment(current_fragment_pos, p1, p2) - radius
            stack_ptr += 1
        else:
            # Unknown command; skip or handle error [G]
            pass

    return stack[0]
```

## Subtopics

### One-Quad-Per-Primitive Rendering
Renders each SDF object as a separate quad [S1, unofficial]. It is simpler to implement and optimal in terms of primitive evaluation count but may struggle to keep GPU cores busy due to overdraw and state changes [S1, unofficial]. It is preferred when overlapping per pixel is low [S1, unofficial].

### Static Shader Generation
Generates a unique shader string for the entire scene or large chunks [S1, unofficial]. It is simple but suffers from extreme compilation times for complex scenes (thousands of primitives) [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The CPU side complexity depends on the pruning and simplification algorithms [S1, unofficial]. For worlds with millions of primitives, spatial hierarchies (e.g., BVH, Octree) are required to scale the pruning process efficiently [S1, unofficial]. The GPU side complexity is linear with respect to the number of commands in the RPN buffer for the tile [S1, unofficial].
*   **Memory Complexity:** The shader memory usage is fixed per tile, determined by the size of the command buffer, operand buffer, and the maximum stack depth [S1, unofficial]. This allows rendering of large worlds by tiling, as only a subset of primitives is loaded per tile [S1, unofficial].
*   **Strengths:** Avoids shader compilation overhead; allows dynamic simplification; scales to large worlds via tiling [S1, unofficial].
*   **Limitations:** Requires a fixed stack size; simplification logic can be complex; tiling introduces boundary artifacts if not handled carefully (not detailed in sources) [S1, unofficial].
*   **When to Use:** Large worlds with many overlapping SDF primitives where static shader generation is too slow [S1, unofficial].
*   **When Not to Use:** Scenes with very few primitives where the overhead of tiling and interpretation outweighs the benefits; scenes where dynamic stack depth is unpredictable and cannot be bounded [S1, unofficial].

## Background
This method was proposed in a 2020 discussion on Computer Graphics Stack Exchange as a solution to the problem of rendering large SDF worlds without incurring the high cost of on-the-fly shader compilation [S1, unofficial]. It builds on the concept of tile-based rendering to manage local complexity and applies the interpreter pattern with RPN to decouple the SDF expression structure from the shader code [S1, unofficial].

## Sources
[S1] SDF rendering for large world, https://computergraphics.stackexchange.com/questions/9708/sdf-rendering-for-large-world, fetched 2026-10-27 (unofficial)
