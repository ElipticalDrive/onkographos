# Voxel Generation Graph

Also called: Generation Graph Node Evaluation, GenerationGraph, GenerationGraphStack, Voxel Evaluation Graph

## Overview
The Voxel Generation Graph is a stack-based evaluation system for generating voxel data (value, gradient, and material) at a specific 3D position by executing a sequence of node operations defined in a global buffer [S1, unofficial]. It solves the problem of procedural voxel generation by composing atomic primitives (noise, transforms, CSG) into a linear executable graph [S1, unofficial]. It is distinct from direct shader-based evaluation because it decouples the logical structure of the volume definition from the evaluation loop, enabling dynamic modification of voxel properties via CSG operations and material assignment at runtime [S1, unofficial].

## How it works
The method evaluates a directed acyclic graph of nodes to produce a single `Voxel` output [S1, unofficial]. The evaluation state is maintained in a fixed-size stack [S1, unofficial].

### Inputs and Outputs
*   **Input:** A global buffer of `GenerationGraphNode` structures (`generationGraphNodes`) and an integer `numberOfGenerationGraphNodes` defining the graph size [S1, unofficial]. The evaluation is triggered for a specific 3D position [S1, unofficial].
*   **Output:** A single `Voxel` structure containing the final value, gradient, and material index [S1, unofficial].

### Data Structures
The implementation relies on structures defined in the source [S1, unofficial]:

1.  **`GenerationGraphNode`**: Defines a single operation in the graph [S1, unofficial]. Layout: `uint nodeType; float4x4 transformMatrix; NoiseParameters noiseParameters; CSGPrimitive csgPrimitive; uint materialIndex; CSGOperator csgOperator` [S1, unofficial].
2.  **`GenerationGraphStack`**: The evaluation stack [S1, unofficial]. Layout: `Voxel buffer[2]; uint count` [S1, unofficial]. The stack size is strictly limited to 2 voxels [S1, unofficial]. `PushVoxel` increments `count` and stores the voxel in `buffer[count-1]` [S1, unofficial].
3.  **`Voxel`**: The data unit pushed/popped from the stack [S1, unofficial]. Contains `valueAndGradient (float4)` and gradient/position data [S1, unofficial].
4.  **`GPUVoxelVolumeCSGOperation`**: (C# struct, sequential layout) Used to apply CSG operations to existing voxel volumes [S1, unofficial]. Layout: `GPUCSGOperator CSGOperator; GPUCSGPrimitive CSGPrimitive; MaterialIndex MaterialIndex; Matrix4x4 TransformMatrix` [S1, unofficial].

### NodeType Constants
The `nodeType` field in `GenerationGraphNode` uses the following integer values [S1, unofficial]:
*   `Position`: 0
*   `Transform`: 1
*   `DomainWarp`: 2
*   `Noise`: 3
*   `CSGPrimitive`: 4
*   `Material`: 5
*   `CSGOperation`: 6
*   `Output`: 7

### Evaluation Steps
The evaluation iterates through the `generationGraphNodes` buffer from index 0 to `numberOfGenerationGraphNodes - 1` [S1, unofficial]. For each node, the corresponding operation is performed on the stack [S1, unofficial].

1.  **Initialize Stack**: Create an empty `GenerationGraphStack` with `count = 0` [S1, unofficial].
2.  **Iterate Nodes**: For `i` from 0 to `numberOfGenerationGraphNodes - 1`:
    *   Let `node` be `generationGraphNodes[i]` [S1, unofficial].
    *   Switch on `node.nodeType`:
        *   **Position (0)**: Push the current evaluation position onto the stack [S1, unofficial].
        *   **Transform (1)**: Pop position from stack, multiply by `node.transformMatrix`, push resulting position back [S1, unofficial].
        *   **DomainWarp (2)**: Pop position from stack, apply `WarpDomain` using `node.noiseParameters`, push result back [S1, unofficial].
        *   **Noise (3)**: Pop position from stack, generate FBM noise value and gradient using `node.noiseParameters`, push result [S1, unofficial].
        *   **CSGPrimitive (4)**: Pop position from stack, evaluate CSG primitive using `node.csgPrimitive`, push value and gradient [S1, unofficial].
        *   **Material (5)**: Pop value/gradient from stack, create new `Voxel` with this value/gradient and `node.materialIndex`, push back [S1, unofficial].
        *   **CSGOperation (6)**: Pop two voxels (rhs then lhs), apply `node.csgOperator` to lhs and rhs, push result [S1, unofficial]. The right-hand side is popped first to maintain standard left-hand-side operator precedence (`lhs op rhs`) [S1, unofficial].
        *   **Output (7)**: Pop final voxel from stack and return it [S1, unofficial].
3.  **Return**: Return the voxel obtained from the Output node [S1, unofficial].

### Parameters and Typical Values
*   **Stack Size**: Fixed at 2 voxels [S1, unofficial].
*   **NodeType Enum**: Integers 0 through 7 [S1, unofficial].
*   **Noise Parameters**: Specific to the noise implementation (octaves, lacunarity, gain, etc.), not detailed in the source [S1, unofficial].
*   **CSG Operators**: Standard CSG operations (Union, Intersection, Difference) [G].

### Edge Cases and Pitfalls
*   **Stack Overflow**: The stack is limited to 2 voxels. Operations requiring more than 2 operands must be structured as sequential binary operations (e.g., `A op B op C` must be `(A op B) op C`) [S1, unofficial].
*   **Operand Order**: For `CSGOperation`, the right-hand side (RHS) is popped before the left-hand side (LHS) to ensure correct operator precedence (`lhs op rhs`) [S1, unofficial].
*   **Type Safety**: The stack holds heterogeneous data (positions and voxels) represented as `Voxel` structs. The implementation must ensure that nodes pop the correct data type [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def evaluate_voxel_generation_graph(generation_graph_nodes, number_of_nodes, initial_position):
    """
    Evaluates a voxel generation graph to produce a single Voxel.
    
    Args:
        generation_graph_nodes: List of GenerationGraphNode structs.
        number_of_nodes: Integer count of nodes.
        initial_position: tuple of 3 floats, the starting 3D position.
        
    Returns:
        Voxel: The final voxel result.
    """
    stack_buffer = [None, None]
    stack_count = 0

    def push_voxel(v):
        nonlocal stack_count
        stack_buffer[stack_count] = v
        stack_count += 1

    def pop_voxel():
        nonlocal stack_count
        stack_count -= 1
        return stack_buffer[stack_count]

    for i in range(number_of_nodes):
        node = generation_graph_nodes[i]
        node_type = node.nodeType

        if node_type == 0:  # Position
            push_voxel(Voxel(value=0.0, gradient=initial_position, material_index=0))
        elif node_type == 1:  # Transform
            item = pop_voxel()
            pos = item.gradient
            new_pos = transform_matrix_multiply(node.transformMatrix, pos)
            push_voxel(Voxel(value=0.0, gradient=new_pos, material_index=item.material_index))
        elif node_type == 2:  # DomainWarp
            item = pop_voxel()
            pos = item.gradient
            warped_pos = warp_domain(pos, node.noiseParameters)
            push_voxel(Voxel(value=0.0, gradient=warped_pos, material_index=item.material_index))
        elif node_type == 3:  # Noise
            item = pop_voxel()
            pos = item.gradient
            value, gradient = generate_fbm_noise(pos, node.noiseParameters)
            push_voxel(Voxel(value=value, gradient=gradient, material_index=item.material_index))
        elif node_type == 4:  # CSGPrimitive
            item = pop_voxel()
            pos = item.gradient
            value, gradient = evaluate_csg_primitive(node.csgPrimitive, pos)
            push_voxel(Voxel(value=value, gradient=gradient, material_index=item.material_index))
        elif node_type == 5:  # Material
            voxel = pop_voxel()
            push_voxel(Voxel(value=voxel.value, gradient=voxel.gradient, material_index=node.materialIndex))
        elif node_type == 6:  # CSGOperation
            rhs = pop_voxel()
            lhs = pop_voxel()
            result_voxel = apply_csg_operation(node.csgOperator, lhs, rhs)
            push_voxel(result_voxel)
        elif node_type == 7:  # Output
            final_voxel = pop_voxel()
            return final_voxel

    raise ValueError("Graph did not produce an Output node")

def transform_matrix_multiply(matrix, position):
    x, y, z = position
    return (
        matrix[0][0]*x + matrix[1][0]*y + matrix[2][0]*z + matrix[3][0],
        matrix[0][1]*x + matrix[1][1]*y + matrix[2][1]*z + matrix[3][1],
        matrix[0][2]*x + matrix[1][2]*y + matrix[2][2]*z + matrix[3][2]
    )

def warp_domain(position, noise_params):
    return (position[0] + noise_params.scale * noise_params.offset[0],
            position[1] + noise_params.scale * noise_params.offset[1],
            position[2] + noise_params.scale * noise_params.offset[2])

def generate_fbm_noise(position, noise_params):
    value = 0.0
    gradient = (0.0, 0.0, 0.0)
    for i in range(noise_params.octaves):
        value += noise_params.gain ** i * noise_function(position, i)
        gradient = (gradient[0] + noise_params.gain ** i * noise_grad_x(position, i),
                    gradient[1] + noise_params.gain ** i * noise_grad_y(position, i),
                    gradient[2] + noise_params.gain ** i * noise_grad_z(position, i))
    return value, gradient

def evaluate_csg_primitive(primitive, position):
    value = primitive.sdf(position)
    gradient = primitive.sdf_gradient(position)
    return value, gradient

def apply_csg_operation(operator, lhs, rhs):
    if operator == "union":
        return Voxel(value=max(lhs.value, rhs.value), gradient=lhs.gradient if lhs.value > rhs.value else rhs.gradient, material_index=lhs.material_index)
    elif operator == "intersection":
        return Voxel(value=min(lhs.value, rhs.value), gradient=lhs.gradient if lhs.value < rhs.value else rhs.gradient, material_index=lhs.material_index)
    elif operator == "difference":
        return Voxel(value=lhs.value - rhs.value, gradient=lhs.gradient, material_index=lhs.material_index)
    return lhs

class Voxel:
    def __init__(self, value, gradient, material_index=0):
        self.value = value
        self.gradient = gradient
        self.material_index = material_index
```

## Operating characteristics
*   **Time Complexity**: $O(N)$, where $N$ is the number of nodes in the generation graph, as each node is evaluated exactly once [S1, unofficial].
*   **Memory Complexity**: $O(1)$ for the fixed-size stack plus $O(N)$ for the graph node buffer [S1, unofficial].
*   **Strengths**: Dynamic graph construction allows runtime modification of voxel volumes, and the stack-based approach is efficient for GPU execution [S1, unofficial].
*   **Limitations**: The stack size limit of 2 restricts single-step operation complexity, requiring sequential binary structuring for multi-operand operations [S1, unofficial].
*   **When to Use**: Suitable for procedural voxel generation in real-time applications where dynamic modification of voxel properties is required, such as in the Tuntenfisch/Voxels project [S1, unofficial].

## Background
The Voxel Generation Graph was introduced in the Tuntenfisch/Voxels project, an open-source voxel engine for Unity [S1, unofficial]. It is used to generate procedural voxel volumes by evaluating a graph of nodes that define the volume's properties (noise, CSG, materials) at runtime [S1, unofficial]. The method is part of a larger system that includes dual contouring for mesh generation and chunk-based world management [S1, unofficial].

## Sources
[S1] Tantenfisch/Voxels, https://github.com/Tantenfisch/Voxels, fetched 2026-10-26 (unofficial)
