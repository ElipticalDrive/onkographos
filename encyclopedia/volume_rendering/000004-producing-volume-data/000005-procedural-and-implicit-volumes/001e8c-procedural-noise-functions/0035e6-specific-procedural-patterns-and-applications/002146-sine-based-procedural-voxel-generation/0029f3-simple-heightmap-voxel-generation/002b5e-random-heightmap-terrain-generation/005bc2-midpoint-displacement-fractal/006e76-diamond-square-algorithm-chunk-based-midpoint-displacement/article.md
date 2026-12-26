# Diamond-Square Algorithm (Chunk-based Midpoint Displacement)

Also called: DSNoise, Midpoint Displacement

## Overview
The Diamond-Square Algorithm (Chunk-based Midpoint Displacement) is a procedural world generation method that recursively subdivides a 2D grid into squares and diamonds to compute new cell values as the average of surrounding cells plus a scaled random perturbation [S1, unofficial]. It operates asynchronously on chunks to generate a continuous world model, distinguishing itself from standard implementations by its spatial partitioning [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A chunk coordinate (implied by the asynchronous context), a global `WorldSeed`, and a `sampleLevel` integer scaling factor [S1, unofficial].
*   **Output:** A populated 2D array of `DSDataCase` instances representing the terrain heightmap for that chunk [S1, unofficial].

**Data Structures**
*   **`DSDataCase`**: Stores integer coordinates `(x, y)` and a float `Value` [S1, unofficial]. The coordinates are instantiated as `new DSDataCase(x * this.SampleLevel, y * this.SampleLevel)` to map chunk-local grid indices to world coordinates [S1, unofficial].
*   **`casesArray`**: A 2D array `casesArray[y, x]` storing `DSDataCase` instances [S1, unofficial]. It is initialized in `PrepareChunk` at index `[0,0]` and populated during generation loops [S1, unofficial].
*   **`CurrentStepLength`**: An integer representing the grid spacing between generated points at the current iteration [S1, unofficial]. It halves each step [S1, unofficial].

**Parameters**
*   **`WorldSeed`**: A global integer seed combined with the parent layer ID hash to generate deterministic chunk seeds [S1, unofficial].
*   **`sampleLevel`**: Integer scaling factor applied to local coordinates [S1, unofficial].
*   **`CurrentStepLength`**: Grid spacing at the current iteration [S1, unofficial].

**Algorithm Steps**
1.  **Initialization (`PrepareChunk`)**: Generate the center case at local coordinates `[0,0]` with a value sampled uniformly from `[0.25, 0.75]` [S1, unofficial].
2.  **Iteration Control (`GenerateChunk`)**: Determine step parity using `bool isCurrentStepSquare = currentNbStep % 2 == 1` [S1, unofficial]. Calculate `midStepLength = dataChunkLayer.CurrentStepLength / 2` [S1, unofficial].
3.  **Square-Step Traversal**: If `isCurrentStepSquare` is true, loop `i` from `0` to `secondStepPower - 1` and `j` from `0` to `CurrentStepPower - 1` [S1, unofficial]. Compute `yCaseToGenerate = i * midStepLength` and `xCaseToGenerate = midStepLength * ((i + 1) % 2) + j * dataChunkLayer.CurrentStepLength` [S1, unofficial]. Call `GenerateCase` for each coordinate [S1, unofficial].
4.  **Diamond-Step Traversal**: If `isCurrentStepSquare` is false, loop `i` and `j` from `0` to `CurrentStepPower - 1` [S1, unofficial]. Compute `yCaseToGenerate = midStepLength + i * dataChunkLayer.CurrentStepLength` and `xCaseToGenerate = midStepLength + j * dataChunkLayer.CurrentStepLength` [S1, unofficial]. Call `GenerateCase` for each coordinate [S1, unofficial].
5.  **Neighbor Retrieval (`GetCasesSummit`)**: Fetch the four surrounding cases based on step parity [S1, unofficial]. For square steps: `(x, y-midStepLength)`, `(x+midStepLength, y)`, `(x-midStepLength, y)`, `(x, y+midStepLength)` [S1, unofficial]. For diamond steps: `(x-midStepLength, y-midStepLength)`, `(x+midStepLength, y-midStepLength)`, `(x-midStepLength, y+midStepLength)`, `(x+midStepLength, y+midStepLength)` [S1, unofficial].
6.  **Value Computation (`GenerateCaseFrom`)**: Calculate the new case value as the arithmetic mean of the four retrieved cases plus a random perturbation scaled by the step ratio [S1, unofficial]. Return the new `DSDataCase` instance [S1, unofficial].

**Formula**
The new value $V_{new}$ is calculated as:
$$V_{new} = \frac{V_{TL} + V_{TR} + V_{BL} + V_{BR}}{4} + R \cdot \left(\frac{2}{S + 3}\right)^2 \cdot 0.75$$
Where:
*   $V_{TL}, V_{TR}, V_{BL}, V_{BR}$ are the values of the top-left, top-right, bottom-left, and bottom-right neighbor cases [S1, unofficial].
*   $R \in [-1, 1]$ is a random perturbation [S1, unofficial].
*   $S$ is the current iteration step number [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random

class DSDataCase:
    def __init__(self, x: int, y: int, value: float):
        self.x = x
        self.y = y
        self.value = value

def get_case_at_local(cases_array, x, y, real_nb_case_side, extended_chunks_monitor):
    # Boundary check per GetCaseAtLocal logic [S1, unofficial]
    if x < 0 or x >= real_nb_case_side or y < 0 or y >= real_nb_case_side:
        wrapped_x = x % real_nb_case_side
        wrapped_y = y % real_nb_case_side
        # Attempt to fetch from adjacent chunks [S1, unofficial]
        adjacent_chunk = extended_chunks_monitor.get_chunk_container_at(wrapped_x, wrapped_y)
        if adjacent_chunk is None:
            return None
        return adjacent_chunk.get_case(wrapped_x, wrapped_y)
    if cases_array[y][x] is None:
        return None
    return cases_array[y][x]

def generate_chunk(chunk_size: int, sample_level: int, world_seed: int) -> list[list[DSDataCase]]:
    cases_array = [[None for _ in range(chunk_size)] for _ in range(chunk_size)]
    real_nb_case_side = chunk_size
    extended_chunks_monitor = None  # Not given in the sources [G]
    
    # 1. Initialization [S1, unofficial]
    center_value = random.uniform(0.25, 0.75)
    cases_array[0][0] = DSDataCase(x=0 * sample_level, y=0 * sample_level, value=center_value)
    
    current_step_length = chunk_size
    step = 0
    
    while current_step_length > 1:
        is_current_step_square = (step % 2 == 1)
        mid_step_length = current_step_length // 2
        
        if is_current_step_square:
            current_step_power = chunk_size // current_step_length
            second_step_power = current_step_power // 2 if current_step_power > 1 else 1
            for i in range(second_step_power):
                for j in range(current_step_power):
                    y_case = i * mid_step_length
                    x_case = mid_step_length * ((i + 1) % 2) + j * current_step_length
                    generate_case(cases_array, x_case, y_case, mid_step_length, step, sample_level, real_nb_case_side, extended_chunks_monitor)
        else:
            current_step_power = chunk_size // current_step_length
            for i in range(current_step_power):
                for j in range(current_step_power):
                    y_case = mid_step_length + i * current_step_length
                    x_case = mid_step_length + j * current_step_length
                    generate_case(cases_array, x_case, y_case, mid_step_length, step, sample_level, real_nb_case_side, extended_chunks_monitor)
        
        current_step_length //= 2
        step += 1
        
    return cases_array

def generate_case(cases_array, x, y, mid_step_length, step, sample_level, real_nb_case_side, extended_chunks_monitor):
    is_current_step_square = (step % 2 == 1)
    if is_current_step_square:
        neighbor_coords = [
            (x, y - mid_step_length),
            (x + mid_step_length, y),
            (x - mid_step_length, y),
            (x, y + mid_step_length)
        ]
    else:
        neighbor_coords = [
            (x - mid_step_length, y - mid_step_length),
            (x + mid_step_length, y - mid_step_length),
            (x - mid_step_length, y + mid_step_length),
            (x + mid_step_length, y + mid_step_length)
        ]
    
    neighbor_values = []
    for nx, ny in neighbor_coords:
        case = get_case_at_local(cases_array, nx, ny, real_nb_case_side, extended_chunks_monitor)
        if case is None:
            return  # Skip generation as per GetCasesSummit logic [S1, unofficial]
        neighbor_values.append(case.value)
    
    if len(neighbor_values) != 4:
        return
        
    v_tl, v_tr, v_bl, v_br = neighbor_values
    r = random.uniform(-1, 1)
    s = step
    perturbation = r * ((2.0 / (s + 3)) ** 2) * 0.75
    new_value = (v_tl + v_tr + v_bl + v_br) / 4.0 + perturbation
    
    cases_array[y][x] = DSDataCase(x=x * sample_level, y=y * sample_level, value=new_value)
```

**Edge Cases and Pitfalls**
*   **Boundary Handling**: `GetCaseAtLocal` checks if `x < 0` or `x >= realNbCaseSide` (and same for y) [S1, unofficial]. If out of bounds, it wraps coordinates using `realNbCaseSide` and attempts to fetch from adjacent chunks via `ExtendedChunksMonitor.GetChunkContainerAt` [S1, unofficial]. If the adjacent chunk is null or the final lookup fails, it returns null, causing `GetCasesSummit` to return false and skip generation for that point [S1, unofficial].

## Operating characteristics
*   **Time Complexity**: Not given in the sources [S1, unofficial].
*   **Memory Complexity**: Not given in the sources [S1, unofficial].
*   **Measured Performance**: Not given in the sources [S1, unofficial].
*   **Strengths**: Asynchronous chunk generation allows for infinite world generation without precomputing the entire map [S1, unofficial]. Deterministic seeding ensures consistency [S1, unofficial].
*   **Limitations**: Boundary handling between chunks requires complex neighbor fetching logic [S1, unofficial]. The specific scaling factor $(2/(S+3))^2$ is non-standard compared to the typical $2^{-H \cdot S}$ fractal noise, potentially affecting the fractal dimension [G].

## Background
The method is a procedural world generation technique that recursively subdivides a 2D grid into squares and diamonds [S1, unofficial]. The specific implementation described here is from an unofficial project "Deneyr/WorldGeneration" used in a Pokemon game core to generate chunks of a procedural world [S1, unofficial]. It does not manage game logic or rendering, its only purpose is to generate world chunks asynchronously in a given area [S1, unofficial].

## Sources
[S1] Deneyr/WorldGeneration, https://github.com/Deneyr/WorldGeneration, fetched 2026-10-27 (unofficial)
