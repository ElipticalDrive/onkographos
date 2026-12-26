# Conservative Density Evaluation

Also called: Conservative Density

## Overview
Conservative Density Evaluation is a ray marching optimization that avoids evaluating expensive volumetric material graphs (such as Albedo, Emissive Color, and Extinction) for samples where the participating medium is empty [S1]. It uses a user-specified, inexpensive "conservative density" check as a gate; if this check indicates no medium, the expensive material evaluation is skipped entirely [S1]. Unlike standard material graph evaluation which runs for every sample, this method uses a cheap scalar/vector check to save performance when density is zero [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A `Vector3` value representing the conservative density, typically provided via a `Volumetric Advanced Output` node in the material graph. The X component of this vector is the active trigger [S1].
*   **Output:** The result of the expensive material graph (Albedo, Emissive Color, Extinction) if the density is positive; otherwise, the sample is skipped or treated as empty [S1].

**Data Structures:**
*   **Conservative Density Vector:** A 3-component floating-point vector (`Vector3`). Only the X component is used for the branching decision [S1].

**Algorithm Steps:**
1.  **Evaluate Conservative Density:** At each ray marching sample point, evaluate the graph connected to the conservative density input on the `Volumetric Advanced Output` node. This graph must be inexpensive to compute (e.g., a top-down 2D texture lookup) [S1].
2.  **Check Threshold:** Read the X component of the resulting conservative density vector [S1].
3.  **Branch Decision:**
    *   If `ConservativeDensity.X > 0`: Proceed to evaluate the expensive material graph plugged into the `Main Material` node. This graph computes Albedo, Emissive Color, and Extinction [S1].
    *   If `ConservativeDensity.X <= 0`: Skip the expensive material evaluation and proceed directly to the next ray marching sample [S1].
4.  **Access Material Values:** If the expensive graph was evaluated, access its output values using the `Volumetric Advanced Input` node. This node retrieves the values computed in the previous step, avoiding recomputation of the conservative density or material logic [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vector3:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z

class MaterialResult:
    def __init__(self):
        self.albedo = (0.0, 0.0, 0.0)
        self.emissive = (0.0, 0.0, 0.0)
        self.extinction = 0.0

def ray_march_sample(ray_position):
    # Step 1: Evaluate the inexpensive conservative density graph on the Volumetric Advanced Output node
    conservative_density_vector = evaluate_conservative_density_graph(ray_position)
    
    # Step 2: Check the X component of the conservative density vector
    density_x = conservative_density_vector.x
    
    # Step 3: Branch decision
    if density_x > 0:
        # Evaluate the expensive material graph plugged into the Main Material node (Albedo, Emissive Color, Extinction)
        material_result = evaluate_expensive_material_graph(ray_position)
        
        # Step 4: Access values via Volumetric Advanced Input node to avoid recomputation
        albedo = material_result.albedo
        emissive = material_result.emissive
        extinction = material_result.extinction
        
        return {
            'albedo': albedo,
            'emissive': emissive,
            'extinction': extinction,
            'evaluated': True
        }
    else:
        # Skip expensive evaluation, proceed to next sample
        return {
            'albedo': (0.0, 0.0, 0.0),
            'emissive': (0.0, 0.0, 0.0),
            'extinction': 0.0,
            'evaluated': False
        }

def evaluate_conservative_density_graph(position):
    # Sources do not specify the implementation of the conservative density graph evaluation.
    return Vector3(x=0.0, y=0.0, z=0.0)

def evaluate_expensive_material_graph(position):
    # Sources do not specify the implementation of the expensive material graph evaluation.
    return MaterialResult()
```

**Parameters:**
*   **Conservative Density Threshold:** The threshold is fixed at `0`. If the X component is greater than `0`, the material is evaluated; otherwise, it is skipped [S1].
*   **Conservative Density Graph:** The user-defined graph connected to the `Volumetric Advanced Output` node. It must be "inexpensively reasonable to evaluate" [S1]. A common implementation is a top-down 2D texture describing cloud density [S1].

**Edge Cases and Pitfalls:**
*   **Alpha Holdout:** Cloud rendering will force the expensive path (bypassing the optimization) when `r.PostProcessing.PropagateAlpha` is enabled, or when features such as Exponential Height Fog, Volumetric Cloud, or Sky Atmosphere have alpha holdout enabled [S1].
*   **Dynamic Branching Limitation:** Unreal Engine material graphs do not support dynamic branching natively. The `Conservative Density` input is required to enable this skipping behavior; without it, the expensive material graph would be evaluated for every sample regardless of density [S1].
*   **Ray Tracing:** The cloud system does not support Ray Tracing features for volumetric clouds; they are only taken into account as rendered into the Sky Light [S1].

## Operating characteristics
*   **Performance:** Significantly reduces cost when cloud density is zero by avoiding the evaluation of Albedo, Emissive Color, and Extinction [S1].
*   **Memory:** No additional memory structures are described beyond the standard material graph inputs [S1].
*   **Strengths:** Allows for complex material graphs without proportional performance cost in empty space [S1].
*   **Limitations:** Not given in the sources.
*   **When to use:** When ray marching atmospheric clouds or participating media where large portions of the ray path are empty, and the engine does not support native dynamic branching in material graphs [S1].

## Background
Conservative Density Evaluation was introduced in Unreal Engine as an optimization for the Volumetric Cloud system. It addresses the high cost of evaluating full material graphs for every sample in atmospheric ray marching [S1].

## Sources
[S1] Volumetric Cloud Component in Unreal Engine | Unreal Engine 5.8 Documentation | Epic Developer Community, https://dev.epicgames.com/documentation/en-us/unreal-engine/volumetric-cloud-component-in-unreal-engine, fetched 2026-10-30
