# Volumetric Parity Test

Also called: Ray-marching shader implementation

## Overview
The Volumetric Parity Test (VPT) classifies a 3D point as inside or outside a solid volume represented by a Volumetric Depth Sprite (VDS) [S1]. It solves pixel-precise clipping against multiple arbitrary-shaped meshes in a single rendering pass, avoiding expensive multi-pass image-based Constructive Solid Geometry (CSG) approaches [S1]. Unlike sibling methods, VPT performs classification via a parity-swap ray march through the VDS's layered depth layers, enabling efficient implementation in programmable pipeline stages [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D point $P$, VDS parameters $(P_S, M_S, d_S, LDI_S)$, and the current orientation matrix $O$ [S1].
*   **Output:** A boolean parity $p_T \in \{0, 1\}$, where 1 indicates the point is inside the volume and 0 indicates it is outside [S1].

**Data Structures:**
*   **VDS:** Defined by $(P_S, M_S, LDI_S, d_S)$ [S1].
    *   $P_S \in \mathbb{R}^3$: World position of the sprite [S1].
    *   $M_S$: Linear transformation matrix for rotation and scaling [S1].
    *   $d_S \in \mathbb{N} \setminus \{0, 1\}$: Depth complexity, representing the number of unique depth layers [S1].
    *   $LDI_S$: A 3D texture storing depth values [S1]. For a 2D point $(s,t)$, the depth value $d_i$ for layer $i$ ($0 \le i < d_S$) is obtained by sampling at $(s, t, \frac{1}{d_S} \cdot i)$ [S1].

**Numbered Steps:**
1. Transform the input point $P$ into the VDS's LDI texture space to obtain $T = (T_s, T_t, T_r)$ [S1].
2. Initialize parity $p_T$ using `initParity` (true corresponds to outside) [S1].
3. Calculate `offset = 1.0 / depth` and iterate $i$ from 0 to `depth - 1` [S1].
4. Sample the 3D texture at $(T_s, T_t, \text{offset} \cdot i)$ and compare the result with $T_r$ [S1].
5. Swap parity if $T_r$ is less than the sampled depth, then return the final parity [S1].

**Formulas:**
*   **Transformation:** $T = M_S \cdot O^{-1} \cdot (P - P_S)$ [S1]. $P - P_S$ translates the point to LDI space, $O^{-1}$ adjusts for orientation, and $M_S$ applies the model matrix [S1].
*   **Classification:** $VPT(T, VDS^S) = p_T = 1$ if $\exists d_i \in LDI_S : d_i \le T_r \le d_{i+1}$, else 0 [S1]. The source text defines the condition as $d_i \le T_r \le d_{i+1}$, but the provided implementation uses $T_r < d_i$ to trigger the parity swap [S1].

**Parameters:**
*   **Shader Model:** Requires Shader Model 3.0 compliant hardware to support dynamic flow control in the loop [S1].
*   **Initial Parity:** `initParity = true` corresponds to outside [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** The method excludes coordinates lying exactly on the shape border for precision reasons [S1].
*   **Depth Linearization:** Depth values in the LDI may require linearization using an inverse W-buffer [S1].
*   **Resolution Limits:** Complex non-convex solids may fail at low resolutions ($128^2$ pixels) [S1]. A texture size of $1024^2$ pixels yields high quality, with larger resolutions providing no significant improvement [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def volumetricParityTest(T, LDI, depth, initParity):
    """
    Classifies point T in LDI-space against the VDS stored in LDI.
    
    Args:
        T (vec4): Coordinate in LDI-space. T.r is the depth component.
        LDI (3D array): The 3D texture representing the Layered Depth Image.
        depth (int): The depth complexity d_S of the VDS.
        initParity (bool): Initial parity (true = outside).
        
    Returns:
        bool: True if inside, False if outside.
    """
    parity = initParity
    offset = 1.0 / depth
    for i in range(depth):
        coord = (T.s, T.t, offset * i)
        sampled_depth = LDI[coord]
        if T.r < sampled_depth:
            parity = not parity
    return parity
```

## Operating characteristics
*   **Time Complexity:** The test executes in less than 20 assembler instructions per loop iteration [S1]. Performance scales linearly with depth complexity $d_S$ and the number of VDS samples [S1].
*   **Memory Complexity:** The primary drawback is the high space complexity of the LDI 3D texture [S1].
*   **Performance:** On a GeForce 8800 GTS, the method achieves interactive frame rates [S1]. Rendering a House model with 10 samples drops from 74.4 FPS to 73.2 FPS, while a Crank model with 80 samples drops from 8.6 FPS to 7.5 FPS [S1].
*   **Pre-processing:** VDS creation requires up to two seconds per shape, depending on depth complexity and texture dimensions [S1].
*   **Strengths:** Enables pixel-precise clipping against multiple arbitrary-shaped meshes in a single rendering pass, unlike image-based CSG which requires multiple passes per frame [S1].
*   **Limitations:** High memory usage for the LDI; potential failure for complex non-convex solids at low resolutions [S1].

## Background
The Volumetric Parity Test was introduced by Matthias Trapp and Jürgen Döllner in 2008 [S1]. It was developed to address the need for fast, real-time volumetric tests in computer graphics and visualization, such as rendering 3D volumetric lenses and collision detection [S1]. Prior to this work, such functionality relied on expensive image-based multi-pass rendering algorithms or lacked support for multiple arbitrary-shaped meshes [S1]. The method is implemented within the Virtual Rendering System (VRS) [S1].

## Sources
[S1] Real-Time Volumetric Tests Using Layered Depth Images, https://doi.org/10.2312/egs.20081019, fetched 2026-10-26
