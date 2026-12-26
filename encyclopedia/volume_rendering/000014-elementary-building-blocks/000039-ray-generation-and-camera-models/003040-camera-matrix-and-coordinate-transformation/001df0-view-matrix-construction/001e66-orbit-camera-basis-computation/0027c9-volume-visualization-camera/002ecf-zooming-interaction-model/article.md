# Zooming Interaction Model

Also called: Shift of center of the object, Shift of the center of the object, Zooming Interaction Transform

## Overview
The Zooming Interaction Model is a camera transformation technique used in volume visualization to emphasize user attention on specific parts of the object near the initial button click during a zooming operation [S1, unofficial]. It solves the problem of losing context or focus when zooming in by dynamically shifting the center of the object relative to the view [S2, unofficial]. Unlike standard zooming which typically scales uniformly around the view center or camera position, this model adjusts the model-view matrix based on the interaction point [S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** The original model-view matrix ($MV$), the magnification factor ($R$), the position of the initial user interaction ($\vec{P}_{interaction}$), and the center of the rendering area ($\vec{P}_{center}$) [S1, unofficial].
*   **Output:** The modified model-view matrix ($MV'$) [S2, unofficial].

**Data Structures:**
*   $MV$: A 4x4 transformation matrix representing the current model-view transformation [S3, unofficial].
*   $MV'$: A 4x4 transformation matrix representing the updated model-view transformation [S1, unofficial].
*   $\vec{P}_{interaction}$: A 2D vector representing the coordinates of the initial user interaction [S2, unofficial].
*   $\vec{P}_{center}$: A 2D vector representing the center of the rendering area [S3, unofficial].
*   $R$: A scalar value representing the magnification factor [S1, unofficial].

**Numbered Steps:**
1.  Capture the initial user interaction point $\vec{P}_{interaction}$ when the zooming action begins [S2, unofficial].
2.  Determine the center of the rendering area $\vec{P}_{center}$ [S3, unofficial].
3.  Calculate the translation vector $\vec{v} = -R \cdot (\vec{P}_{interaction} - \vec{P}_{center})$ [S1, unofficial].
4.  Construct the translation matrix $\text{Translate}(\vec{v})$ [S2, unofficial].
5.  Compute the new model-view matrix $MV'$ by multiplying the translation matrix with the original model-view matrix $MV$ [S3, unofficial].

**Formulas:**
The modified model-view matrix is computed by pre-multiplying the original model-view matrix with a translation matrix [S1, unofficial]:
$$MV' = \text{Translate}(-R \cdot (\vec{P}_{interaction} - \vec{P}_{center})) \cdot MV$$
Where $\text{Translate}(\vec{v})$ is a transformation matrix that shifts an object by the specified vector $\vec{v}$ [S2, unofficial].

**Parameters:**
*   $R$: Magnification factor [S3, unofficial].
*   $\vec{P}_{interaction}$: Position of the initial user interaction [S1, unofficial].
*   $\vec{P}_{center}$: Center of the rendering area [S2, unofficial].

**Edge Cases and Pitfalls:**
Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_zooming_interaction_matrix(MV, R, P_interaction, P_center):
    """
    Computes the modified model-view matrix for the Zooming Interaction Model.
    Args:
        MV (list of lists): 4x4 original model-view matrix.
        R (float): Magnification factor.
        P_interaction (tuple): (x, y) position of initial user interaction.
        P_center (tuple): (x, y) center of rendering area.
    Returns:
        list of lists: 4x4 modified model-view matrix MV'.
    """
    # Calculate translation vector: v = -R * (P_interaction - P_center)
    dx = P_interaction[0] - P_center[0]
    dy = P_interaction[1] - P_center[1]
    tx = -R * dx
    ty = -R * dy
    tz = 0.0  # [G] Assuming 2D screen coordinates mapped to 3D translation

    # Construct 4x4 translation matrix T
    T = [
        [1.0, 0.0, 0.0, tx],
        [0.0, 1.0, 0.0, ty],
        [0.0, 0.0, 1.0, tz],
        [0.0, 0.0, 0.0, 1.0]
    ]

    # Multiply T * MV (standard matrix multiplication)
    MV_prime = [[0.0] * 4 for _ in range(4)]
    for i in range(4):
        for j in range(4):
            for k in range(4):
                MV_prime[i][j] += T[i][k] * MV[k][j]

    return MV_prime
```

## Operating characteristics
Not given in the sources.

## Background
The method is part of a framework for dynamic focus and context in volume rendering [S1, unofficial]. It is used in conjunction with other interaction types such as panning and rotation, which are based on a trackball metaphor [S2, unofficial]. The transformation allows emphasizing the user's attention on the focus parts of the object [S3, unofficial].

## Sources
[S1] Dynamic Focus + Context for Volume Rendering, https://doi.org/10.2312/pe/vmv/vmv10/331-338, fetched 2026-10-26 (unofficial)
[S2] (PDF) Dynamic Focus+Context for Volume Rendering - ResearchGate, https://www.researchgate.net/publication/220839241_Dynamic_FocusContext_for_Volume_Rendering, fetched 2026-10-27 (unofficial)
[S3] PDF Dynamic Focus+Contextfor Volume Rendering - GitHub Pages, https://sbruckner.github.io/assets/pdf/Sikachev-2010-DFC.pdf, fetched 2026-10-27 (unofficial)
