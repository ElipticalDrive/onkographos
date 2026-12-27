# Part-based Occupancy Network

Also called: HALO-VAE, NASA

## Overview
Part-based Occupancy Networks represent 3D shapes, particularly articulated human bodies, by decomposing them into multiple bone-hinged parts, each governed by a local occupancy field [S1]. Unlike monolithic implicit fields, this method learns rigid bone transformations and local non-rigid deformations separately [S1]. It distinguishes itself from dynamic extensions like [O-Flow](23771-o-flow.md) by maintaining a static canonical representation per part rather than learning continuous deformation gradients over time [S1].

## How it works
The method constructs a composite occupancy field by combining outputs from individual part-based networks [S1]. It handles both static articulated bodies and interacting objects [S1].

**Inputs and Outputs:**
*   **Inputs:** Posture parameters (e.g., skeletal pose), bone latent codes, and 3D query points [S1]. For hand-object interaction variants, inputs also include point cloud representations of the hand and object models [S1].
*   **Outputs:** A scalar occupancy value indicating whether a query point is inside or outside the shape, derived from the maximum of per-bone predictions [S1].

**Data Structures:**
*   **Bone Codes:** A latent vector associated with each bone part, learned during training [S1].
*   **Rigid Network:** A neural network that takes posture parameters and bone codes to predict rigid transformations for each bone [S1].
*   **Non-Rigid Deformation Network:** A neural network equipped with a learned linear subspace projection operator for each bone [S1].
*   **Occupancy Field:** A function $f_b(\mathbf{p})$ for each bone $b$, mapping a query point to an occupancy value [S1].

**Steps:**
1.  **Canonical Mapping:** Transform posed query points into the canonical space using inverse Linear Blend Skinning (LBS) [S1].
2.  **Rigid Transformation:** For each bone $b$, the rigid network predicts a transformation $T_b$ conditioned on the posture parameters and the bone's latent code [S1]. This adjusts the occupancy value in the canonical space [S1].
3.  **Non-Rigid Deformation:** The posture parameters are projected into a low-dimensional space using a learned linear subspace projection operator specific to bone $b$ [S1]. This subspace vector serves as local deformation information for shape correction [S1].
4.  **Local Occupancy Evaluation:** The deformed canonical point is passed to the bone-specific occupancy network to predict the local occupancy value [S1].
5.  **Global Combination:** The final occupancy value for the query point is determined by applying a maximum operator across all bone occupancy values [S1].

**Formulas:**
$$ O(\mathbf{p}) = \max_{b \in \text{Bones}} o_b $$
where $O(\mathbf{p})$ is the final occupancy for query point $\mathbf{p}$, and $o_b$ is the occupancy predicted by bone $b$'s network [S1].

**Parameters:**
*   **Posture Parameters:** Typically skeletal posture parameters (e.g., SMPL or MANO) [S1].

**Edge Cases and Pitfalls:**
*   **Penetration:** In hand-object scenarios, physical constraints are explicitly introduced to prevent interpenetration between the decoded hand and object [S1].
*   **Boundary Handling:** The maximum operator assumes a union; care must be taken if intersection or subtraction is required [G].

**For Hand-Object Interaction (HALO-VAE variant):**
1.  Encode the hand point cloud and object point cloud into separate latent codes using occupancy network encoders [S1].
2.  Predict the distance from query points to both the hand and the object, plus hand decomposition [S1].
3.  Apply physical constraints to prevent penetration between the decoded hand and object geometries [S1].

## Subtopics

### [O-Flow](23771-o-flow.md)
O-Flow is an implicit neural representation (INR) method for dynamic human modeling that extends the static Occupancy Network (O-Net) to handle time-varying geometry. It solves the problem of animating 3D surfaces continuously without relying on mesh discretizations or pre-defined shape templates. Unlike its parent method, Part-based Occupancy Network, which focuses on rigid and local non-rigid deformations of body parts, O-Flow represents the entire body as a continuous deformation field driven by a learned velocity vector field. It is distinguished from other dynamic INR approaches by its use of an ordinary differential equation (ODE) to map points from material space to deformation space, enabling smooth motion representation. It is chosen when continuous dynamic motion is required, but it struggles with large-scale action changes because the fixed mesh is formed only in the first frame.

## Operating characteristics
*   **Strengths:** Allows for detailed local deformation and rigid articulation separately; handles complex shapes like hands and objects effectively [S1].
*   **Limitations:** Requires careful handling of part boundaries and penetration in interactive scenarios [S1].
*   **When to Use:** Suitable for articulated human bodies and hand-object interactions where part-based deformation is beneficial [S1].
*   **When Not to Use:** Not ideal for non-articulated, monolithic shapes where a single implicit field suffices [G].

## Background
Part-based Occupancy Networks, specifically NASA and HALO-VAE, were developed to address the limitations of monolithic implicit fields in representing articulated human bodies and interacting objects [S1]. NASA treats the human body as an object hinged by multiple bones, learning rigid and non-rigid transformations separately [S1]. HALO-VAE extends this to hand-object grasping, using point cloud encoders and physical constraints [S1]. These methods build on earlier occupancy network approaches like O-Net and O-Flow, which focused on static or dynamic global shapes [S1].

## Sources
[S1] Human 3D Avatar Modeling with Implicit Neural Representation: A Brief Survey, https://doi.org/10.1109/icsps58776.2022.00148, fetched 2026-10-26
