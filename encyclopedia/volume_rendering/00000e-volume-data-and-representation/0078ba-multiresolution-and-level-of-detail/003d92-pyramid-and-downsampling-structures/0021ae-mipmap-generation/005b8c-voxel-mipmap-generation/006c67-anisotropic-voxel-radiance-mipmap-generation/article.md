# Anisotropic Voxel Radiance Mipmap Generation

Also called: Anisotropic Voxel Mipmap Generation

## Overview
Anisotropic Voxel Radiance Mipmap Generation generates a hierarchy of anisotropic mipmaps for a voxel radiance texture using a two-phase compute shader approach: a leaf pass for the base level and an interior pass for subsequent levels [S1, unofficial]. It builds on [Voxel Mipmap Generation](12422-voxel-mipmap-generation.md) by allocating multiple anisotropic mipmap textures and processing them through these two compute shader phases [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** The base voxel radiance texture [S1, unofficial].
*   **Output:** A hierarchy of $s\_AnisotropicMipmapCount$ anisotropic mipmap textures [S1, unofficial].

**Data Structures:**
*   **Voxel Radiance Texture:** 3D texture with base dimension $m\_VoxelDim$ [S1, unofficial].
*   **Mipmap Textures:** 3D textures with internal format `GL_RGBA8`, format `GL_RGBA`, type `GL_FLOAT`, and trilinear filtering [S1, unofficial].
    *   **Leaf Level:** Dimensions $half\_voxel\_dim \times half\_voxel\_dim \times half\_voxel\_dim$, where $half\_voxel\_dim = \lfloor m\_VoxelDim / 2 \rfloor$ [S1, unofficial].
    *   **Interior Levels:** Dimensions halved at each step [S1, unofficial].

**Parameters:**
*   $m\_VoxelDim$: Base dimension of the voxel grid [S1, unofficial].
*   $m\_AnisoMipmapGroupSize$: Compute shader group size for the leaf mipmap pass [S1, unofficial].
*   $m\_BoxMipmapGroupSize$: Compute shader group size for interior mipmap passes [S1, unofficial].
*   $s\_AnisotropicMipmapCount$: Number of anisotropic mipmap textures allocated for the radiance hierarchy [S1, unofficial].

**Steps:**
1.  **Initialization:** Create and link the leaf compute shader program from `anisotropic_mipmap_start_comp.glsl` [S1, unofficial]. Allocate $s\_AnisotropicMipmapCount$ 3D textures for the mipmap hierarchy with dimensions $half\_voxel\_dim \times half\_voxel\_dim \times half\_voxel\_dim$ using `GL_RGBA8` internal format, `GL_RGBA` format, `GL_FLOAT` type, and trilinear filtering [S1, unofficial].
2.  **Leaf Pass:** Bind the voxel radiance texture to texture unit 0 [S1, unofficial]. Bind $s\_AnisotropicMipmapCount$ mipmap textures to image units $1$ through $N$ as `WRITE_ONLY` [S1, unofficial]. Dispatch the leaf compute shader with grid dimensions $\lceil (m\_VoxelDim / 2) / m\_AnisoMipmapGroupSize \rceil$ [S1, unofficial]. Issue a `GL_SHADER_IMAGE_ACCESS_BARRIER_BIT` [S1, unofficial].
3.  **Interior Passes:** Calculate total levels by halving $dim = m\_VoxelDim / 2$ until $dim == 0$, incrementing $level\_count$ at each step [S1, unofficial]. Set $dim = m\_VoxelDim / 4$ [S1, unofficial]. Loop $level$ from $0$ to $level\_count - 2$: bind the current mipmap level as a read-only texture to unit 0 [S1, unofficial]. Bind the next level ($level + 1$) as a write-only image to unit 1 [S1, unofficial]. Set the `ChildMipLevel` uniform to the current $level$ [S1, unofficial]. Dispatch the interior compute shader with grid dimensions $\lceil dim / m\_BoxMipmapGroupSize \rceil$ [S1, unofficial]. Issue a `GL_SHADER_IMAGE_ACCESS_BARRIER_BIT` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Helper definitions representing OpenGL operations
def compile_shader(path):
    """Loads and compiles a compute shader from the given file path."""
    pass

def create_3d_texture(w, h, d, internal_fmt, fmt, dtype, filter_mode):
    """Allocates a 3D texture with the specified dimensions and format."""
    pass

def bind_texture(unit, tex, access="READ_ONLY"):
    """Binds a texture to a texture unit with the specified access mode."""
    pass

def bind_image(unit, tex, access="WRITE_ONLY"):
    """Binds a texture as an image to an image unit with the specified access mode."""
    pass

def dispatch_compute(shader, x, y, z):
    """Dispatches a compute shader with the given thread group dimensions."""
    pass

def gl_memory_barrier(flag):
    """Issues a memory barrier with the specified flag (e.g., GL_SHADER_IMAGE_ACCESS_BARRIER_BIT)."""
    pass

def set_uniform(name, value):
    """Sets a shader uniform variable to the given value."""
    pass

def generate_anisotropic_mipmaps(voxel_radiance_texture, m_VoxelDim, m_AnisoMipmapGroupSize, m_BoxMipmapGroupSize, s_AnisotropicMipmapCount):
    # 1. Initialization
    leaf_shader = compile_shader("anisotropic_mipmap_start_comp.glsl")
    half_voxel_dim = m_VoxelDim // 2
    mipmap_textures = []
    for _ in range(s_AnisotropicMipmapCount):
        tex = create_3d_texture(half_voxel_dim, half_voxel_dim, half_voxel_dim, "GL_RGBA8", "GL_RGBA", "GL_FLOAT", "trilinear")
        mipmap_textures.append(tex)

    # 2. Leaf Pass
    bind_texture(0, voxel_radiance_texture, access="READ_ONLY")
    for i in range(s_AnisotropicMipmapCount):
        bind_image(i + 1, mipmap_textures[i], access="WRITE_ONLY")
    leaf_grid = int((m_VoxelDim / 2) / m_AnisoMipmapGroupSize) + (1 if (m_VoxelDim / 2) % m_AnisoMipmapGroupSize else 0)
    dispatch_compute(leaf_shader, leaf_grid, leaf_grid, leaf_grid)
    gl_memory_barrier("GL_SHADER_IMAGE_ACCESS_BARRIER_BIT")

    # 3. Interior Passes
    dim = m_VoxelDim / 2
    level_count = 0
    while dim > 0:
        level_count += 1
        dim //= 2

    dim = m_VoxelDim / 4
    for level in range(level_count - 1):
        bind_texture(0, mipmap_textures[level], access="READ_ONLY")
        bind_image(1, mipmap_textures[level + 1], access="WRITE_ONLY")
        set_uniform("ChildMipLevel", level)
        grid_dim = int(dim / m_BoxMipmapGroupSize) + (1 if dim % m_BoxMipmapGroupSize else 0)
        dispatch_compute(interior_shader, grid_dim, grid_dim, grid_dim)
        gl_memory_barrier("GL_SHADER_IMAGE_ACCESS_BARRIER_BIT")
        dim //= 2
```

**Edge Cases and Pitfalls:**
Not given in the sources.

## Subtopics

### Anisotropic Mipmap Texture Setup
Initializes the compute shader programs and 3D textures required for anisotropic mipmap generation across six face directions [S1, unofficial]. It involves creating the leaf shader from `anisotropic_mipmap_start_comp.glsl` and allocating 3D textures with dimensions $half\_voxel\_dim \times half\_voxel\_dim \times half\_voxel\_dim$ using `GL_RGBA8` internal format, `GL_RGBA` format, `GL_FLOAT` type, and trilinear filtering [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
This method is implemented in the HarshLight project, an unofficial graphics engine/repository [S1, unofficial]. The specific implementation details are derived from the source code of this project [S1, unofficial].

## Sources
[S1] MangoSister/HarshLight, https://github.com/MangoSister/HarshLight, fetched 2026-10-26 (unofficial)
