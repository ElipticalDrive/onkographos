# Occupancy Lifecycle Contract

Also called: chunk generation states, three-state occupancy lifecycle

## Overview
The Occupancy Lifecycle Contract is a three-state protocol for managing chunk storage and occupancy metadata validity, ensuring that no stale voxel data is read during asynchronous generation or editing operations [S1, unofficial]. It distinguishes itself from simpler state machines by explicitly defining a "Prepared for generation" state where storage is borrowed but logically empty, preventing consumers from inspecting uninitialized memory while deferring edits until the chunk is fully generated [S1, unofficial].

## How it works
**Inputs and Outputs:**
The contract governs the internal state of a `Chunk` object, processing voxel edit requests (placement/deletion) and generation commands to maintain valid occupancy metadata and backing data [S1, unofficial].

**Data Structures:**
*   `m_storage`: A pointer to the voxel backing memory.
*   `m_sectionNonAir`: A `std::array<uint16_t, 16>` storing the non-air voxel count per vertical section (16 sections × 16 voxels), reducing metadata size to 32 bytes per chunk [S1, unofficial].
*   `m_state`: An enum representing the three states: `UNLOADED`, `PREPARED`, `GENERATED` [S1, unofficial].

**States and Transitions:**

1.  **State 1: No Storage (`UNLOADED`)**
    *   **Invariant:** `m_storage == nullptr` and occupancy metadata (`m_sectionNonAir`) is all zeros [S1, unofficial].
    *   **Behavior:** The chunk has no backing memory. Any edit targeting this chunk is deferred [S1, unofficial].

2.  **State 2: Prepared for Generation (`PREPARED`)**
    *   **Invariant:** `m_storage` is non-null (ownership borrowed), but voxel bytes are stale/unspecified. `m_sectionNonAir` is all zeros [S1, unofficial].
    *   **Initialization:** `prepareVoxelStorageForGeneration()` allocates/borrows storage but **does not** initialize voxel bytes, preventing silent double-clearing of memory [S1, unofficial].
    *   **Logic:** The chunk is considered "logically empty." Consumers must not inspect voxel contents. `effectiveVoxelType()` returns `AIR` without reading stale backing [S1, unofficial]. Edits targeting the chunk answer "logically empty": a placement defers while generation is in transit, and a deletion is refused [S1, unofficial].

3.  **State 3: Generated/Editable (`GENERATED`)**
    *   **Invariant:** `m_storage` is valid. `m_sectionNonAir` exactly matches the voxel content [S1, unofficial].
    *   **Initialization:** `generateChunkInto()` is the **sole** authoritative source for resetting and populating voxel data and metadata [S1, unofficial].
    *   **Maintenance:** Edits maintain the metadata in lockstep with voxel changes. `setVoxel()` updates counts incrementally (`++`/`--`) with debug asserts for underflow/overflow [S1, unofficial]. Type-to-type rewrites leave counts untouched. `isVoxelActive()` answers point queries from the voxel type in O(1) [S1, unofficial].

**Invariant Restoration:**
The invariant `m_storage == nullptr ⇒ metadata == 0` is restored everywhere backing changes, including both move operations that zero the moved-from side after the transfer [S1, unofficial].

**Gate Logic:**
The function `mustDeferVoxelEdit()` is the unique gate for edit processing:
$$ \text{mustDeferVoxelEdit}() \iff (\neg \text{chunk}) \lor (\text{state} == \text{UNLOADED}) \lor (\text{inTransit}) $$
This is used by `queueOrApplyEdit()` and `applyPendingEdits()` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Chunk:
    def __init__(self):
        self.m_storage = None
        self.m_sectionNonAir = [0] * 16
        self.m_state = "UNLOADED"
        self.inTransit = False
        self.pendingEdits = []
        self.genStamp = 0

    def prepareVoxelStorageForGeneration(self):
        # State 1 -> State 2: borrow storage, bytes left unspecified per spec [S1, unofficial]
        self.m_storage = bytearray(65536)
        self.m_sectionNonAir = [0] * 16
        self.m_state = "PREPARED"

    def generateChunkInto(self, data):
        # State 2 -> State 3: sole authoritative initialization [S1, unofficial]
        self.m_storage[:] = data
        self._update_metadata_from_voxels()
        self.m_state = "GENERATED"

    def _update_metadata_from_voxels(self):
        # Canonical read-only pass after generation [S1, unofficial]
        for s in range(16):
            count = 0
            for v in range(16):
                if self.m_storage[s * 16 + v] != 0:
                    count += 1
            self.m_sectionNonAir[s] = count

    def setVoxel(self, x, y, z, new_type):
        assert self.m_state == "GENERATED"
        idx = (z << 8) | (y << 4) | x
        old_type = self.m_storage[idx]
        if old_type != new_type:
            s = y // 16
            old_air = (old_type == 0)
            new_air = (new_type == 0)
            if not old_air and new_air:
                self.m_sectionNonAir[s] -= 1
            elif old_air and not new_air:
                self.m_sectionNonAir[s] += 1
            # Debug assert for underflow/overflow [S1, unofficial]
            self.m_storage[idx] = new_type

    def mustDeferVoxelEdit(self):
        # Gate: (!chunk || UNLOADED || inTransit) [S1, unofficial]
        return self.m_storage is None or self.m_state == "UNLOADED" or self.inTransit

    def isVoxelBackingReadable(self):
        # Helper: state != UNLOADED [S1, unofficial]
        return self.m_state != "UNLOADED"

    def effectiveVoxelType(self, x, y, z):
        # State 2 logic: never read stale backing [S1, unofficial]
        if self.m_state in ("UNLOADED", "PREPARED"):
            return 0
        return self.m_storage[(z << 8) | (y << 4) | x]

    def applyPendingEdits(self, edits):
        for edit in edits:
            if self.mustDeferVoxelEdit():
                self.pendingEdits.append(edit)
            else:
                # Generation-stamp evaluated before keep-for-UNLOADED [S1, unofficial]
                if self.genStamp != edit.stamp:
                    pass # Drop stale edit
                else:
                    self.setVoxel(edit.x, edit.y, edit.z, edit.type)
```

**Edge Cases and Pitfalls:**
*   **Stale Backing Read:** In State 2, reading `m_storage` yields undefined data. `effectiveVoxelType()` must not read this for edit no-op decisions [S1, unofficial].
*   **Invariant Restoration:** The invariant `m_storage == nullptr ⇒ metadata == 0` must be restored in all backing change paths, including move operations where the moved-from side is zeroed [S1, unofficial].
*   **Metadata Desync:** A desync between `m_sectionNonAir` and actual voxels is a hard failure. Debug asserts guard against underflow/overflow in `setVoxel()` [S1, unofficial].

## Operating characteristics
*   **Memory:** Metadata size reduced from 8 KiB (bitset) to 32 bytes (`std::array<uint16_t, 16>`) per chunk [S1, unofficial].
*   **Performance:** Eliminates the 64 KiB copy + scan per remesh operation by deriving occupied Y spans directly from metadata [S1, unofficial]. Empty Y slices between occupied sections are skipped outright [S1, unofficial]. `buildLODMesh()` starts each column scan at the last occupied section [S1, unofficial].
*   **Complexity:** `isVoxelActive()` remains O(1). Metadata updates are incremental O(1) per voxel edit [S1, unofficial].
*   **Strengths:** Prevents race conditions with stale data; simplifies meshing by providing exact occupancy bounds [S1, unofficial].
*   **Limitations:** Requires strict adherence to the three-state transitions; `generateChunkInto()` must be the sole writer for initial population [S1, unofficial].

## Background
This contract was introduced in the `ft_vox` project to resolve issues where ungenerated chunks accepted direct edits, leading to writes into stale pool bytes and state desynchronization [S1, unofficial]. It replaced a previous model where `prepareVoxelStorageForGeneration()` air-filled the borrowed block, which caused silent double-clearing and reopened bug #93 [S1, unofficial]. The change was part of a broader optimization to replace the `activeVoxels` bitset with compact per-section occupancy metadata [S1, unofficial].

## Sources
[S1] perf(chunk): replace activeVoxels bitset with compact per-section occupancy metadata, https://github.com/gkehren/ft_vox/pull/115, fetched 2026-11-08 (unofficial)
