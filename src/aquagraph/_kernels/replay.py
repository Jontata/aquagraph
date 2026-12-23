"""WaterSimulation's fill/spill/merge and capture on flat arrays, operation for operation, so every float matches.

Node arrays are indexed by node ID; entry 0 stands for the outside. Leaves are nodes 1 to leaf_count. Elements of leaf
L are element_offsets[L] to element_offsets[L + 1] - 1; an element passes what it does not keep to its destination
(-1: the leaf's pond), and spill_entry[node] is the first element a node's spill passes (-1: none).
"""

import numpy as np

from . import kernel

OUTSIDE_NODE = 0
REPLAY_OK = 0
NO_ACTIVE_DEPRESSION = 1
SPILL_INTO_ITSELF = 2
VOLUME_OFF_CURVE = 3
DEPTH_OVERFLOW = 4


@kernel
def replay(
    parent, children, capacity, minimum, spill_target, spill_entry, element_offsets, destination,
    leaf_volume, element_volume, remaining, incremental, active, spill,
    transfer_offsets, transfer_targets, storage_remaining, transfer_remaining,
):
    """Route one batch as WaterSimulation.add_water does; returns (outflow, captured volume, status).

    Per leaf in ascending ID, its elements pass element_volume on in element order, then leaf_volume plus what
    reached the pond fills, merges and spills. remaining (element capacity left), incremental, active and spill
    are the state, updated in place; spill accumulates the transfer across each node's spill connection.
    """
    outflow = 0.0
    captured = 0.0
    stored = 0.0
    for leaf in range(1, leaf_volume.size):
        amount = leaf_volume[leaf]
        for element in range(element_offsets[leaf], element_offsets[leaf + 1]):
            if element_volume[element] > 0:
                passed, captured = _pass_elements(element, element_volume[element], destination, remaining, captured)
                amount += passed
        pending = [(leaf, amount)]
        while pending:
            position, amount = pending.pop()
            while amount > 0:
                if transfer_remaining.size:
                    amount, drained = _redirect(
                        position, amount, transfer_offsets, transfer_targets, transfer_remaining, pending,
                    )
                    outflow += drained
                if storage_remaining.size:
                    kept = min(amount, storage_remaining[position])
                    storage_remaining[position] -= kept
                    stored += kept
                    amount -= kept
                if amount == 0:
                    break
                node = _active_depression(position, parent, active)
                if node == OUTSIDE_NODE:
                    return outflow, captured, stored, NO_ACTIVE_DEPRESSION
                available = capacity[node] - minimum[node] - incremental[node]
                if amount >= available:
                    incremental[node] = capacity[node] - minimum[node]
                    amount -= available
                else:
                    incremental[node] += amount
                    amount = 0.0
                merged = _merge_ready_parents(node, parent, children, capacity, minimum, incremental, active)
                if amount == 0:
                    break
                if merged != node:
                    continue
                spill[node] += amount
                target = spill_target[node]
                if target == OUTSIDE_NODE:
                    outflow += amount
                    break
                if _active_depression(target, parent, active) == node:
                    return outflow, captured, stored, SPILL_INTO_ITSELF
                amount, captured = _pass_elements(spill_entry[node], amount, destination, remaining, captured)
                position = target
    return outflow, captured, stored, REPLAY_OK


@kernel
def _redirect(leaf, amount, offsets, targets, remaining, pending):
    first, last = offsets[leaf], offsets[leaf + 1]
    total = 0.0
    final = -1
    for edge in range(first, last):
        total += remaining[edge]
        if remaining[edge] > 0:
            final = edge
    redirected = min(amount, total)
    if redirected == 0:
        return amount, 0.0
    left, outflow = redirected, 0.0
    for edge in range(first, last):
        capacity = remaining[edge]
        share = left if edge == final else redirected * (capacity / total)
        moved = min(capacity, left, share)
        remaining[edge] -= moved
        left -= moved
        target = targets[edge]
        if moved > 0:
            if target == OUTSIDE_NODE:
                outflow += moved
            else:
                pending.append((target, moved))
    return amount - (redirected - left), outflow


@kernel
def _pass_elements(element, amount, destination, remaining, captured):
    """(water left for the pond, captured) after each element of the chain from `element` keeps what fits."""
    while element >= 0 and amount > 0:
        taken = min(amount, remaining[element])
        remaining[element] -= taken
        captured += taken
        amount -= taken
        element = destination[element]
    return amount, captured


@kernel
def pond_levels(
    leaves, parent, capacity, minimum, curve_offsets, curve_volume, curve_level, incremental, active, levels,
):
    """levels[i] = the pond level of the active depression holding leaves[i]; returns a status."""
    for index in range(leaves.size):
        node = _active_depression(leaves[index], parent, active)
        if node == OUTSIDE_NODE:
            return NO_ACTIVE_DEPRESSION
        # Re-adding the minimum to (capacity - minimum) can overshoot by an ULP.
        if incremental[node] == capacity[node] - minimum[node]:
            volume = capacity[node]
        else:
            volume = minimum[node] + incremental[node]
        start, stop = curve_offsets[node - 1], curve_offsets[node]
        if not (curve_volume[start] <= volume <= curve_volume[stop - 1]):
            return VOLUME_OFF_CURVE
        levels[index] = np.interp(volume, curve_volume[start:stop], curve_level[start:stop])
    return REPLAY_OK


@kernel
def observation_depths(
    observed_leaves, point_slots, point_indices, ground_m, parent, capacity, minimum, curve_offsets,
    curve_volume, curve_level, incremental, active, levels, depths,
):
    """Float64 depth at each floodable point, rounded once into its original output position; returns a status.

    levels receives each observed leaf's pond level; point_slots indexes observed_leaves.
    Output entries for permanently dry points remain zero.
    """
    status = pond_levels(
        observed_leaves, parent, capacity, minimum, curve_offsets, curve_volume, curve_level, incremental, active,
        levels,
    )
    if status != REPLAY_OK:
        return status
    for point in range(point_slots.size):
        depth = max(levels[point_slots[point]] - np.float64(ground_m[point]), 0.0)
        depths[point_indices[point]] = depth
        if np.isinf(depths[point_indices[point]]):
            return DEPTH_OVERFLOW
    return REPLAY_OK


@kernel
def _active_depression(leaf, parent, active):
    node = leaf
    while not active[node]:
        node = parent[node]
        if node == OUTSIDE_NODE:
            return OUTSIDE_NODE
    return node


@kernel
def _is_full(node, capacity, minimum, incremental, active):
    return active[node] and capacity[node] - minimum[node] - incremental[node] == 0


@kernel
def _merge_ready_parents(node, parent, children, capacity, minimum, incremental, active):
    """Activate parents whose two children are full, from node upwards; returns the topmost active node."""
    while parent[node] != OUTSIDE_NODE:
        up = parent[node]
        first, second = children[up, 0], children[up, 1]
        if not (
            _is_full(first, capacity, minimum, incremental, active)
            and _is_full(second, capacity, minimum, incremental, active)
        ):
            return node
        active[first] = active[second] = False
        active[up] = True
        node = up
    return node
