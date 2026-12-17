"""Stable argsort of floats by radix sort on their bits, several times faster than a comparison sort."""

import numpy as np

from . import kernel

DIGIT_BITS = 11
DIGIT_COUNT = 1 << DIGIT_BITS
PASSES = (64 + DIGIT_BITS - 1) // DIGIT_BITS
DIGIT_MASK = np.uint64(DIGIT_COUNT - 1)
SIGN_BIT = np.uint64(1 << 63)


@kernel
def stable_argsort(values):
    """np.argsort(values, kind="stable") for values without NaN."""
    keys = np.empty(values.size, np.uint64)
    for index in range(values.size):
        keys[index] = _sortable_key(values[index])
    counts = np.zeros((PASSES, DIGIT_COUNT), np.int64)
    for key in keys:
        for radix_pass in range(PASSES):
            counts[radix_pass, _digit(key, radix_pass)] += 1
    order = np.arange(values.size)
    spare_keys, spare_order = np.empty_like(keys), np.empty_like(order)
    for radix_pass in range(PASSES):
        if counts[radix_pass].max() == keys.size:
            continue
        starts = np.cumsum(counts[radix_pass]) - counts[radix_pass]
        for index in range(keys.size):
            digit = _digit(keys[index], radix_pass)
            spare_keys[starts[digit]], spare_order[starts[digit]] = keys[index], order[index]
            starts[digit] += 1
        keys, spare_keys = spare_keys, keys
        order, spare_order = spare_order, order
    return order


@kernel
def _sortable_key(value):
    """Unsigned integer in the order of the float; -0.0 and 0.0 share a key."""
    bits = np.float64(value + 0.0).view(np.uint64)
    return ~bits if bits & SIGN_BIT else bits | SIGN_BIT


@kernel
def _digit(key, radix_pass):
    return (key >> np.uint64(radix_pass * DIGIT_BITS)) & DIGIT_MASK
