"""Expert layout and communication schedule. Maps enumerate logical IDs in physical-slot order."""

from collections import defaultdict

RANKS = 16


def transport_plan(old, new, rank):
    if len(old) % RANKS or len(new) % RANKS or set(old) != set(new):
        raise ValueError("incompatible logical expert sets or rank widths")
    before, after = len(old) // RANKS, len(new) // RANKS
    copies = defaultdict(list)
    for slot, logical in enumerate(old):
        copies[logical].append(slot)
    transfers = [[] for _ in range(RANKS)]
    for target, logical in enumerate(new):
        owner = target // after
        available = copies[logical]
        source = min(
            available,
            key=lambda s: (s // before != owner, s // before // 8 != owner // 8, s),
        )
        transfers[owner].append(source)
    sends = [[s % before for s in chunk if s // before == rank] for chunk in transfers]
    receives = [
        [j for j, s in enumerate(transfers[rank]) if s // before == r]
        for r in range(RANKS)
    ]
    return (
        [i for chunk in sends for i in chunk],
        [i for chunk in receives for i in chunk],
        list(map(len, sends)),
        list(map(len, receives)),
    )


def lookup(placement, count, extras, order=None):
    width = extras * RANKS + 1
    replicas = [[] for _ in range(count)]
    slots = range(len(placement)) if order is None else order
    if order is not None and sorted(order) != list(range(len(placement))):
        raise ValueError("invalid replica routing permutation")
    for slot in slots:
        replicas[placement[slot]].append(slot)
    if any(not locations or len(locations) > width for locations in replicas):
        raise ValueError("incomplete logical-to-physical map")
    # Store the count and the fixed-capacity list together in one captured device tensor.
    return [[len(s), *s, *([-1] * (width - len(s)))] for s in replicas]
