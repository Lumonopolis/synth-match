from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DX7Algorithm:
    """Official Yamaha DX7 6-operator routing topology (1-indexed algorithm & operators)."""

    id: int  # 1..32
    carriers: tuple[int, ...]  # 1..6
    modulators: tuple[tuple[int, int], ...]  # (src_op, dst_op), strictly src > dst
    feedback_src: int  # 1..6
    feedback_dst: int  # 1..6 (same as src for self-feedback; dst > src for Alg 4 & 6 multi-op loops)


DX7_ALGORITHMS: tuple[DX7Algorithm, ...] = (
    DX7Algorithm(1, (1, 3), ((6, 5), (5, 4), (4, 3), (2, 1)), 6, 6),
    DX7Algorithm(2, (1, 3), ((6, 5), (5, 4), (4, 3), (2, 1)), 2, 2),
    DX7Algorithm(3, (1, 4), ((6, 5), (5, 4), (3, 2), (2, 1)), 6, 6),
    DX7Algorithm(4, (1, 4), ((6, 5), (5, 4), (3, 2), (2, 1)), 4, 6),
    DX7Algorithm(5, (1, 3, 5), ((6, 5), (4, 3), (2, 1)), 6, 6),
    DX7Algorithm(6, (1, 3, 5), ((6, 5), (4, 3), (2, 1)), 5, 6),
    DX7Algorithm(7, (1, 3), ((6, 5), (5, 3), (4, 3), (2, 1)), 6, 6),
    DX7Algorithm(8, (1, 3), ((6, 5), (5, 3), (4, 3), (2, 1)), 4, 4),
    DX7Algorithm(9, (1, 3), ((6, 5), (5, 3), (4, 3), (2, 1)), 2, 2),
    DX7Algorithm(10, (1, 4), ((6, 4), (5, 4), (3, 2), (2, 1)), 3, 3),
    DX7Algorithm(11, (1, 4), ((6, 4), (5, 4), (3, 2), (2, 1)), 6, 6),
    DX7Algorithm(12, (1, 3), ((6, 3), (5, 3), (4, 3), (2, 1)), 2, 2),
    DX7Algorithm(13, (1, 3), ((6, 3), (5, 3), (4, 3), (2, 1)), 6, 6),
    DX7Algorithm(14, (1, 3), ((6, 4), (5, 4), (4, 3), (2, 1)), 6, 6),
    DX7Algorithm(15, (1, 3), ((6, 4), (5, 4), (4, 3), (2, 1)), 2, 2),
    DX7Algorithm(16, (1,), ((6, 5), (5, 1), (4, 3), (3, 1), (2, 1)), 6, 6),
    DX7Algorithm(17, (1,), ((6, 5), (5, 1), (4, 3), (3, 1), (2, 1)), 2, 2),
    DX7Algorithm(18, (1,), ((6, 5), (5, 4), (4, 1), (3, 1), (2, 1)), 3, 3),
    DX7Algorithm(19, (1, 4, 5), ((6, 5), (6, 4), (3, 2), (2, 1)), 6, 6),
    DX7Algorithm(20, (1, 2, 4), ((6, 4), (5, 4), (3, 2), (3, 1)), 3, 3),
    DX7Algorithm(21, (1, 2, 4, 5), ((6, 5), (6, 4), (3, 2), (3, 1)), 3, 3),
    DX7Algorithm(22, (1, 3, 4, 5), ((6, 5), (6, 4), (6, 3), (2, 1)), 6, 6),
    DX7Algorithm(23, (1, 2, 4, 5), ((6, 5), (6, 4), (3, 2)), 6, 6),
    DX7Algorithm(24, (1, 2, 3, 4, 5), ((6, 5), (6, 4), (6, 3)), 6, 6),
    DX7Algorithm(25, (1, 2, 3, 4, 5), ((6, 5), (6, 4)), 6, 6),
    DX7Algorithm(26, (1, 2, 4), ((6, 4), (5, 4), (3, 2)), 6, 6),
    DX7Algorithm(27, (1, 2, 4), ((6, 4), (5, 4), (3, 2)), 3, 3),
    DX7Algorithm(28, (1, 3, 6), ((5, 4), (4, 3), (2, 1)), 5, 5),
    DX7Algorithm(29, (1, 2, 3, 5), ((6, 5), (4, 3)), 6, 6),
    DX7Algorithm(30, (1, 2, 3, 6), ((5, 4), (4, 3)), 5, 5),
    DX7Algorithm(31, (1, 2, 3, 4, 5), ((6, 5),), 6, 6),
    DX7Algorithm(32, (1, 2, 3, 4, 5, 6), (), 6, 6),
)


def get_algorithm(algorithm_id: int) -> DX7Algorithm:
    if not 1 <= algorithm_id <= 32:
        raise ValueError(f"DX7 algorithm must be in 1..32, got {algorithm_id}")
    return DX7_ALGORITHMS[algorithm_id - 1]


def modulators_for_operator(alg: DX7Algorithm) -> dict[int, tuple[int, ...]]:
    """Return mapping op (1..6) -> tuple of modulator ops feeding into it."""
    incoming: dict[int, list[int]] = {op: [] for op in range(1, 7)}
    for src, dst in alg.modulators:
        incoming[dst].append(src)
    return {op: tuple(srcs) for op, srcs in incoming.items()}
