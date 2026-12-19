"""Predict a quarter turn in the packaged a3_rubik URFDLB facelet convention."""

from operator import itemgetter


_FACES = "URFDLB"
# Each strip moves to the next one on a clockwise turn viewed from outside.
# Digits are zero-based row-major indices on that face. Reversed strips
# preserve sticker orientation across edges in a3_rubik/cube.py.
_STRIPS = {
    "U": ("R012", "F012", "L012", "B012"),
    "R": ("U258", "B630", "D258", "F258"),
    "F": ("U678", "R036", "D210", "L852"),
    "D": ("R678", "B678", "L678", "F678"),
    "L": ("U036", "F036", "D036", "B852"),
    "B": ("U012", "L630", "D876", "R258"),
}


def _permutations():
    turns = {}
    for face, strips in _STRIPS.items():
        offset = 9 * _FACES.index(face)
        corners = tuple(offset + i for i in (0, 2, 8, 6))
        edges = tuple(offset + i for i in (1, 5, 7, 3))
        rows = [tuple(9 * _FACES.index(s[0]) + int(i) for i in s[1:]) for s in strips]
        clockwise = list(range(54))
        inverse = list(range(54))
        for cycle in (corners, edges, *zip(*rows, strict=True)):
            for src, dst in zip(cycle, cycle[1:] + cycle[:1], strict=True):
                clockwise[dst] = src
                inverse[src] = dst
        turns[face, "+"] = itemgetter(*clockwise)
        turns[face, "-"] = itemgetter(*inverse)
    return turns


_TURNS = _permutations()


def quarter_grid(grid: str, face: str, sign: str) -> str:
    """Apply one clockwise (+) or counterclockwise (-) face turn to a grid."""
    if not isinstance(grid, str) or len(grid) != 54 or any(grid.count(c) != 9 for c in _FACES):
        raise ValueError("expected a 54-facelet grid with nine of each URFDLB color")
    if not isinstance(face, str) or not isinstance(sign, str) or (face, sign) not in _TURNS:
        raise ValueError("expected a URFDLB face and a + or - sign")
    return "".join(_TURNS[face, sign](grid))
