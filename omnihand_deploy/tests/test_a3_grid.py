"""Golden grids from a3_rubik.cube.facelets(logical_cubies(SCRAMBLE + move))."""

import unittest

from omnihand_deploy.a3_grid import quarter_grid


# SCRAMBLE = R U F' L2 D B R' U2 F D'. Mixed strips expose index reversals.
GRID = "DRDRUDRLBRLLRRFURRFBUFFUBDLUFFBDFBDFLBUULURULBDFLBLDBD"
EXPECTED = {
    "U+": "RRDLURBDDBDFRRFURRRLLFFUBDLUFFBDFBDFFBUULURULLBULBLDBD",
    "U-": "DDBRULDRRFBURRFURRLBUFFUBDLUFFBDFBDFBDFULURULRLLLBLDBD",
    "R+": "DRURUURLLURRRRLRFLFBFFFFBDFUFDBDLBDBLBUULURULBDFDBLDBD",
    "R-": "DRDRULRLBLFRLRRRRUFBDFFDBDBUFUBDUBDLLBUULURULFDFFBLFBD",
    "F+": "DRDRUDLUURLLLRFBRRBFFDFBLUUURRBDFBDFLBUULFRUFBDFLBLDBD",
    "F-": "DRDRUDRRUFLLFRFURRUULBFDFFBUULBDFBDFLBBULLRURBDFLBLDBD",
    "D+": "DRDRUDRLBRLLRRFBDLFBUFFURULBBUDDFFFFLBUULUDBDBDFLBLURR",
    "D-": "DRDRUDRLBRLLRRFDBDFBUFFUURRFFFFDDUBBLBUULUBDLBDFLBLRUL",
    "L+": "DRDLUDFLBRLLRRFURRDBURFURDLFFFFDFBDFRULULBLUUBDBLBBDBU",
    "L-": "FRDFUDBLBRLLRRFURRUBUBFUBDLDFFLDFFDFUULBLULURBDRLBRDBD",
    "B+": "LFRRUDRLBRLFRRDURBFBUFFUBDLUFFBDFLURDBURLUDULDLBBBDDLF",
    "B-": "RULRUDRLBRLDRRRURDFBUFFUBDLUFFBDFRFLBBUDLUFULFLDDBBBLD",
}


class QuarterGridTests(unittest.TestCase):
    def test_training_grids(self):
        for move, expected in EXPECTED.items():
            with self.subTest(move=move):
                self.assertEqual(quarter_grid(GRID, *move), expected)

    def test_inverse_and_four_turns(self):
        for face in "URFDLB":
            with self.subTest(face=face):
                grid = quarter_grid(GRID, face, "+")
                self.assertEqual(quarter_grid(grid, face, "-"), GRID)
                for _ in range(3):
                    grid = quarter_grid(grid, face, "+")
                self.assertEqual(grid, GRID)

    def test_invalid_grid_or_move(self):
        for grid in (None, GRID[:-1], "?" + GRID[1:], "U" * 54):
            with self.subTest(grid=grid), self.assertRaises(ValueError):
                quarter_grid(grid, "U", "+")
        for face, sign in (("", "+"), ("UR", "-"), ("X", "+"), ("F", "2"), ("U", None)):
            with self.subTest(face=face, sign=sign), self.assertRaises(ValueError):
                quarter_grid(GRID, face, sign)
