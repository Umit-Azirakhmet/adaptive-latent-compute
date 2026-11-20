import numpy as np
import pytest

from alc.checker.sokoban_solver import SokobanSolver, SokobanState, solver_for_env, state_from_arrays

# Hand-built room: player, box and target on one corridor row; a free row below.
ROOM = [
    "#######",
    "#P_X_O#",
    "#_____#",
    "#######",
]


def _parse(rows):
    fixed = np.zeros((len(rows), len(rows[0])), dtype=int)
    state = np.zeros_like(fixed)
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            fixed[r, c] = {"#": 0, "O": 2}.get(ch, 1)
            state[r, c] = {"#": 0, "O": 2, "X": 4, "P": 5, "_": 1}[ch]
    return fixed, state


@pytest.fixture()
def room():
    fixed, state = _parse(ROOM)
    return SokobanSolver(fixed, num_boxes=1), state_from_arrays(fixed, state)


def test_distance_and_optimal_moves(room):
    solver, s = room
    assert solver.distance(s) == 3          # Right (walk), Right (push), Right (push onto O)
    assert solver.optimal_actions(s) == [4]
    assert solver.solve(s) == [4, 4, 4]
    assert solver.is_correct(s, 4) and not solver.is_correct(s, 2)


def test_push_and_noop(room):
    solver, s = room
    s1, moved, pushed = solver.step(s, 4)
    assert moved and not pushed
    s2, moved, pushed = solver.step(s1, 4)
    assert moved and pushed and (1, 4) in s2.boxes
    s_wall, moved, _ = solver.step(s, 1)    # into the wall: no-op
    assert not moved and s_wall == s


def test_deadlock_and_lenient(room):
    solver, s = room
    s_above = SokobanState(player=(1, 2), boxes=frozenset({(1, 3)}))
    assert solver.distance(s_above) == 2
    # Down from (1,2) just walks; lenient keeps solvable, strict says non-optimal
    assert solver.is_correct(s_above, 2, mode="lenient", remaining_turns=10)
    assert not solver.is_correct(s_above, 2, mode="strict")
    assert not solver.is_correct(s_above, 2, mode="lenient", remaining_turns=2)
    boxed = SokobanState(player=(1, 1), boxes=frozenset({(2, 3)}))  # box on bottom row, against wall
    assert solver.distance(boxed) is None


def test_render_matches_ragen_symbols(room):
    solver, s = room
    assert solver.render(s).splitlines()[1] == "#P_X_O#"


def test_matches_real_env_on_seeds():
    from alc.sokoban.env import LEVELS, make_level_env

    for diff in ("easy", "medium"):
        env = make_level_env(LEVELS[diff])
        for seed in range(5):
            env.reset(seed=seed)
            solver, s = solver_for_env(env)
            path = solver.solve(s)
            info = {}
            for a in path:
                obs, _, _, info = env.step(a)
                s, _, _ = solver.step(s, a)
                assert solver.render(s) == obs
            assert info["success"]
