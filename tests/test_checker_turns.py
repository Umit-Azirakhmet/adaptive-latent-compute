"""Checker + turn-type labeler on hand-built examples (one per turn type, both envs)."""

import numpy as np
import pytest

from alc.checker.nestful import NestfulChecker, values_match
from alc.checker.sokoban import SokobanChecker, SokobanCheckState
from alc.checker.sokoban_solver import SokobanSolver, SokobanState, state_from_arrays
from alc.nestful.official_eval import NestfulSample
from alc.turns.labeler import PrevTurn, nestful_turn_type, sokoban_turn_type, uses_reference


def _room(rows):
    fixed = np.zeros((len(rows), len(rows[0])), dtype=int)
    st = np.zeros_like(fixed)
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            fixed[r, c] = {"#": 0, "O": 2}.get(ch, 1)
            st[r, c] = {"#": 0, "O": 2, "X": 4, "P": 5, "_": 1}[ch]
    return fixed, st


# box1 at (1,2) one push from target (1,3); box2 at (2,3) two pushes from target (2,5)
ROOM2 = ["#######", "#PXO__#", "#__X_O#", "#_____#", "#######"]
ROOM1 = ["#######", "#P_X_O#", "#_____#", "#######"]


@pytest.fixture()
def two_box():
    f, s = _room(ROOM2)
    return SokobanSolver(f, 2), state_from_arrays(f, s)


@pytest.fixture()
def one_box():
    f, s = _room(ROOM1)
    return SokobanSolver(f, 1), state_from_arrays(f, s)


# ----------------------------------------------------------------- Sokoban
def test_sokoban_planning_first_turn(one_box):
    solver, s = one_box
    assert sokoban_turn_type(solver, s, 0, None) == "planning"


def test_sokoban_planning_after_box_on_target(two_box):
    solver, s = two_box
    s1, _, pushed = solver.step(s, 4)  # push box1 onto its target
    assert pushed and solver.boxes_on_target(s1) == 1 and not solver.is_solved(s1)
    prev = PrevTurn(valid=True, correct=True, boxes_on_target_before=0, boxes_on_target_after=1)
    assert sokoban_turn_type(solver, s1, 1, prev) == "planning"


def test_sokoban_dependency_when_optimal_move_is_push(one_box):
    solver, _ = one_box
    s = SokobanState(player=(1, 2), boxes=frozenset({(1, 3)}))
    assert solver.optimal_actions(s) == [4] and solver.is_push(s, 4)
    prev = PrevTurn(valid=True, correct=True)
    assert sokoban_turn_type(solver, s, 1, prev) == "dependency"


def test_sokoban_routine_when_walking(one_box):
    solver, s = one_box
    assert not any(solver.is_push(s, a) for a in solver.optimal_actions(s))
    assert sokoban_turn_type(solver, s, 3, PrevTurn(valid=True, correct=True)) == "routine"


def test_sokoban_recovery_after_invalid_or_nonoptimal(one_box):
    solver, s = one_box
    assert sokoban_turn_type(solver, s, 2, PrevTurn(valid=False, correct=False)) == "recovery"
    assert sokoban_turn_type(solver, s, 2, PrevTurn(valid=True, correct=False)) == "recovery"
    # recovery wins over planning (priority) even at a box-on-target transition
    assert sokoban_turn_type(solver, s, 2, PrevTurn(True, False, 0, 1)) == "recovery"


def test_sokoban_checker_strict_lenient(one_box):
    solver, s = one_box
    ck = SokobanChecker()
    st = SokobanCheckState(solver, s, remaining_turns=10)
    assert ck.is_correct(st, "Right") and not ck.is_correct(st, "Down")
    assert ck.is_correct(st, "Down", mode="lenient")
    assert not ck.is_correct(SokobanCheckState(solver, s, remaining_turns=3), "Down", mode="lenient")


def test_sokoban_reference_and_perturbed_on_real_instance():
    from alc.splits import sokoban_seeds

    ck = SokobanChecker()
    inst = (sokoban_seeds("val", "medium")[0], "medium")
    ref = ck.reference_path(inst)
    assert ref[0].turn_type == "planning" and ref[0].meta["distance"] == len(ref)
    assert {s.turn_type for s in ref} <= {"planning", "dependency", "routine"}  # no recovery on expert paths
    ps = ck.perturbed_states(inst, n=2, seed=0)
    assert ps
    for p in ps:
        d_after = p.state.solver.distance(p.state.state)
        assert d_after is not None and d_after <= p.state.remaining_turns          # non-deadlocking, fits
        assert d_after >= p.mistake["distance_before"]                              # non-optimal
        assert p.history[-1].meta["mistake"]
    # determinism
    assert [p.mistake for p in ck.perturbed_states(inst, n=2, seed=0)] == [p.mistake for p in ps]


# ----------------------------------------------------------------- NESTful
def _tools():
    out = {"result": {"description": "r", "type": "float"}}
    return [{"name": n, "description": n, "parameters": {"arg_0": {}, "arg_1": {}}, "output_parameters": out}
            for n in ("add", "multiply", "subtract")]


def _sample(gold, answer, sid="hand-1"):
    return NestfulSample(sample_id=sid, query="q", tools=_tools(), gold_output=gold, gold_answer=answer, raw={})


def _call(name, a, b, label):
    return {"name": name, "arguments": {"arg_0": a, "arg_1": b}, "label": label}


DEP = [_call("add", 1, 2, "$var_1"), _call("multiply", "$var_1.result$", 3, "$var_2")]
INDEP = [_call("add", 1, 2, "$var_1"), _call("add", 5, 5, "$var_2")]


def test_nestful_planning_dependency_routine_final_copy():
    ck = NestfulChecker()
    st = ck.initial_state(_sample(DEP, 9))
    assert st.gold.ok and st.turn_type() == "planning"
    ck.apply(st, DEP[0])
    assert st.turn_type() == "dependency"
    # model uses its OWN label: still matches the gold call after resolving references
    my = {"name": "multiply", "arguments": {"arg_0": "$var_1.result$", "arg_1": 3}, "label": "$var_9"}
    assert ck.is_correct(st, my)
    ck.apply(st, my)
    assert st.done_with_calls and st.turn_type() == "routine"        # final answer is a direct copy
    assert ck.is_correct(st, {"final_answer": 9}) and ck.is_correct(st, {"final_answer": 9.0})
    s = ck.apply(st, {"final_answer": 9})
    assert s["success"] and s["done"]


def test_nestful_routine_independent_call():
    ck = NestfulChecker()
    st = ck.initial_state(_sample(INDEP, 10))
    ck.apply(st, INDEP[0])
    assert st.turn_type() == "routine"


def test_nestful_final_not_a_copy_is_dependency():
    assert nestful_turn_type({"final_answer": 42}, 3, PrevTurn(True, True), prior_results=[3, 9]) == "dependency"


def test_nestful_recovery_after_error_or_wrong_output():
    ck = NestfulChecker()
    st = ck.initial_state(_sample(DEP, 9))
    s = ck.apply(st, _call("add", 1, 5, "$var_1"))                   # wrong argument -> wrong output
    assert not s["correct"] and st.matched == 0 and st.turn_type() == "recovery"
    st2 = ck.initial_state(_sample(DEP, 9, sid="hand-2"))
    s2 = ck.apply(st2, _call("add", "$var_7.result$", 2, "$var_1"))  # unresolvable reference -> tool error
    assert s2["feedback"]["status"] == "error" and st2.turn_type() == "recovery"
    st3 = ck.initial_state(_sample(DEP, 9, sid="hand-3"))
    s3 = ck.apply(st3, {"final_answer": 9})                           # premature final -> protocol error
    assert s3["feedback"]["status"] == "protocol_error" and st3.turn_type() == "recovery"


def test_nestful_argument_matching_rules():
    ck = NestfulChecker()
    st = ck.initial_state(_sample(DEP, 9))
    assert ck.is_correct(st, {"name": "add", "arguments": {"arg_1": 2, "arg_0": 1}, "label": "$v"})  # order
    assert ck.is_correct(st, {"name": "add", "arguments": {"arg_0": 1.0, "arg_1": 2}, "label": "$v"})  # numeric
    assert not ck.is_correct(st, {"name": "subtract", "arguments": {"arg_0": 1, "arg_1": 2}, "label": "$v"})
    assert not ck.is_correct(st, {"final_answer": 9})
    assert values_match([1, 2.0], [1, 2.0]) and not values_match([1], [1, 2])
    assert uses_reference({"x": ["$var_1.result$"]}) and not uses_reference({"x": 3})


def test_nestful_reference_path_and_perturbed():
    ck = NestfulChecker()
    smp = _sample(DEP, 9)
    ref = ck.reference_path(smp)
    assert [r.turn_type for r in ref] == ["planning", "dependency", "routine"]
    assert "final_answer" in ref[-1].action
    ps = ck.perturbed_states(smp, n=2, seed=1)
    assert ps
    for p in ps:
        assert p.state.turn_type() == "recovery"
        assert p.mistake["feedback"]["status"] in ("ok", "error")
        assert not ck.is_correct(ref[p.mistake["at_turn"]].state, p.mistake["call"])


def test_nestful_env_expert_episode_on_real_val_instance():
    from alc.interfaces.env import Environment, check_info
    from alc.nestful.env import NestfulInteractiveTask
    from alc.splits import nestful_ids
    import json

    env = NestfulInteractiveTask()
    assert isinstance(env, Environment)
    sid = nestful_ids("val", "2")[0]
    env.reset(sid)
    assert env.max_turns == 5 and env.difficulty == "2"
    done = False
    while not done:
        act = env.state.expected_action()
        _, r, done, info = env.step(json.dumps(act))
        check_info(info)
        assert info["valid"] and info["correct"]
    assert info["success"] and r == 1.0


def test_answers_match_scientific_notation_exact():
    from alc.nestful.interactive import answers_match

    x = 3.599712023038157e-06
    assert answers_match(x, x)
    assert answers_match(0.333, 0.33) and not answers_match(0.4, 0.33)


def test_answers_match_numpy():
    import numpy as np
    from alc.nestful.interactive import answers_match

    assert answers_match(np.array([1, 2]), [1, 2]) and not answers_match(np.array([1, 2]), [1, 3])
    assert answers_match(np.float64(0.5), 0.5) and answers_match(np.int64(3), 3)
    assert answers_match(np.array([[1, 2]]), np.array([[1, 2]]))
