import pytest

from alc.interfaces.env import Environment, check_info
from alc.sokoban.env import LEVELS, SokobanTask, UnusableSeed, inspect_seed
from alc.splits import load_splits, nestful_ids, sokoban_seeds


def test_frozen_split_file_consistent_with_levels():
    sp = load_splits()
    for name, lvl in LEVELS.items():
        y = sp["sokoban"]["levels"][name]
        assert (tuple(y["dim_room"]), y["num_boxes"], y["search_depth"], y["max_turns"]) == (
            lvl.dim_room, lvl.num_boxes, lvl.search_depth, lvl.max_turns)
    for d in LEVELS:
        v, t = sokoban_seeds("val", d), sokoban_seeds("test", d)
        assert all(100_000 <= s <= 100_499 for s in v) and all(200_000 <= s <= 200_999 for s in t)
    ids = {sp: set(nestful_ids(sp)) for sp in ("train", "val", "test")}
    assert not (ids["train"] & ids["val"]) and not (ids["train"] & ids["test"]) and not (ids["val"] & ids["test"])


def test_val_seed_usable_and_reproducible():
    seed = sokoban_seeds("val", "easy")[0]
    a, b = inspect_seed(seed, "easy"), inspect_seed(seed, "easy")
    assert a["usable"] and a["obs"] == b["obs"]


def test_sokoban_task_expert_episode_solves():
    env = SokobanTask()
    assert isinstance(env, Environment)
    seed = sokoban_seeds("val", "medium")[0]
    env.reset(seed, "medium")
    ctx = env.context()
    assert ctx.prefill == "<answer>" and ctx.obs_text in ctx.messages[-1]["content"]
    assert "Actions left this episode: 15" in ctx.messages[-1]["content"]
    first = True
    done = False
    while not done:
        a = env.solver.solve(env.state)[0]
        name = {1: "Up", 2: "Down", 3: "Left", 4: "Right"}[a]
        obs, r, done, info = env.step(f"{name}</answer>")
        check_info(info)
        assert info["valid"] and info["correct"]
        if first:
            assert info["turn_type"] == "planning"
            first = False
    assert info["success"] and env.turn == env.optimal_len


def test_invalid_turn_penalty_and_recovery_label():
    env = SokobanTask()
    env.reset(sokoban_seeds("val", "easy")[0], "easy")
    _, r, done, info = env.step("I think we go north</answer>")
    assert r == -1.0 and not info["valid"] and not done
    assert env.current_turn_type() == "recovery"


def test_unusable_seed_rejected():
    env = SokobanTask()
    bad = [s for s in range(100_000, 100_500) if s not in set(sokoban_seeds("val", "medium"))]
    assert bad
    with pytest.raises(UnusableSeed):
        env.reset(bad[0], "medium")
