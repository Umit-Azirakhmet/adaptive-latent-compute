"""Batched planner + executor + validator episodes with per-role-turn depth and a shared budget (RQ4 spec §2, §4).

Turn protocol for one environment step (spec §2): [planner if needed] → executor proposes → validator checks;
APPROVE → executed; REJECT → executor retries (at most ``max_retries``), then the last proposal is executed anyway.
The planner runs at the first step, every ``plan_every`` executed moves, after a step with a rejection, and when the
executor leaves its plan. Unparseable executor output is executed without validation (the env scores it invalid).

Depth of every role turn comes from a policy: :class:`FixedRoleDepths` (one depth per role) or the RQ3
:class:`~alc.controller.policy.ControllerRule` with the role id and the normalised remaining budget ``b/B`` as inputs.
Budget (spec §4): ``b ← b − d·n`` after every role turn (n = generated tokens; for the validator, the tokens of the
chosen verdict); once ``b ≤ 0`` every role runs at depth 1 (soft cap; these turns are marked ``forced`` and are not
trained on). ``C_compute`` covers all role turns. Every validator verdict and plan is scored against the exact solver.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from alc.checker.sokoban_solver import NAME_TO_ACTION
from alc.controller.baselines import DEPTHS, TurnBatch
from alc.controller.compute import controller_flops, episode_compute
from alc.controller.features import loop1_features
from alc.interfaces.policy import merge_gen_config
from alc.interfaces.trainer import Episode, TurnSample
from alc.multiagent import roles as R
from alc.rl.generation import SampledAction, sample_actions
from alc.rl.rewards import SokobanReward
from alc.rl.rollout import EnvPool, rollout_gen_config


@dataclass
class TeamConfig:
    planner: bool = True
    validator: bool = True
    plan_every: int = 3
    max_retries: int = 2
    budget: Optional[float] = None       # B (depth-weighted tokens); None = no cap
    executor_role: str = "executor"      # "single" for the single-agent condition (no planner, no validator)

    @staticmethod
    def single_agent(budget: Optional[float] = None) -> "TeamConfig":
        return TeamConfig(planner=False, validator=False, budget=budget, executor_role="single")


class FixedRoleDepths:
    """One depth per role, e.g. ``{"planner": 3, "executor": 1, "validator": 3}``."""

    needs_features = False

    def __init__(self, depths: Dict[str, int], name: Optional[str] = None) -> None:
        bad = {r: d for r, d in depths.items() if d not in DEPTHS or r not in R.ROLES}
        if bad:
            raise ValueError(f"bad role depths {bad}")
        self.depths = dict(depths)
        self.name = name or "fixed_" + "".join(f"{r[0].upper()}{d}" for r, d in depths.items())

    def choose_roles(self, roles: Sequence[str]) -> np.ndarray:
        return np.array([self.depths.get(r, self.depths.get("executor", 2)) for r in roles], np.int64)


@dataclass
class _EnvState:
    plan: List[str] = field(default_factory=list)
    moves_since_plan: int = 0
    need_plan: bool = True
    rejected: List[str] = field(default_factory=list)
    attempts: int = 0
    proposal_text: str = ""
    proposal: Optional[str] = None
    budget_left: float = 0.0
    budget_exhausted_at: Optional[int] = None
    role_turns: List[TurnSample] = field(default_factory=list)
    executed: List[TurnSample] = field(default_factory=list)
    validator: List[Dict[str, Any]] = field(default_factory=list)
    plans: List[Dict[str, Any]] = field(default_factory=list)
    retries: int = 0


def _truth(env: Any, move: str) -> Dict[str, Any]:
    """Solver ground truth for a proposed move in the env's current state (env not mutated)."""
    s, solver = env.state, env.solver
    a = NAME_TO_ACTION[move]
    ns, moved, _ = solver.step(s, a)
    d0, d1 = solver.distance(s), solver.distance(ns)
    return {"correct": bool(solver.is_correct(s, a, mode="strict")), "deadlock": d0 is not None and d1 is None,
            "effective": bool(moved)}


def _plan_quality(env: Any, plan: Sequence[str]) -> Dict[str, Any]:
    """Fraction of the plan's moves that are on a shortest path when applied in order from the current state."""
    s, solver = env.state, env.solver
    ok = 0
    for i, m in enumerate(plan):
        a = NAME_TO_ACTION[m]
        if not solver.is_correct(s, a, mode="strict"):
            break
        s, _, _ = solver.step(s, a)
        ok += 1
    return {"len": len(plan), "optimal_prefix": ok, "first_ok": bool(plan) and ok >= 1}


class TeamRunner:
    def __init__(self, engine: Any, policy: Any, cfg: TeamConfig, *, batch_size: int = 64,
                 max_batch_tokens: Optional[int] = 16384, feat_batch_size: int = 16, store_features: bool = False,
                 reuse_loop1: bool = True, engines: Optional[Dict[str, Any]] = None) -> None:
        """``engines``: optional backbone per role (e.g. base model for planner/validator, RL model for the executor);
        roles not listed use ``engine``."""
        self.engine, self.policy, self.cfg = engine, policy, cfg
        self.engines = dict(engines or {})
        self.batch_size, self.max_batch_tokens, self.feat_batch_size = batch_size, max_batch_tokens, feat_batch_size
        self.store_features, self.reuse_loop1 = store_features, reuse_loop1
        self.controller = getattr(policy, "needs_features", False)

    def eng(self, role: str) -> Any:
        return self.engines.get(role, self.engine)

    # ------------------------------------------------------------------ depth choice
    def _budget_frac(self, st: _EnvState) -> float:
        B = self.cfg.budget
        return 1.0 if not B else max(0.0, st.budget_left) / B

    def _forced(self, st: _EnvState) -> bool:
        return bool(self.cfg.budget) and st.budget_left <= 0

    def _batch(self, feats, roles: Sequence[str], sts: Sequence[_EnvState], tidx: Sequence[int]) -> TurnBatch:
        return TurnBatch(features=feats, turn_idx=np.asarray(tidx, np.int64),
                         budget=np.array([self._budget_frac(s) for s in sts], np.float32),
                         role=np.array([R.ROLES[r] for r in roles], np.int64))

    def _gen(self, ctxs: List[Any], roles: List[str], sts: List[_EnvState], tidx: List[int], gen) -> Tuple[List[SampledAction], List[Dict[str, Any]]]:
        """Generate one output per row at the row's depth (all rows share one role). Returns (actions, per-row meta)."""
        n = len(ctxs)
        engine = self.eng(roles[0]) if roles else self.engine
        meta: List[Dict[str, Any]] = [dict() for _ in range(n)]
        forced = [self._forced(s) for s in sts]
        if self.controller and self.reuse_loop1 and getattr(self.policy, "reuse_ok", False):
            from alc.controller.reuse import sample_actions_reuse

            def choose(f, rows):
                ch = self.policy.choose(self._batch(f, [roles[r] for r in rows], [sts[r] for r in rows], [tidx[r] for r in rows]))
                d = np.asarray(ch.depths, np.int64).copy()
                for k, r in enumerate(rows):
                    meta[r]["x_pooled"] = f.pooled[k].copy() if self.store_features else None
                    meta[r]["logp"] = None if ch.logp is None else float(ch.logp[k])
                    meta[r]["probs"] = None if ch.probs is None else [float(p) for p in ch.probs[k]]
                    if forced[r]:
                        d[k] = 1
                return d

            acts, _, depths = sample_actions_reuse(engine, ctxs, gen, choose, batch_size=self.batch_size,
                                                   max_batch_tokens=self.max_batch_tokens)
            for r in range(n):
                meta[r].update(depth=int(depths[r]), forced=forced[r], flops_ctrl=0.0, loop1_reused=True)
            return list(acts), meta
        if self.controller:
            f = loop1_features(engine, ctxs, batch_size=self.feat_batch_size)
            ch = self.policy.choose(self._batch(f, roles, sts, tidx))
            depths = np.asarray(ch.depths, np.int64).copy()
            for r in range(n):
                meta[r].update(x_pooled=f.pooled[r].copy() if self.store_features else None,
                               logp=None if ch.logp is None else float(ch.logp[r]),
                               probs=None if ch.probs is None else [float(p) for p in ch.probs[r]],
                               flops_ctrl=float(controller_flops(int(f.prompt_tokens[r]))))
        else:
            depths = self.policy.choose_roles(roles)
            for r in range(n):
                meta[r]["flops_ctrl"] = 0.0
        for r in range(n):
            if forced[r]:
                depths[r] = 1
            meta[r].update(depth=int(depths[r]), forced=forced[r], loop1_reused=False)
        out: List[Optional[SampledAction]] = [None] * n
        groups: Dict[int, List[int]] = defaultdict(list)
        for r, d in enumerate(depths.tolist()):
            groups[d].append(r)
        for d, rows in sorted(groups.items()):
            acts = sample_actions(engine, [ctxs[r] for r in rows], gen, depth=d, batch_size=self.batch_size,
                                  batched=True, max_batch_tokens=self.max_batch_tokens)
            for r, a in zip(rows, acts):
                out[r] = a
        return out, meta  # type: ignore[return-value]

    def _score(self, ctxs: List[Any], sts: List[_EnvState], tidx: List[int]) -> Tuple[List[str], List[Dict[str, Any]]]:
        """Validator verdicts by forced choice between APPROVE/REJECT log-probabilities at each row's depth."""
        n = len(ctxs)
        engine = self.eng("validator")
        forced = [self._forced(s) for s in sts]
        meta: List[Dict[str, Any]] = [dict() for _ in range(n)]
        if self.controller:
            f = loop1_features(engine, ctxs, batch_size=self.feat_batch_size)
            ch = self.policy.choose(self._batch(f, ["validator"] * n, sts, tidx))
            depths = np.asarray(ch.depths, np.int64).copy()
            for r in range(n):
                meta[r].update(x_pooled=f.pooled[r].copy() if self.store_features else None,
                               logp=None if ch.logp is None else float(ch.logp[r]),
                               probs=None if ch.probs is None else [float(p) for p in ch.probs[r]],
                               flops_ctrl=float(controller_flops(int(f.prompt_tokens[r]))))
        else:
            depths = self.policy.choose_roles(["validator"] * n)
            for r in range(n):
                meta[r]["flops_ctrl"] = 0.0
        conts = R.verdict_continuations()
        verdicts: List[str] = [""] * n
        groups: Dict[int, List[int]] = defaultdict(list)
        for r in range(n):
            if forced[r]:
                depths[r] = 1
            groups[int(depths[r])].append(r)
        for d, rows in sorted(groups.items()):
            for k in range(0, len(rows), self.batch_size):
                sub = rows[k:k + self.batch_size]
                res = engine.logprobs_batch([ctxs[r] for r in sub for _ in conts], [c for _ in sub for c in conts], depth=d)
                for i, r in enumerate(sub):
                    lp = [float(res[2 * i + j].token_logprobs.sum()) for j in range(len(conts))]
                    j = int(np.argmax(lp))
                    p_len = len(engine.encode_prompt(ctxs[r]))
                    lens = [len(res[2 * i + jj].action_ids) for jj in range(len(conts))]
                    verdicts[r] = R.VERDICTS[j]
                    meta[r].update(depth=d, forced=forced[r], verdict_logprobs=lp, prompt_tokens=p_len,
                                   generated_tokens=lens[j], loop1_reused=False,
                                   flops_gen=float(sum(engine.estimate_flops(p_len, L, d) for L in lens)))
        return verdicts, meta

    # ------------------------------------------------------------------ bookkeeping
    def _role_turn(self, st: _EnvState, role: str, ctx: Any, text: str, ids: List[int], m: Dict[str, Any], env_turn: int,
                   **info: Any) -> None:
        n = int(m.get("generated_tokens", len(ids)))
        meta = {"role": role, "env_turn": env_turn, "depth": m["depth"], "forced": m["forced"],
                "prompt_tokens": int(m["prompt_tokens"]), "generated_tokens": n, "flops_gen": float(m["flops_gen"]),
                "flops_ctrl": float(m.get("flops_ctrl", 0.0)), "budget_before": st.budget_left,
                "loop1_reused": m.get("loop1_reused", False), "logp": m.get("logp"), "probs": m.get("probs")}
        if self.store_features and m.get("x_pooled") is not None:
            meta.update(x_pooled=m["x_pooled"], x_budget=self._budget_frac(st), x_role=R.ROLES[role])
        st.role_turns.append(TurnSample(context=None, action_ids=list(ids), action_text=text, depth=m["depth"],
                                        info={"role": role, **info}, meta=meta))
        if self.cfg.budget:
            st.budget_left -= m["depth"] * n
            if st.budget_left <= 0 and st.budget_exhausted_at is None:
                st.budget_exhausted_at = env_turn

    # ------------------------------------------------------------------ episodes
    def run(self, pool: EnvPool, instances: Sequence[Tuple[Any, str]], *, group_ids: Optional[Sequence[str]] = None,
            lam: float = 0.0, max_turns: Optional[int] = None) -> List[Episode]:
        envs = pool.get(len(instances))
        sts = [_EnvState() for _ in instances]
        for (seed, diff), env, st in zip(instances, envs, sts):
            env.reset(seed, diff)
            if max_turns:
                env.max_turns = min(env.max_turns, int(max_turns))
            st.budget_left = float(self.cfg.budget or 0.0)
        if not envs:
            return []
        gen_exec = rollout_gen_config(envs[0], temperature=0.0, greedy=True)
        gen_plan = merge_gen_config(gen_exec, R.planner_gen_config())
        alive = [j for j in range(len(envs))]
        while alive:
            # ---- planner
            if self.cfg.planner:
                rows = [j for j in alive if sts[j].need_plan or not sts[j].plan or sts[j].moves_since_plan >= self.cfg.plan_every]
                if rows:
                    ctxs = [R.planner_context(envs[j].obs, envs[j].actions_left()) for j in rows]
                    acts, metas = self._gen(ctxs, ["planner"] * len(rows), [sts[j] for j in rows], [envs[j].turn for j in rows], gen_plan)
                    for j, ctx, a, m in zip(rows, ctxs, acts, metas):
                        m.update(prompt_tokens=a.prompt_tokens, flops_gen=a.flops)
                        plan = R.parse_plan(a.text)
                        q = _plan_quality(envs[j], plan)
                        sts[j].plans.append({"env_turn": envs[j].turn, "plan": plan, **q, "depth": m["depth"]})
                        self._role_turn(sts[j], "planner", ctx, a.text, a.action_ids, m, envs[j].turn, plan=plan, **q)
                        sts[j].plan, sts[j].moves_since_plan, sts[j].need_plan = plan, 0, False
            # ---- executor (+ validator, with retries)
            pending = list(alive)
            ready: List[int] = []
            while pending:
                ctxs = [R.executor_context(envs[j].context(), sts[j].plan, sts[j].rejected) for j in pending]
                role = self.cfg.executor_role
                acts, metas = self._gen(ctxs, [role] * len(pending), [sts[j] for j in pending], [envs[j].turn for j in pending], gen_exec)
                for j, ctx, a, m in zip(pending, ctxs, acts, metas):
                    m.update(prompt_tokens=a.prompt_tokens, flops_gen=a.flops)
                    mv = R.parse_move(a.text)
                    sts[j].proposal_text, sts[j].proposal = a.text, mv
                    self._role_turn(sts[j], role, ctx, a.text, a.action_ids, m, envs[j].turn, proposal=mv, attempt=sts[j].attempts)
                if not self.cfg.validator:
                    ready += pending
                    break
                to_check = [j for j in pending if sts[j].proposal is not None]
                ready += [j for j in pending if sts[j].proposal is None]
                again: List[int] = []
                if to_check:
                    vctx = [R.validator_context(envs[j].obs, envs[j].actions_left(), sts[j].proposal) for j in to_check]
                    verdicts, vm = self._score(vctx, [sts[j] for j in to_check], [envs[j].turn for j in to_check])
                    for j, ctx, v, m in zip(to_check, vctx, verdicts, vm):
                        truth = _truth(envs[j], sts[j].proposal)
                        rec = {"env_turn": envs[j].turn, "attempt": sts[j].attempts, "move": sts[j].proposal, "verdict": v,
                               "depth": m["depth"], **truth}
                        sts[j].validator.append(rec)
                        self._role_turn(sts[j], "validator", ctx, v, [], m, envs[j].turn, verdict=v, **truth)
                        if v == "REJECT" and sts[j].attempts < self.cfg.max_retries:
                            sts[j].rejected.append(sts[j].proposal)
                            sts[j].attempts += 1
                            sts[j].retries += 1
                            again.append(j)
                        else:
                            ready.append(j)
                pending = again
            # ---- execute
            still = []
            for j in ready:
                st, env = sts[j], envs[j]
                had_reject = bool(st.rejected)
                _, rew, done, info = env.step(st.proposal_text)
                st.executed.append(TurnSample(context=None, action_ids=[], action_text=st.proposal_text, depth=0, reward=float(rew),
                                              info=info, meta={}))
                if st.plan and st.proposal == st.plan[0]:
                    st.plan = st.plan[1:]
                else:
                    st.plan = []
                st.moves_since_plan += 1
                st.need_plan = had_reject
                st.rejected, st.attempts = [], 0
                if not done:
                    still.append(j)
            alive = still
        eps = []
        reward = SokobanReward()
        for j, ((seed, diff), env, st) in enumerate(zip(instances, envs, sts)):
            exe = Episode(instance_id=env.instance_id, turns=st.executed)
            r_task, comps = reward(exe)
            comp = episode_compute([t.meta for t in st.role_turns])
            ep = Episode(instance_id=env.instance_id, turns=st.role_turns, success=bool(env.success),
                         group_id=None if group_ids is None else str(group_ids[j]), reward_components=comps,
                         meta={"seed": seed, "difficulty": env.difficulty, "max_turns": env.max_turns, "env": env.name,
                               "optimal_len": env.optimal_len, "R_task": float(r_task), **comp,
                               "moves": len(st.executed), "validator": st.validator, "plans": st.plans,
                               "retries": st.retries, "budget": self.cfg.budget, "budget_left": st.budget_left,
                               "backbones": {r: getattr(self.eng(r), "name", None)
                                             for r in ("planner", "executor", "validator", "single")},
                               "budget_exhausted_at": st.budget_exhausted_at,
                               "actions": [t.action_text for t in st.executed],
                               "turn_types": [t.info.get("turn_type") for t in st.executed],
                               "correct": [t.info.get("correct") for t in st.executed],
                               "valid": [bool(t.info.get("valid")) for t in st.executed]})
            ep.reward = float(r_task) - float(lam) * float(comp["C_compute"] or 0.0)
            eps.append(ep)
        return eps


def team_record(ep: Episode, *, policy: str, step: Optional[int] = None) -> Dict[str, Any]:
    """Compact JSON row of a team episode (no tensors)."""
    keys = ("C_compute", "tokens_gen", "tokens_prefill", "mean_depth_token", "mean_depth_turn", "flops_gen", "flops_ctrl",
            "flops_total", "R_task", "difficulty", "seed", "env", "optimal_len", "max_turns", "moves", "retries", "budget",
            "budget_left", "budget_exhausted_at", "backbones", "actions", "turn_types", "correct", "valid", "validator", "plans")
    roles = [t.meta["role"] for t in ep.turns]
    return {"policy": policy, "step": step, "instance_id": ep.instance_id, "solved": bool(ep.success), "reward": ep.reward,
            **{k: ep.meta.get(k) for k in keys},
            "role_turns": [{"role": t.meta["role"], "env_turn": t.meta["env_turn"], "depth": t.depth, "n": t.meta["generated_tokens"],
                            "p": t.meta["prompt_tokens"], "forced": t.meta["forced"], "text": t.action_text} for t in ep.turns],
            "n_role_turns": {r: roles.count(r) for r in set(roles)}}
