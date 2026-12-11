#!/usr/bin/env python3
"""어려운 사례 scout: 체크포인트의 탐욕 정책으로 전체 런을 돌리고, 진 런의 중간 지도 결정을 hard-case 은행에 담는다.

학습의 --hard-case-bank가 읽는 JSONL(형식: python/sts2rl/hard_case.py)을 만든다. 행동은 항상 argmax이고 비전투 강제 탐색은 없다.
국면 재시작이 학습 환경과 같아야 하므로 절단 규칙(loop_cut, stall_turns)은 체크포인트의 학습 설정(평가용 eval_stall_turns 아님)을 쓴다.
은행은 끝날 때 --out에 원자적으로 쓴다(진행 중에는 <out>.partial). 평가 시드(W1, RV1, VAL, CANARY, EVAL, seeds/ 풀)는 거부한다.
--trace-out DIR(기본 꺼짐)은 승·패·정체 런 전부를 S2T 트레이스로도 쓴다. 그 데이터셋의 `python -m sts2trace.bank export`는
--out과 같은 은행이다.

  OMP_NUM_THREADS=1 nice -n 10 python tools/hard_case_scout.py --ckpt v36500_full.pt --rust-bin <fool-envd> \
      --out bank.jsonl --num-runs 5000 --workers 8 --envs-per-worker 16 --device cuda:0
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import queue
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import numpy as np  # noqa: E402

from sts2env.protocol import DecisionKind  # noqa: E402
from sts2rl import hard_case  # noqa: E402
from sts2trace.bank import HEADER_KEY, select_snapshots  # noqa: E402

CHARACTER = "FOOL"
TRACE_ARM = "hard_case_scout"
MAX_ENGINE_FAILURES = 5      # 성공한 응답 없이 연달아 이만큼 엔진이 죽으면 그만둔다


def scout_seeds(prefix: str, start: int, count: int) -> list[str]:
    """이번 scout의 시드. 하나라도 평가 시드면 예외(접두사 "W" + "1000000"처럼 이어 붙여 생기는 경우도 걸린다)."""
    if count < 1 or start < 0:
        raise ValueError("--num-runs ≥ 1, --start-seed ≥ 0")
    hard_case.check_not_eval_seed(prefix or "-")
    seeds = [f"{prefix}{k:07d}" for k in range(start, start + count)]
    for s in seeds:
        hard_case.check_not_eval_seed(s)
    return seeds


class RunRecord:
    """한 런의 행동 기록과 지도 결정 후보."""

    def __init__(self, seed: str, floor_min: int, floor_max: int, probe=None):
        self.seed, self.floor_min, self.floor_max = seed, floor_min, floor_max
        self.probe = probe          # 트레이스를 켰을 때의 `sts2eval.hooks.TraceProbe`
        self.actions: list[int] = []
        self.cands: list[tuple[int, int, int]] = []     # (이 지도 결정까지의 행동 수, 층, 막)

    def decide(self, obs, action: int) -> None:
        if obs.decision == DecisionKind.MAP and self.floor_min <= obs.floor <= self.floor_max:
            self.cands.append((len(self.actions), obs.floor, obs.act))
        if self.probe is not None:
            self.probe.act(obs, int(action))
        self.actions.append(int(action))

    def finish(self, final, max_per_run: int, stuck: bool = False) -> dict:
        """런의 결과. 항목은 끝까지 가서 진 런에만 있다(막힌 런은 엔진 문제일 수 있어 담지 않는다)."""
        stuck = stuck or bool(final.stuck) or not final.done
        win = bool(final.victory) and not stuck
        entries = [] if win or stuck else [
            {"seed": self.seed, "actions": self.actions[:k], "floor": int(floor), "act": int(act), "death_floor": int(final.floor)}
            for k, floor, act in select_snapshots(self.cands, max_per_run)]
        res = {"seed": self.seed, "win": win, "stuck": stuck, "floor": int(final.floor), "entries": entries}
        if self.probe is not None:
            res["trace"] = {**self.probe.finish(final, win=win, stuck=stuck), "actions": self.actions,
                            "stuck_frame": bool(final.stuck), "done": bool(final.done)}
        return res

    def failed(self, error: str) -> dict:
        """엔진이 죽어 끝나지 못한 런."""
        res = {"seed": self.seed, "error": error}
        if self.probe is not None:
            res["trace"] = {"core": {}, "ext": {}, "actions": self.actions}
        return res


def scout_loop(make_env, act, seeds, n_envs: int, make_req, on_result, *, floor_min: int, floor_max: int, max_per_run: int,
               max_steps: int, make_probe=None) -> None:
    """엔진 슬롯 n_envs개로 seeds를 모두 돌린다.
    make_env() → send / send_step / recv_ready / close, act(obs 목록) → 행동, make_req(seed) → reset 요청, on_result(RunRecord.finish 결과).
    엔진 묶음이 죽으면 진행 중이던 런을 {"error"}로 알리고 새 엔진으로 이어 간다."""
    from sts2env import EngineError
    seeds = iter(seeds)
    env, runs, failures = make_env(), {}, 0

    def start(i: int) -> None:
        seed = next(seeds, None)
        if seed is None:
            runs.pop(i, None)
            return
        runs[i] = RunRecord(seed, floor_min, floor_max, make_probe() if make_probe else None)
        env.send(i, make_req(seed))

    try:
        for i in range(n_envs):
            start(i)
        while runs:
            try:
                got = env.recv_ready(timeout=1.0)
                failures = 0
            except (EngineError, OSError) as e:      # OSError: 죽은 엔진 프로세스에 쓰기(BrokenPipe)
                failures += 1
                for r in runs.values():
                    on_result(r.failed(str(e).splitlines()[0][:300]))
                if failures >= MAX_ENGINE_FAILURES:
                    raise
                runs.clear()
                with contextlib.suppress(OSError):
                    env.close()
                env = make_env()
                for i in range(n_envs):
                    start(i)
                continue
            ready = []
            for i, o in got:
                r = runs[i]
                if o.done or o.stuck or o.num_actions == 0 or len(r.actions) >= max_steps:
                    on_result(r.finish(o, max_per_run))
                    start(i)
                else:
                    ready.append((i, o))
            if ready:
                for (i, o), a in zip(ready, act([o for _, o in ready])):
                    runs[i].decide(o, int(a))
                    env.send_step(i, int(a))
    finally:
        with contextlib.suppress(OSError):
            env.close()


def pick_weights(blob: dict, weights: str) -> str:
    """auto: 전체 체크포인트(*_full.pt)는 sf_x, 없으면 ema. 액터 파일은 ema_state. 추론용(*_ema.pt)은 state."""
    from sts2eval.policy import file_kind
    if weights != "auto":
        return weights
    kind = file_kind(blob)
    if kind == "full":
        key = next((k for k in ("sf_x", "ema") if blob.get(k)), None)
        if key is None:
            raise SystemExit("전체 체크포인트에 sf_x·ema가 없다: --weights state를 명시할 것")
        return key
    return "ema_state" if kind == "actor" else "auto"


def _worker(wid: int, opts: dict, seeds, results) -> None:
    try:
        import torch
        from sts2env.rust_collector import RustCollector
        from sts2eval.contract import EpisodeKind
        from sts2eval.policy import PolicyRunner
        from sts2rl.config import TrainConfig
        torch.set_num_threads(opts["threads"])
        runner = PolicyRunner.from_checkpoint(opts["ckpt"], weights=opts["weights"], device=opts["device"], precision=opts["precision"])
        if opts.get("cuda_graph") and str(opts["device"]).startswith("cuda"):
            from sts2eval.policy_batch import BucketNet
            from sts2rl.features import Ragged, collate_ragged
            bnet = BucketNet(runner)
            col_kw = runner.contract.collate_kwargs()
            def act_fn(obs):
                rag = Ragged.from_obs(obs, np.full(len(obs), int(EpisodeKind.RUN)))
                bt = collate_ragged(rag, **col_kw)
                with runner._ctx(), torch.autocast(bnet.device.type, dtype=torch.bfloat16, enabled=bnet.bf16):
                    logits = bnet(bt.to("cpu"))[0]
                return logits.argmax(-1).cpu().numpy()
        else:
            act_fn = lambda obs: runner.act(obs, [EpisodeKind.RUN] * len(obs))[0]
        cfg = TrainConfig(character=CHARACTER, env_backend="rust", rust_bin=opts["rust_bin"], envs_per_actor=opts["envs"],
                          game_mode=opts["game_mode"], solver_share=0.0)
        make_probe = None
        if opts.get("trace"):
            from sts2eval.hooks import TraceProbe
            from sts2rl.catalog import Catalog
            vocab = Catalog().vocab
            make_probe = lambda: TraceProbe(vocab)  # noqa: E731
        with open(opts["engine_log"], "ab") as log:
            scout_loop(lambda: RustCollector(cfg, log),
                       act_fn,
                       iter(seeds.get, None), opts["envs"], lambda seed: {**opts["req"], "seed": seed},
                       lambda res: results.put(("run", res)), floor_min=opts["floor_min"], floor_max=opts["floor_max"],
                       max_per_run=opts["max_per_run"], max_steps=opts["max_steps"], make_probe=make_probe)
        results.put(("done", wid))
    except BaseException:
        results.put(("error", f"worker {wid}:\n{traceback.format_exc()}"))


class ScoutTrace:
    """승·패·정체·오류 런 전부를 S2T 데이터셋에 쓴다(목적 scout: 평가 시드는 쓰는 순간 예외다)."""

    def __init__(self, out_dir, header: dict, *, hello: dict, obs_format: int, max_steps: int):
        from sts2trace import dataset
        cut = header["cut_flags"]
        self.max_steps, self.game_mode = max_steps, header["game_mode"]
        engine = {k: hello[k] for k in ("engine_commit", "adapter_source_sha256", "vocab_sha256", "tables_sha256",
                                        "game_version") if hello.get(k) is not None}
        if sys.platform == "linux":
            engine["target"] = f"{platform.machine()}-unknown-linux-gnu"
        iface = {"engine": 0, "kind": "ad_host/2", "character": header["character"], "ascension": header["ascension"],
                 "game_mode": header["game_mode"], "loop_cut": bool(cut.get("loop_cut", False)),
                 "stall_turns": int(cut.get("stall_turns") or 0), "auto_gold": True, "auto_relics": True, "bonus_hp": 0}
        scout = header["scout"]
        self.writer = dataset.Writer(
            out_dir, purpose="scout", engines=[{"impl": "rust", **engine}], ifaces=[iface],
            obs=[{"obs_format": obs_format, "route_summary": header["route_summary"]}],
            producers=[{"arm": TRACE_ARM, "policy": {"sha256": scout["ckpt_sha256"], "weights": scout["weights"],
                                                     "precision": scout["precision"]}}],
            extra={HEADER_KEY: json.dumps(header, ensure_ascii=False, separators=(",", ":"))})

    def add(self, res: dict) -> None:
        from sts2trace import schema
        data = res["trace"]
        core = schema.RunCore(**data["core"])
        core.game_mode = schema.GAME_MODES.index(self.game_mode)
        if "error" in res:
            core.result, core.cause = int(schema.Result.ERROR), int(schema.Cause.ENGINE_ERROR)
            core.err = res["error"]
        elif res["stuck"]:
            if data["stuck_frame"] or len(data["actions"]) < self.max_steps:
                core.result, core.cause = int(schema.Result.STUCK), int(schema.Cause.ENGINE_STUCK)
            else:
                core.result, core.cause = int(schema.Result.TRUNCATED), int(schema.Cause.STEP_CAP)
        self.writer.add(key={"arm": TRACE_ARM, "seed": res["seed"], "asc": hard_case.ASCENSION, "character": CHARACTER},
                        actions=data["actions"], core=core, ext=data["ext"])

    def close(self) -> None:
        self.writer.close()


class Tally:
    def __init__(self, total: int):
        self.total, self.t0 = total, time.time()
        self.runs = self.wins = self.losses = self.stuck = self.errors = 0
        self.entries: list[dict] = []

    def add(self, res: dict) -> None:
        if "error" in res:
            self.errors += 1
            print(f"엔진 오류(시드 {res['seed']}): {res['error']}", flush=True)
            return
        self.runs += 1
        self.wins += res["win"]
        self.stuck += res["stuck"]
        self.losses += not res["win"] and not res["stuck"]
        self.entries.extend(res["entries"])

    def counts(self) -> dict:
        return {"runs": self.runs, "wins": self.wins, "losses": self.losses, "stuck": self.stuck, "errors": self.errors,
                "snapshots": len(self.entries)}

    def line(self) -> str:
        return (f"runs {self.runs}/{self.total}  win {self.wins / max(1, self.runs):.2%}  losses {self.losses}  stuck {self.stuck}  "
                f"errors {self.errors}  snapshots {len(self.entries)}  {self.runs / max(1e-9, time.time() - self.t0):.2f} runs/s")


def parse_args(argv=None):
    from sts2rl.config import _parse_bool
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True, help="*_full.pt(sf_x/ema) 또는 *_ema.pt")
    p.add_argument("--rust-bin", default="", help="fool-envd (비우면 STS2_RUST_BIN 등에서 찾는다)")
    p.add_argument("--out", required=True)
    p.add_argument("--weights", default="auto", help="auto | sf_x | ema | ema_state | state")
    p.add_argument("--seeds-prefix", default="HC")
    p.add_argument("--start-seed", type=int, default=0, help="갱신할 때마다 이전 num-runs만큼 전진시켜 같은 패배 시드 반복을 막는다")
    p.add_argument("--num-runs", type=int, default=5000)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--envs-per-worker", type=int, default=16)
    p.add_argument("--threads", type=int, default=1, help="워커당 torch 스레드")
    p.add_argument("--device", default="cpu")
    p.add_argument("--precision", choices=("fp32", "bf16"), default="fp32", help="bf16은 트렁크만(공개 가치 헤드 체크포인트)")
    p.add_argument("--cuda-graph", action="store_true", help="CUDA에서 BucketNet 고정 버킷 CUDA Graph 추론 사용")
    p.add_argument("--game-mode", choices=("standard", "dread"), default="standard")
    p.add_argument("--floor-min", type=int, default=12)
    p.add_argument("--floor-max", type=int, default=46)
    p.add_argument("--max-per-run", type=int, default=3)
    p.add_argument("--route-summary", type=_parse_bool, default=True)
    p.add_argument("--trace-out", default="", help="S2T 트레이스 데이터셋(새 디렉터리, 기본 꺼짐)")
    a = p.parse_args(argv)
    if a.workers < 1 or a.envs_per_worker < 1 or a.max_per_run < 1 or not 0 <= a.floor_min <= a.floor_max:
        p.error("--workers, --envs-per-worker, --max-per-run ≥ 1, 0 ≤ --floor-min ≤ --floor-max")
    return a


def main(argv=None) -> int:
    a = parse_args(argv)
    try:
        seeds = scout_seeds(a.seeds_prefix, a.start_seed, a.num_runs)      # 평가 시드면 체크포인트를 읽기 전에 멈춘다
    except (ValueError, hard_case.HardCaseError) as e:
        raise SystemExit(str(e))
    if a.trace_out and os.path.exists(a.trace_out) and (not os.path.isdir(a.trace_out) or os.listdir(a.trace_out)):
        raise SystemExit(f"--trace-out {a.trace_out}: 이미 있다. 은행 뷰가 섞이지 않게 새 디렉터리를 쓴다")
    import multiprocessing as mp

    import torch
    from sts2env.runtime import find_rust_envd
    from sts2eval.contract import EvalContract
    from sts2eval.policy import _file_sha256
    from sts2rl.config import TrainConfig

    blob = torch.load(a.ckpt, map_location="cpu", weights_only=False, mmap=True)
    contract = EvalContract.from_checkpoint(blob)
    if contract.character != CHARACTER:
        raise SystemExit(f"체크포인트 캐릭터 {contract.character} ≠ {CHARACTER}")
    if contract.route_summary != a.route_summary:
        raise SystemExit(f"--route-summary {a.route_summary} ≠ 체크포인트 route_summary {contract.route_summary}")
    train_cfg = blob["config"]
    cut = TrainConfig(loop_cut=bool(train_cfg.get("loop_cut", False)), stall_turns=train_cfg.get("stall_turns", 0)).cut_flags()
    weights = pick_weights(blob, a.weights)
    del blob
    rust_bin = str(find_rust_envd(a.rust_bin or None))
    mode_flags = TrainConfig(game_mode=a.game_mode).mode_flags()
    hello = hard_case.engine_hello(rust_bin)
    header = {"type": "header", "version": hard_case.BANK_VERSION,
              **hard_case.run_meta(hello, game_mode=a.game_mode, character=CHARACTER, route_summary=a.route_summary),
              "cut_flags": cut,
              "scout": {"ckpt": os.path.abspath(a.ckpt), "ckpt_sha256": _file_sha256(Path(a.ckpt)),
                        "weights": "state" if weights == "auto" else weights, "precision": a.precision, "dedup": contract.dedup,
                        "seeds_prefix": a.seeds_prefix, "start_seed": a.start_seed, "num_runs": a.num_runs,
                        "floor_min": a.floor_min, "floor_max": a.floor_max, "max_per_run": a.max_per_run}}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.name + ".partial")
    opts = {"ckpt": a.ckpt, "weights": weights, "device": a.device, "threads": a.threads, "rust_bin": rust_bin,
            "precision": "bf16_trunk" if a.precision == "bf16" else "fp32_strict", "cuda_graph": bool(a.cuda_graph), "envs": a.envs_per_worker,
            "game_mode": a.game_mode, "floor_min": a.floor_min, "floor_max": a.floor_max, "max_per_run": a.max_per_run,
            "max_steps": contract.limits.run_steps, "engine_log": str(out.with_name(out.name + ".engine.log")),
            "req": {"op": "reset", "mode": "run", "character": CHARACTER, "ascension": hard_case.ASCENSION,
                    "route_summary": a.route_summary, **cut, **mode_flags}}
    trace = None
    if a.trace_out:       # snapshots는 관측 부가 정보(전투 시작 요약)만 더한다: 행동과 은행은 같다
        opts["trace"], opts["req"]["snapshots"] = True, True
        trace = ScoutTrace(a.trace_out, header, hello=hello, obs_format=contract.obs_format,
                           max_steps=contract.limits.run_steps)
    print(f"scout: {a.num_runs}런, 워커 {a.workers} × 슬롯 {a.envs_per_worker}, {a.device}, weights={header['scout']['weights']}, "
          f"cut_flags={cut}, game_mode={a.game_mode}", flush=True)

    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(k, str(a.threads))
    ctx = mp.get_context("spawn")
    seed_q, results = ctx.Queue(), ctx.Queue()
    for s in seeds:
        seed_q.put(s)
    for _ in range(a.workers):      # 워커마다 끝 표지 하나(끝난 iter는 다시 읽지 않는다)
        seed_q.put(None)
    procs = [ctx.Process(target=_worker, args=(w, opts, seed_q, results), daemon=True) for w in range(a.workers)]
    tally = Tally(len(seeds))

    def flush(path: Path) -> None:
        entries = sorted(tally.entries, key=lambda e: (e["seed"], len(e["actions"])))
        hard_case.write_bank(path, {**header, "scout": {**header["scout"], **tally.counts()}}, entries)

    last_print = last_flush = time.time()
    done = 0
    try:
        for p in procs:
            p.start()
        while done < len(procs):
            try:
                kind, payload = results.get(timeout=1.0)
            except queue.Empty:
                kind = None
                dead = [p.exitcode for p in procs if p.exitcode not in (None, 0)]
                if dead:
                    raise RuntimeError(f"scout 워커가 비정상 종료: exit {dead}")
            if kind == "run":
                tally.add(payload)
                if trace is not None:
                    trace.add(payload)
            elif kind == "done":
                done += 1
            elif kind == "error":
                raise RuntimeError(payload)
            if time.time() - last_print >= 10:
                last_print = time.time()
                print(tally.line(), flush=True)
            if time.time() - last_flush >= 120 and tally.entries:
                last_flush = time.time()
                flush(partial)
    finally:
        if trace is not None:
            trace.close()
        seed_q.cancel_join_thread()
        for p in (p for p in procs if p.pid is not None):
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
    print(tally.line(), flush=True)
    if tally.runs + tally.errors < len(seeds):
        raise SystemExit(f"{len(seeds)}런 중 {tally.runs + tally.errors}런만 끝났다: {out}를 쓰지 않는다")
    flush(out)
    partial.unlink(missing_ok=True)
    print(f"은행 저장: {out} ({len(tally.entries)}건)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
