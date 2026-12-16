"""Rank-zero, RNG-neutral step records and optional offline V4 tracking."""

from contextlib import contextmanager
import json
import math
from pathlib import Path
import sys
import uuid

from .sft import capture_rng, distributed_info, rank0_call, restore_rng


def _config(contract, start_step):
    # Use an allowlist so cache metadata and command-line paths stay local.
    manifest = contract["manifest"]
    return dict(model_version=contract["model_version"], model=contract["config"],
                schedule=contract["schedule"], start_step=start_step,
                data={k: manifest["stats"][k] for k in ("train", "train_tokens", "train_blocks")},
                raw_sha256=manifest["raw_sha256"], tokenizer_sha256=manifest["tokenizer_sha256"],
                permutation_sha256=contract["permutation_sha256"])


def _scalars(metrics, schedule):
    fields = ("step", "lr", "grad_norm", "cumulative_ce", "input_tokens", "supervised_tokens",
              "input_slots", "forward_slots", "seconds", "tokens_per_second", "supervised_per_second",
              "peak_bytes")
    values = {f"train/{key}": metrics[key] for key in fields}
    values["train/loss"] = metrics["ce"]
    values["train/clipped"] = int(metrics["grad_norm"] > schedule["grad_clip"])
    values["train/progress"] = metrics["sample_cursor"] / schedule["train_rows"]
    for key in ("input_tokens", "supervised_tokens"):
        values[f"train/total_{key}"] = metrics["totals"][key]
    return values


@contextmanager
def training_log(args, contract, start_step, device):
    """Synchronize IO failures while all ranks are healthy. Never rendezvous on unwind."""
    rank, _ = distributed_info()
    active = args.wandb_mode == "offline" or args.metrics_jsonl is not None
    stream = run = None

    def isolated(action):
        state = capture_rng(device)
        try:
            action()
        finally:
            restore_rng(state, device)

    def start():
        nonlocal stream, run
        if args.metrics_jsonl is not None:
            path = Path(args.metrics_jsonl)
            prefix = Path(args.out).resolve()
            target = path.resolve()
            if (target in (prefix, Path(f"{prefix}.epoch1"))
                    or str(target).startswith(f"{prefix}.step")):
                raise ValueError("metrics_jsonl conflicts with the checkpoint prefix")
            path.parent.mkdir(parents=True, exist_ok=True)
            stream = path.open("x", encoding="utf-8")
        if args.wandb_mode == "offline":
            import wandb

            if getattr(wandb, "run", None) is not None:
                raise RuntimeError("refusing to reuse an active W&B run")
            Path(args.wandb_dir).mkdir(parents=True, exist_ok=True)
            run_id = uuid.uuid4().hex[:12]
            settings = wandb.Settings(console="off", disable_git=True, disable_code=True,
                                      x_disable_meta=True, x_disable_stats=True)
            run = wandb.init(mode="offline", entity=args.wandb_entity, project=args.wandb_project,
                             name=args.wandb_name, dir=args.wandb_dir, id=run_id, settings=settings,
                             config=_config(contract, start_step), save_code=False)
            if (run is None or run.offline is not True or run.settings.mode != "offline"
                    or run.id != run_id):
                raise RuntimeError("W&B did not create a fresh offline run")
            print(f"[wandb] mode=offline id={run.id} dir={run.dir}", flush=True)

    def record(step, metrics):
        def write():
            line = json.dumps(metrics, allow_nan=False)
            print("[step] " + line, flush=True)
            if stream is not None:
                print(line, file=stream, flush=True)
            if run is not None:
                run.log(_scalars(metrics, contract["schedule"]), step=step, commit=True)

        if active:
            rank0_call(lambda: isolated(write), "V4 step logging")
        elif rank == 0:
            write()

    def finish(code):
        try:
            if stream is not None:
                stream.close()
        finally:
            if run is not None:
                run.finish(exit_code=code)

    try:
        if active:
            rank0_call(lambda: isolated(start), "V4 logging initialization")
        yield record
    except BaseException:
        if active and rank == 0:
            try:
                isolated(lambda: finish(1))
            except Exception as exc:
                print(f"[logging] cleanup failed ({type(exc).__name__})", file=sys.stderr)
        raise
    else:
        if active:
            rank0_call(lambda: isolated(lambda: finish(0)), "V4 logging shutdown")
