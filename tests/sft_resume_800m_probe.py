"""Bounded real-model save/resume probe; no model/config substitution.

Run with torchrun, supplying normal trainer arguments after `--`:
  ... tests/sft_resume_800m_probe.py --phase interrupt --stop_step 2 -- <train args>
  ... tests/sft_resume_800m_probe.py --phase resume --stop_step 4 -- <same args,
      new --out, and --resume OLD.step2>
The interrupt phase atomically saves then stops all ranks via the normal IO-error
broadcast. The resume phase uses --max_steps (no evaluation or further saving).
Use a NEW isolated output directory. Checkpoint may require ~10GB disk.
"""
import argparse
from pathlib import Path
import sys
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minidllm import sft as trainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("interrupt", "resume"), required=True)
    parser.add_argument("--stop_step", type=int, required=True)
    args, train_args = parser.parse_known_args()
    if train_args[:1] == ["--"]:
        train_args = train_args[1:]
    if args.stop_step < 1:
        parser.error("stop_step must be positive")
    if "--max_steps" in train_args or "--save_every" in train_args:
        parser.error("probe controls --max_steps and --save_every")
    if args.phase == "resume":
        if "--resume" not in train_args:
            parser.error("resume phase requires explicit --resume")
        reached = []
        original_train = trainer.train_epoch

        def train(*positional, **keywords):
            step = original_train(*positional, **keywords)
            reached.append(step)
            return step

        with mock.patch.object(trainer, "train_epoch", side_effect=train):
            trainer.main(train_args + ["--max_steps", str(args.stop_step)])
        if not reached or reached[-1] != args.stop_step:
            raise AssertionError(f"probe did not reach requested step: {reached}")
        print(f"[800m-probe] resumed to total step {args.stop_step}; PASS", flush=True)
        return
    original_save = trainer.atomic_new_save
    marker = "probe planned interruption after atomic save"

    def save(checkpoint, path):
        original_save(checkpoint, path)
        if checkpoint["step"] == args.stop_step:
            raise RuntimeError(marker)

    with mock.patch.object(trainer, "atomic_new_save", side_effect=save):
        try:
            trainer.main(train_args + ["--save_every", str(args.stop_step)])
        except RuntimeError as exc:
            if marker not in str(exc):
                raise
            print(f"[800m-probe] committed step {args.stop_step}; planned stop PASS", flush=True)
        else:
            raise AssertionError("expected planned interruption")


if __name__ == "__main__":
    main()
