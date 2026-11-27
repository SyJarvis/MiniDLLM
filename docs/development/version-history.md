# Source version history

These commits preserve real source snapshots after `8bfa8a8`. They were committed at the time of this recovery, not backdated. Existing earlier history remains unchanged.

## Source stages

### a0fc7a616bf8 — Save architecture and resumable pretraining baseline

- Snapshot identity:
  - `docs/experiments/records/reports/architecture-pretrain-20261124/source-manifest-v3.json`
- `minidllm/model.py`: SHA-256 `7619250a4bf28fa61365f8b753b594758d54df8fb30f946995a6e5d5c273b3a4`.
- `minidllm/pretrain.py`: SHA-256 `caa33c93aa0c13565f3d4d0b61ff92f73610565862ad9e11ee9fd0608cd982aa`.
- `minidllm/sft.py`: SHA-256 `81b7dbd1e377da22bb5df81e9f4a46df7c97a30bfb066b14d620f4ccb3029ff2`.
- `minidllm/training.py`: SHA-256 `3106a4bfe252c76963c896c5c9c75b0965f0b2b34a795fdcd5c9f7e5ae1dfb73`.
- This recovery ran the complete `tests` suite in an isolated tree: **237 passed, 5 skipped, 6 warnings, 12 subtests passed in 9.38s** (exit 0).

### d122b11be11a — Add revised pretraining learning-rate schedule and checks

- Snapshot identity:
  - `docs/experiments/records/reports/architecture-pretrain-20261125/source-manifest.json`
- `minidllm/model.py`: SHA-256 `7619250a4bf28fa61365f8b753b594758d54df8fb30f946995a6e5d5c273b3a4`.
- `minidllm/pretrain.py`: SHA-256 `caa3bbcd56d72404bdb02b2e3c6172ec1530e908810bb2684acc0c5157b48b89`.
- `minidllm/sft.py`: SHA-256 `81b7dbd1e377da22bb5df81e9f4a46df7c97a30bfb066b14d620f4ccb3029ff2`.
- `minidllm/training.py`: SHA-256 `50b83951a01e37ee9f88d38e669bfc5e43f526f90b10b6d7c98c247ba249ee72`.
- This recovery ran the complete `tests` suite in an isolated tree: **260 passed, 8 skipped, 8 warnings, 12 subtests passed in 9.30s** (exit 0).

### 1848f0126b82 — Add SFT learning-rate floor and preceding decode fixes

- Snapshot identity:
  - `docs/experiments/records/reports/sft-lr-floor-20261126/source-manifest.json`
- `minidllm/model.py`: SHA-256 `61cfddda25d9a435a2a073c42067949a23fa4419d744b113402000f058f3718a`.
- `minidllm/pretrain.py`: SHA-256 `caa3bbcd56d72404bdb02b2e3c6172ec1530e908810bb2684acc0c5157b48b89`.
- `minidllm/sft.py`: SHA-256 `7d5ceb0ff26aa22c3495733c82a1433c48c5fdba43966d3ef50c177239346ead`.
- `minidllm/training.py`: SHA-256 `84440e65fbf80cc4b9d8e62dc5df3475be01fba3aeef4f5f33e75a98d1eaaf0c`.
- This recovery ran the complete `tests` suite in an isolated tree: **275 passed, 8 skipped, 8 warnings, 12 subtests passed in 7.40s** (exit 0).

### d81fde19d1aa — Add CPU/CUDA single-turn evaluation entry points

- Snapshot identity:
  - Current compatibility wrapper, reviewed and verified using `--help`
  - `interactive-eval source-sha256.json`
- `eval_llm.py`: SHA-256 `b587947415d1394848ff5c1e9654b0fabb77b57b9b78f2e0022257f53b35cc05`.
- This recovery ran the complete `tests` suite in an isolated tree: **280 passed, 8 skipped, 8 warnings, 16 subtests passed in 6.98s** (exit 0).

### c9757f195806 — Extend SFT checkpoints to a full epoch with state continuity checks

- Snapshot identity:
  - `tests-delivery-v3.json; frozen/commands-v4.json`
- `tests/sft_extend_worker.py`: SHA-256 `5bc3e9429a174736f06bc8e1a5411a8ec076181e9b7619e7dfaff3188d2122d2`.
- `minidllm/sft.py`: SHA-256 `63f3126c014573205450945f8187862c1a63cfa1c7f3a5259d75d41b1d1c6851`.
- This recovery ran the complete `tests` suite in an isolated tree: **318 passed, 8 skipped, 8 warnings, 16 subtests passed in 7.24s** (exit 0).

## Interpretation and provenance

- Stage 1 is an accumulated architecture/resumable-pretraining baseline, including earlier parquet, repetition, and visible-recovery support; it is not a claim that every feature was developed at once. Run: `architecture-pretrain-20261124-00ea6275`. Its v3 resume tests are from `code-v3`, not the failed initial `code` tests.
- Stage 2 is the frozen source of `architecture-pretrain-20261125-78be10c6`.
- Stage 3 is the SFT floor snapshot from `architecture-sft-lr-floor-20261126-25354965`; it also contains preceding decoding fixes. Evaluation files absent from its manifest were inherited, not deleted.
- Stage 4 includes the compatibility wrapper `evaluation/chat.py`. Both `python -m evaluation.chat --help` and `python eval_llm.py --help` exited 0. This is an entry-point check, not GPU inference validation.
- Stage 5 uses the final `code-v3` extend worker (`5bc3e9429a174736f06bc8e1a5411a8ec076181e9b7619e7dfaff3188d2122d2`), identified by `tests-delivery-v3.json` and `commands-v4.json`. The generic v3/v4 source manifests still list the older `code` worker. Run: `architecture-sft-20261126-171fae48`.

The run names and file hashes above identify source bytes independently of archive paths. The local experiment archives and existing reports have not been added by these commits. Their historical test and GPU logs establish provenance only: those are not tests rerun for this recovery. No remote training was modified.

## Verification environment and limits

- macOS arm64; `/Users/mac/base/bin/python`, Python 3.12.13; torch 2.14.0; pytest 9.1.1; transformers 5.17.0.
- Command in each isolated source tree: `python -m pytest -q tests -p no:cacheprovider`. OMP, MKL, OpenBLAS, VECLIB, and NumExpr thread limits were set to 1.
- The first collection attempt failed because the base environment lacked pyarrow. The original failure log was retained. `pyarrow==25.0.1` was then installed into a separate temporary target and supplied using `PYTHONPATH`; the base environment and historical source were not changed.
- Full command output, exit statuses, per-file manifests, original worktree hashes, and commit/tree IDs were retained outside the repository for review.
- CUDA execution and Docker image builds were not performed. Skipped checks cover unavailable CUDA, macOS multi-process TCPStore rendezvous, an external document archive, and an optional local tokenizer. Deprecation warnings from the newer local torch version are retained in the logs.
- `git diff --check` reports the pre-existing user-added blank line at EOF in `.gitignore`. That file was deliberately preserved byte-for-byte rather than reformatted. No other whitespace errors were reported.

## Environment commit

`914de95100ad7039e5f10cb3d74613e08b2b0ab4` preserves the existing Dockerfile edits (nvcr.io image and pyarrow 25.0.1) and `docs/private` ignore rule. The image was reviewed, not built. Machine-specific compose configuration and tokenizer assets remain outside these commits.
