"""MiniDLLM configuration — a small LLaDA-style masked-diffusion language model."""
from dataclasses import dataclass
import json
from pathlib import Path


QWEN3_VOCAB_SIZE = 151669  # Tokenizer vocabulary, excluding the diffusion MASK.
QWEN3_EOT_ID = 151643
QWEN3_CHAT_EOS_ID = 151645
QWEN3_CONFIG_NAME = "minidllm_0.3b_qwentk"
QWEN3_MODEL_VERSION = "v4-packed-0.3b-qwentk"
# MiniDLLM tokenizer_sha and MindLM tokenizer_fingerprint use different protocols.
QWEN3_TOKENIZER_SHA256 = "9635621108b138306cbc7077996c0690653e9cc313f3d8a2829a09ac13ad9669"
QWEN3_INDEXED_SHA256 = "54bb02c1a606dc0e7a5137a38837788d17dbeb61948a71be6b32d475070c7985"


@dataclass
class MiniDLLMConfig:
    # Architecture
    vocab_size: int = 6401            # 6400 BPE + 1 mask token
    mask_token_id: int = 6400
    d_model: int = 768
    n_layers: int = 8
    n_heads: int = 8
    head_dim: int = 96
    max_seq_len: int = 384
    dropout: float = 0.0
    norm_eps: float = 1e-6
    use_qk_norm: bool = True
    partial_rotary_factor: float = 0.5
    tie_word_embeddings: bool = False

    # Data / tokenizer
    tokenizer_path: str = "/mnt/data2/reexen_datasets/llm_training/MindDiffLLM/mindlm_tokenizer"
    data_path: str = "/mnt/data2/reexen_datasets/llm_training/minimind_orig/pretrain_t2t.jsonl"

    # Diffusion (masking schedule)
    mask_schedule: str = "linear"     # linear | cosine

    # Training
    batch_size: int = 16
    max_steps: int = 300
    lr: float = 3e-4
    warmup_steps: int = 20
    grad_clip: float = 1.0
    weight_decay: float = 0.01
    log_every: int = 10
    eval_every: int = 100
    seed: int = 0
    device: str = "mps"               # auto-detect if "auto"

    # Checkpoints
    out_dir: str = "out"
    pretrain_ckpt: str = "out/pretrain.pt"

    def __post_init__(self):
        if self.device == "auto":
            import torch
            self.device = "cuda" if torch.cuda.is_available() else (
                "mps" if torch.backends.mps.is_available() else "cpu")


def config_800m(device="cpu"):
    cfg = MiniDLLMConfig(device=device)
    cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.head_dim = 1280, 24, 10, 128
    cfg.ffn_hidden_dim = 5120
    return cfg


@dataclass(kw_only=True)
class _Qwen3Config(MiniDLLMConfig):
    n_kv_heads: int
    ffn_hidden_dim: int
    rope_theta: float
    block_time_mode: str
    init_scheme: str
    time_hidden_dim: int


def config_0_3b_qwentk(device="cpu"):
    """MindLM 0.3B backbone dimensions with Qwen3 tokens and one diffusion MASK."""
    path = Path(__file__).resolve().parents[1] / "config" / f"{QWEN3_CONFIG_NAME}.json"
    return _Qwen3Config(device=device, data_path="", **json.loads(path.read_text(encoding="utf-8")))


def qwentk_model_config(cfg):
    """Architecture fields shared by the Qwen3 V4 checkpoint writer and evaluator."""
    keys = ("vocab_size", "mask_token_id", "d_model", "n_layers", "n_heads", "n_kv_heads",
            "head_dim", "ffn_hidden_dim", "max_seq_len", "dropout", "norm_eps", "rope_theta",
            "use_qk_norm", "partial_rotary_factor", "tie_word_embeddings", "block_time_mode",
            "init_scheme", "time_hidden_dim")
    return {key: getattr(cfg, key) for key in keys}
