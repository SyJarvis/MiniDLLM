"""MiniDLLM configuration — a small LLaDA-style masked-diffusion language model."""
from dataclasses import dataclass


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
