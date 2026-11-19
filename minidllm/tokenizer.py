"""MindLM BPE tokenizer used to prepare the pretraining corpus."""

from transformers import AutoTokenizer


class MiniDLLMData:
    def __init__(self, config):
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(
            config.tokenizer_path, trust_remote_code=True)
        self.mask_id = config.mask_token_id

    def encode(self, text, max_len=None):
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if max_len is not None:
            ids = ids[:max_len]
        return ids

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=True)
