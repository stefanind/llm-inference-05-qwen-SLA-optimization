"""Pinned model and dataset inputs for the Qwen benchmark."""

import gzip
import json
from itertools import islice

import torch


MODEL_ID = "Qwen/Qwen2.5-0.5B"
MODEL_REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
DATASET_ID = "Salesforce/wikitext"
DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
DATASET_CONFIG = "wikitext-2-raw-v1"
PROMPT_TOKENS = 512
OUTPUT_TOKENS = 128
WINDOW_TOKENS = 512
TIMED_REQUESTS = 100

WIKITEXT_TRAIN = {
    "dataset": DATASET_ID,
    "config": DATASET_CONFIG,
    "revision": DATASET_REVISION,
    "split": "train",
}
C4_TRAIN = {
    "dataset": "allenai/c4",
    "config": "en",
    "revision": "aa4cb21bdc20c67bec1d96093b307ff3ccc3db08",
    "split": "train",
    "shard": "en/c4-train.00000-of-01024.json.gz",
    "document_limit": 1024,
}


def load_fp16(*, model_id, revision, device):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, dtype=torch.float16, attn_implementation="sdpa"
    )
    return model.to(device)


def read_tokens(tokenizer, split, limit=None):
    from huggingface_hub import hf_hub_download
    from pyarrow.parquet import read_table

    path = hf_hub_download(
        DATASET_ID,
        f"{DATASET_CONFIG}/{split}-00000-of-00001.parquet",
        repo_type="dataset",
        revision=DATASET_REVISION,
    )
    rows = read_table(path, columns=["text"])["text"].to_pylist()
    return encode_text(tokenizer, rows, limit)


def read_c4_tokens(tokenizer):
    """Build a bounded calibration pool from a pinned English training shard."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        C4_TRAIN["dataset"],
        C4_TRAIN["shard"],
        repo_type="dataset",
        revision=C4_TRAIN["revision"],
    )
    with gzip.open(path, "rt", encoding="utf-8") as source:
        rows = [json.loads(line)["text"] for line in islice(source, C4_TRAIN["document_limit"])]
    return encode_text(tokenizer, rows)


def encode_text(tokenizer, rows, limit=None):
    options = {} if limit is None else {"truncation": True, "max_length": limit}
    ids = tokenizer.encode("\n".join(rows), add_special_tokens=False, verbose=False, **options)
    return torch.tensor(ids, dtype=torch.long)
