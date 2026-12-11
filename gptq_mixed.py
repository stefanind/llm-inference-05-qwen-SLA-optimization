"""Calibrate packed INT4 MLPs and a tied quantized table with GPTQ."""

import torch
from transformers import AutoTokenizer
from transformers.masking_utils import create_causal_mask

from benchmark_inputs import C4_TRAIN, WIKITEXT_TRAIN, WINDOW_TOKENS, load_fp16, read_c4_tokens, read_tokens
from mixed_precision import (
    MLP_GROUP_SIZE,
    Int8Embedding,
    PackedInt4Embedding,
    PackedInt4Linear,
    TiedQuantizedLMHead,
    symmetric_scales,
)


CALIBRATION_WINDOWS = 64
CALIBRATION_SEED = 0
CALIBRATION_BATCH_SIZE = 4
SOLVER_BLOCK_SIZE = 64
HESSIAN_DAMPING = 0.01
CALIBRATION_SOURCES = {"wikitext": WIKITEXT_TRAIN, "c4": C4_TRAIN}


def activation_hessian(batches):
    """Accumulate 2 * X.T @ X / token_count for a linear projection."""
    hessian = None
    token_count = 0
    for batch in batches:
        inputs = batch.flatten(0, -2).float()
        if hessian is None:
            width = inputs.shape[-1]
            hessian = inputs.new_zeros((width, width))
        hessian.addmm_(inputs.T, inputs)
        token_count += inputs.shape[0]
    return hessian.mul_(2 / token_count)


def factor_inverse_hessian(hessian):
    """Damp the Hessian in place and return the inverse factor and inactive columns."""
    diagonal = hessian.diagonal()
    inactive = diagonal == 0
    diagonal.masked_fill_(inactive, 1.0)
    diagonal.add_(HESSIAN_DAMPING * diagonal.mean())
    lower = torch.linalg.cholesky(hessian)
    inverse = torch.cholesky_inverse(lower)
    return torch.linalg.cholesky(inverse, upper=True), inactive


@torch.no_grad()
def gptq_codes(weight, inverse_factor, inactive, *, group_size, max_integer):
    """Quantize in column order with GPTQ's blocked error compensation."""
    # The transpose keeps each column of weights contiguous during the solve.
    working = weight.T.to(dtype=torch.float32, memory_format=torch.contiguous_format, copy=True)
    columns, rows = working.shape
    working[inactive] = 0

    # A scale group must fit inside a solver block or span whole blocks.
    block_size = SOLVER_BLOCK_SIZE
    if group_size <= 0 or columns % group_size or (group_size % block_size and block_size % group_size):
        raise ValueError("GPTQ group size must divide input width and align with solver blocks")
    codes = torch.empty_like(working, dtype=torch.int8)
    scales = weight.new_empty((rows, columns // group_size, 1), dtype=torch.float16)

    for start in range(0, columns, block_size):
        end = min(start + block_size, columns)
        errors = torch.empty_like(working[start:end])
        for column in range(start, end):
            if column % group_size == 0:
                scale = symmetric_scales(working[column:column + group_size].T, max_integer)
                scales[:, column // group_size] = scale
                scale = scale.squeeze(-1).float()
            values = working[column]
            rounded = (values / scale).round_().clamp_(-max_integer, max_integer)
            codes[column].copy_(rounded)
            # Account for the FP16 rounding used when reconstructing weights at inference.
            reconstructed = (rounded * scale).half().float()
            error = (values - reconstructed) / inverse_factor[column, column]
            errors[column - start] = error
            if column + 1 < end:
                coefficients = inverse_factor[column, column + 1:end, None]
                working[column + 1:end].addcmul_(coefficients, error[None, :], value=-1)
        if end < columns:
            working[end:].addmm_(inverse_factor[start:end, end:].T, errors, alpha=-1)

    return codes.T.contiguous(), scales


def quantize_mlp(layer, hidden_states, attention_kwargs, group_size):
    """Replay one Qwen block, quantizing the down projection after gate and up."""
    residuals = []
    inputs = []
    for batch in hidden_states.split(CALIBRATION_BATCH_SIZE):
        attention, _ = layer.self_attn(layer.input_layernorm(batch), **attention_kwargs)
        residual = batch + attention
        residuals.append(residual)
        inputs.append(layer.post_attention_layernorm(residual))

    mlp = layer.mlp
    factor, inactive = factor_inverse_hessian(activation_hessian(inputs))
    for name in ("gate_proj", "up_proj"):
        projection = getattr(mlp, name)
        quantized = gptq_codes(
            projection.weight, factor, inactive, group_size=group_size, max_integer=7
        )
        setattr(mlp, name, PackedInt4Linear(projection, group_size=group_size, quantized=quantized))

    down_inputs = [mlp.act_fn(mlp.gate_proj(batch)) * mlp.up_proj(batch) for batch in inputs]
    factor, inactive = factor_inverse_hessian(activation_hessian(down_inputs))
    quantized = gptq_codes(
        mlp.down_proj.weight, factor, inactive, group_size=group_size, max_integer=7
    )
    mlp.down_proj = PackedInt4Linear(mlp.down_proj, group_size=group_size, quantized=quantized)
    return torch.cat([residual + mlp.down_proj(batch) for residual, batch in zip(residuals, down_inputs)])


@torch.no_grad()
def quantize_model(
    model, calibration_windows, *, mlp_group_size=MLP_GROUP_SIZE, embedding_group_size=None, embedding_bits=8
):
    """Calibrate a Qwen2 model in place and return its packed runtime model."""
    if calibration_windows.ndim != 2 or calibration_windows.numel() == 0:
        raise ValueError("Expected a nonempty matrix of calibration token IDs")
    if embedding_bits not in (4, 8):
        raise ValueError("The tied embedding supports INT4 and INT8 quantization")

    embedding = model.get_input_embeddings()
    head = model.get_output_embeddings()
    if (
        model.config.model_type != "qwen2"
        or any(kind != "full_attention" for kind in model.config.layer_types)
        or embedding.weight is not head.weight
        or embedding.weight.dtype != torch.float16
    ):
        raise ValueError("Expected FP16 Qwen2 with full attention and a tied embedding and LM head")
    if embedding_group_size is None:
        embedding_group_size = embedding.embedding_dim

    model.eval()
    decoder = model.model
    tokens = calibration_windows.to(embedding.weight.device)
    hidden_states = embedding(tokens)
    position_ids = torch.arange(tokens.shape[1], device=tokens.device).unsqueeze(0)
    attention_kwargs = {
        "attention_mask": create_causal_mask(
            config=model.config,
            inputs_embeds=hidden_states[:1],
            attention_mask=None,
            past_key_values=None,
            position_ids=position_ids,
        ),
        "position_embeddings": decoder.rotary_emb(hidden_states[:1], position_ids),
        "position_ids": position_ids,
    }

    for index, layer in enumerate(decoder.layers, start=1):
        print(f"GPTQ group {mlp_group_size}: calibrating MLP {index}/{len(decoder.layers)}", flush=True)
        hidden_states = quantize_mlp(layer, hidden_states, attention_kwargs, mlp_group_size)

    print(
        f"GPTQ group {embedding_group_size}: calibrating the shared INT{embedding_bits} embedding and LM head",
        flush=True,
    )
    factor, inactive = factor_inverse_hessian(
        activation_hessian(decoder.norm(batch) for batch in hidden_states.split(CALIBRATION_BATCH_SIZE))
    )
    codes, scales = gptq_codes(
        embedding.weight, factor, inactive,
        group_size=embedding_group_size, max_integer=2 ** (embedding_bits - 1) - 1,
    )
    if embedding_bits == 4:
        quantized_embedding = PackedInt4Embedding(
            embedding, group_size=embedding_group_size, quantized=(codes, scales)
        )
    else:
        quantized_embedding = Int8Embedding(
            embedding, group_size=embedding_group_size, quantized=(codes, scales.squeeze(-1))
        )
    model.set_input_embeddings(quantized_embedding)
    model.set_output_embeddings(TiedQuantizedLMHead(quantized_embedding, head.bias))
    return model.eval()


def sample_calibration_windows(tokenizer, *, dataset="wikitext", window_count=CALIBRATION_WINDOWS):
    if window_count < 1:
        raise ValueError("The number of calibration windows must be positive")
    source = CALIBRATION_SOURCES[dataset]
    tokens = read_c4_tokens(tokenizer) if dataset == "c4" else read_tokens(tokenizer, "train")
    count = tokens.numel() // WINDOW_TOKENS
    if count < window_count:
        raise ValueError(f"{source['dataset']} train must supply {window_count} full calibration windows")
    generator = torch.Generator().manual_seed(CALIBRATION_SEED)
    indices = torch.randperm(count, generator=generator)[:window_count]
    return tokens[:count * WINDOW_TOKENS].view(count, WINDOW_TOKENS)[indices]


def load_model(
    *,
    model_id,
    revision,
    device,
    mlp_group_size=MLP_GROUP_SIZE,
    embedding_group_size=None,
    embedding_bits=8,
    calibration_dataset="wikitext",
    calibration_window_count=CALIBRATION_WINDOWS,
):
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    source = CALIBRATION_SOURCES[calibration_dataset]
    print(
        f"GPTQ: sampling {calibration_window_count} calibration windows of {WINDOW_TOKENS} tokens "
        f"from {source['dataset']} train",
        flush=True,
    )
    windows = sample_calibration_windows(tokenizer, dataset=calibration_dataset, window_count=calibration_window_count)
    model = load_fp16(model_id=model_id, revision=revision, device=device)
    model = quantize_model(
        model, windows,
        mlp_group_size=mlp_group_size,
        embedding_group_size=embedding_group_size,
        embedding_bits=embedding_bits,
    )
    model.calibration_metadata = {
        **source,
        "windows": windows.shape[0],
        "window_tokens": windows.shape[1],
        "seed": CALIBRATION_SEED,
    }
    return model


def load_group16(*, model_id, revision, device):
    return load_model(model_id=model_id, revision=revision, device=device, mlp_group_size=16)


def load_mlp16_embedding32_int4(*, model_id, revision, device):
    return load_model(
        model_id=model_id, revision=revision, device=device,
        mlp_group_size=16,
        embedding_group_size=32,
        embedding_bits=4,
    )


def load_mlp16_embedding16_int4(*, model_id, revision, device):
    return load_model(
        model_id=model_id, revision=revision, device=device,
        mlp_group_size=16,
        embedding_group_size=16,
        embedding_bits=4,
    )


def load_group32(*, model_id, revision, device):
    return load_model(model_id=model_id, revision=revision, device=device, mlp_group_size=32)


def load_group32_cal128(*, model_id, revision, device):
    return load_model(
        model_id=model_id, revision=revision, device=device, mlp_group_size=32, calibration_window_count=128
    )


def load_group32_c4(*, model_id, revision, device):
    return load_model(model_id=model_id, revision=revision, device=device, mlp_group_size=32, calibration_dataset="c4")


def load_mlp64_embedding32(*, model_id, revision, device):
    return load_model(
        model_id=model_id, revision=revision, device=device, mlp_group_size=64, embedding_group_size=32
    )
