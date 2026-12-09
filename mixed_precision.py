"""Weight-only round-to-nearest quantization for Qwen2.5-0.5B."""

import torch
from torch import nn
from torch.nn import functional as F

from benchmark_inputs import load_fp16


MLP_GROUP_SIZE = 64
MIN_FP16_SCALE = 2.0**-24


def symmetric_scales(values, max_integer):
    scales = values.abs().amax(dim=-1, keepdim=True) / max_integer
    return scales.clamp_min_(MIN_FP16_SCALE).half()


def quantize_symmetric(groups, max_integer):
    """Quantize the last dimension of each group using its stored FP16 scale."""
    values = groups.detach().float()
    scales = symmetric_scales(values, max_integer)
    codes = (values / scales.float()).round_().clamp_(-max_integer, max_integer)
    return codes.to(torch.int8), scales


class PackedInt4Linear(nn.Module):
    def __init__(self, linear, *, group_size=MLP_GROUP_SIZE, quantized=None):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.group_size = group_size
        if group_size <= 0 or group_size % 2 or self.in_features % group_size:
            raise ValueError("INT4 group size must be a positive even divisor of the input width")

        if quantized is None:
            groups = linear.weight.reshape(self.out_features, -1, group_size)
            quantized = quantize_symmetric(groups, max_integer=7)
        codes, scales = quantized
        if scales.shape != (self.out_features, self.in_features // group_size, 1):
            raise ValueError("INT4 scales do not match the configured group size")
        nibbles = codes.view(self.out_features, -1).to(torch.uint8) & 0x0F
        # Each byte contains two signed, two's-complement INT4 values.
        packed = nibbles[:, 0::2] | (nibbles[:, 1::2] << 4)
        self.register_buffer("packed_weight", packed)
        self.register_buffer("scales", scales)
        self.register_buffer("bias", linear.bias.detach() if linear.bias is not None else None)

    def forward(self, inputs):
        low = self.packed_weight & 0x0F
        high = self.packed_weight >> 4
        nibbles = torch.stack((low, high), dim=-1)
        codes = (nibbles ^ 8).to(torch.int8).sub_(8)
        groups = codes.reshape(self.out_features, -1, self.group_size)
        weight = groups.to(self.scales.dtype).mul_(self.scales)
        return F.linear(inputs, weight.view(self.out_features, self.in_features), self.bias)


class Int8Embedding(nn.Module):
    def __init__(self, embedding, *, group_size=None, quantized=None):
        super().__init__()
        self.num_embeddings = embedding.num_embeddings
        self.embedding_dim = embedding.embedding_dim
        self.group_size = self.embedding_dim if group_size is None else group_size
        if self.group_size <= 0 or self.embedding_dim % self.group_size:
            raise ValueError("INT8 group size must be a positive divisor of the embedding width")

        if quantized is None:
            groups = embedding.weight.unflatten(-1, (-1, self.group_size))
            codes, scales = quantize_symmetric(groups, max_integer=127)
            weight = codes.flatten(-2)
            scales = scales.squeeze(-1)
        else:
            weight, scales = quantized
        scale_shape = (self.num_embeddings, self.embedding_dim // self.group_size)
        if weight.shape != embedding.weight.shape or scales.shape != scale_shape:
            raise ValueError("INT8 weights and scales do not match the configured embedding groups")
        self.register_buffer("weight", weight)
        self.register_buffer("scales", scales)

    def dequantize(self, codes, scales):
        groups = codes.unflatten(-1, (-1, self.group_size)).to(scales.dtype)
        return groups.mul_(scales.unsqueeze(-1)).flatten(-2)

    def forward(self, input_ids):
        return self.dequantize(self.weight[input_ids], self.scales[input_ids])


class Int8LMHead(nn.Module):
    def __init__(self, embedding, bias):
        super().__init__()
        self.embedding = embedding
        self.register_buffer("bias", bias.detach() if bias is not None else None)

    def forward(self, hidden_states):
        weight = self.embedding.dequantize(self.embedding.weight, self.embedding.scales)
        return F.linear(hidden_states, weight, self.bias)


@torch.no_grad()
def quantize_model(model):
    """Replace Qwen's MLP projections and tied embedding/head in place."""
    embedding = model.get_input_embeddings()
    head = model.get_output_embeddings()
    if model.config.model_type != "qwen2" or embedding.weight is not head.weight:
        raise ValueError("Expected an FP16 Qwen2 model with tied embedding and LM head weights")
    if embedding.weight.dtype != torch.float16:
        raise ValueError("Load the model in FP16 before quantizing")

    for layer in model.model.layers:
        for name in ("gate_proj", "up_proj", "down_proj"):
            projection = getattr(layer.mlp, name)
            setattr(layer.mlp, name, PackedInt4Linear(projection))

    int8_embedding = Int8Embedding(embedding)
    model.set_input_embeddings(int8_embedding)
    model.set_output_embeddings(Int8LMHead(int8_embedding, head.bias))
    return model


def load_model(*, model_id, revision, device):
    model = load_fp16(model_id=model_id, revision=revision, device=device)
    return quantize_model(model).eval()
