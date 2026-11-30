"""Experiment reconstruction of Lu et al., Context Tuning, Sec. 4.2, Appendix C.

Equation 5 trains on the target answer with the other demonstrations in permuted
order. The reference reports TTT rank 64, LR 1e-4, batch size 5 for BBH, Adam,
cosine decay, checkpointing and 8 TTT steps. The experiment controls budgets
separately. We use alpha=64, no adapter dropout, and Q/V/O + three MLP projections.
This selection matches Table 9's 157,286k BBH parameter count; it and the local
prompt/scorer are implementation choices, so these are local TTT results. LoRA
master parameters and Adam states use FP32; the matmuls use the backbone dtype.
"""

from contextlib import contextmanager
import hashlib
import math
import random
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

RANK = 64
ALPHA = 64
LORA_LR = 1e-4
EFFECTIVE_BATCH = 5
TARGET_MODULES = ("q_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class _LoRA(nn.Module):
    def __init__(self, base, generator):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError("TTT requires an unquantized Llama Linear projection.")
        self.base = base
        device = base.weight.device
        self.a = nn.Parameter(torch.empty(RANK, base.in_features, device=device, dtype=torch.float32))
        self.b = nn.Parameter(torch.zeros(base.out_features, RANK, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5), generator=generator)

    def forward(self, x):
        projected = F.linear(x, self.a.to(dtype=x.dtype))
        residual = F.linear(projected, self.b.to(dtype=x.dtype))
        return self.base(x) + residual * (ALPHA / RANK)


def _sequence(instruction, demos, order, target):
    """Build C-minus-i, x-i, y-i; never place the target demo in the prefix."""
    prefix = list(instruction)
    for idx in order:
        if idx != target:
            prefix.extend(demos[idx][0])
    tokens, begin, end = demos[target]
    if not 1 <= begin < end <= len(tokens):
        raise ValueError("Invalid answer span for TTT.")
    start = len(prefix) + begin
    return prefix + list(tokens[:end - 1]), start - 1, list(tokens[begin:end])


def _loss_sum(model, examples, device):
    # Pad on the right; only the selected hidden states need vocabulary logits.
    max_len = max(len(ids) for ids, _, _ in examples)
    if max_len > model.config.max_position_embeddings:
        raise ValueError("Permuted TTT input exceeds the pinned model context.")
    ids = torch.zeros((len(examples), max_len), dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    batch, positions, labels = [], [], []
    for i, (row, start, answer) in enumerate(examples):
        ids[i, :len(row)] = torch.tensor(row, dtype=torch.long, device=device)
        mask[i, :len(row)] = 1
        batch.extend([i] * len(answer))
        positions.extend(range(start, start + len(answer)))
        labels.extend(answer)
    outputs = model.model(input_ids=ids, attention_mask=mask, use_cache=False, return_dict=True)
    hidden = outputs.last_hidden_state[batch, positions]
    logits = model.lm_head(hidden).float()
    return F.cross_entropy(logits, torch.tensor(labels, dtype=torch.long, device=device), reduction="sum")


def _train(model, instruction, demos, params, device, steps, seed, microbatch):
    # Each step uses up to five different target demonstrations. Context order is
    # freshly permuted at every step. Cycled target permutations cover all demos.
    if not demos or not instruction:
        raise ValueError("TTT needs a task instruction and at least one demonstration.")
    batch_size = min(EFFECTIVE_BATCH, len(demos))
    rng = random.Random(seed)
    opt = torch.optim.Adam(params, lr=LORA_LR, foreach=False)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    losses, remaining = [], []
    for _ in range(steps):
        if not remaining:
            remaining = list(range(len(demos)))
            rng.shuffle(remaining)
        targets = remaining[:batch_size]
        del remaining[:len(targets)]
        order = list(range(len(demos)))
        rng.shuffle(order)
        examples = [_sequence(instruction, demos, order, i) for i in targets]
        denom = sum(len(answer) for _, _, answer in examples)
        opt.zero_grad(set_to_none=True)
        nll = torch.zeros((), dtype=torch.float32, device=device)
        for start in range(0, len(examples), microbatch):
            loss = _loss_sum(model, examples[start:start + microbatch], device) / denom
            loss.backward()
            nll += loss.detach()
        torch.nn.utils.clip_grad_norm_(params, max_norm=1., error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        losses.append(nll.item())
    opt.zero_grad(set_to_none=True)
    return losses


def _fingerprint(params):
    """Check paired endpoints using sampled entries of every LoRA matrix."""
    digest = hashlib.sha256()
    probes = []
    for tensor in params:
        flat = tensor.detach().view(-1)
        n = min(32, flat.numel())
        for start in (0, (flat.numel() - n) // 2, flat.numel() - n):
            probes.append(flat[start:start + n])
    digest.update(torch.cat(probes).float().cpu().numpy().tobytes())
    return digest.hexdigest()


@contextmanager
def fit_ttt(model, instruction_ids, demos, *, steps, optimizer_seed=0, microbatch=5):
    """Yield a frozen TTT-adapted model and a profile, then restore the base.

    Only the registered demos enter the optimizer. No validation or test data
    are accepted. The zero-budget arm yields the untouched frozen base. The
    adapted model must stay inside this context through cache fitting and scoring.
    Each positive budget uses a separately initialized cosine schedule.
    """
    if not isinstance(steps, int) or steps < 0 or not isinstance(microbatch, int) or microbatch < 1:
        raise ValueError("TTT budget must be nonnegative and microbatch must be positive.")
    if getattr(model.config, "pretraining_tp", 1) != 1:
        raise ValueError("This LoRA implementation requires pretraining_tp=1.")
    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    old_training = model.training
    old_grad = [(p, p.requires_grad) for p in model.parameters()]
    old_checkpoint = model.is_gradient_checkpointing
    if old_checkpoint:
        raise ValueError("Start TTT with gradient checkpointing disabled; TTT manages it for this job.")
    replacements, params = [], []
    profile = dict(ttt_steps=steps, ttt_optimizer_seed=optimizer_seed, ttt_seconds=0.,
                   ttt_peak_bytes=None, ttt_trainable_numel=0, ttt_losses=[],
                   ttt_rank=RANK, ttt_alpha=ALPHA, ttt_lr=LORA_LR,
                   ttt_effective_batch=min(EFFECTIVE_BATCH, len(demos)),
                   ttt_microbatch=microbatch, ttt_targets=list(TARGET_MODULES),
                   ttt_fingerprint="base")
    try:
        model.requires_grad_(False)
        if steps:
            if cuda:
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            started = perf_counter()
            gen = torch.Generator(device=device).manual_seed(optimizer_seed)
            for layer in model.model.layers:
                for name in TARGET_MODULES:
                    parent = layer.self_attn if name in TARGET_MODULES[:3] else layer.mlp
                    base = getattr(parent, name)
                    adapter = _LoRA(base, gen)
                    replacements.append((parent, name, base))
                    setattr(parent, name, adapter)
                    params.extend((adapter.a, adapter.b))
            if not params:
                raise ValueError("No Llama layers were available for TTT.")
            model.train()
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            # The pinned Llama has zero attention dropout; the local generators
            # above control all randomized operations in the reference setting.
            if getattr(model.config, "attention_dropout", 0.) != 0.:
                raise ValueError("TTT reproducibility requires the pinned zero-attention-dropout model.")
            with torch.enable_grad():
                losses = _train(model, instruction_ids, demos, params, device, steps, optimizer_seed, microbatch)
            model.gradient_checkpointing_disable()
            model.requires_grad_(False).eval()
            if cuda:
                torch.cuda.synchronize(device)
                profile["ttt_peak_bytes"] = int(torch.cuda.max_memory_allocated(device))
            profile["ttt_seconds"] = perf_counter() - started
            profile["ttt_trainable_numel"] = sum(p.numel() for p in params)
            profile["ttt_losses"] = losses
            profile["ttt_fingerprint"] = _fingerprint(params)
        model.eval()
        yield model, profile
    finally:
        if model.is_gradient_checkpointing:
            model.gradient_checkpointing_disable()
        for parent, name, base in reversed(replacements):
            setattr(parent, name, base)
        for param, flag in old_grad:
            param.requires_grad_(flag)
        model.train(old_training)
