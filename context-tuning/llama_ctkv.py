"""Dense Llama CT-KV adapted from the BBH kit's bbh_eval/ctkv.py (Transformers 4.47.1)."""
from contextlib import contextmanager
from dataclasses import dataclass
import time

import torch
from torch.nn import functional as F
from transformers.cache_utils import DynamicCache


@dataclass
class Prefix:
    layers: tuple
    original_length: int


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@contextmanager
def measure(device, output):
    synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    yield
    synchronize(device)
    output["wall_seconds"] = time.perf_counter() - start
    if device.type == "cuda":
        output["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        output["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)


def _tensor(values, device):
    return torch.tensor(values, device=device, dtype=torch.long)


def _cache(layers, batch):
    # Llama mutates the wrapper on every forward. The original tensors are shared.
    return DynamicCache.from_legacy_cache(tuple(
        (key.expand(batch, -1, -1, -1), value.expand(batch, -1, -1, -1))
        for key, value in layers
    ))


def _forward(model, prefix, ids, mask):
    offset = prefix.original_length if prefix is not None else 0
    positions = torch.arange(offset, offset + ids.shape[1], device=ids.device)
    return model.model(
        input_ids=ids, attention_mask=mask,
        past_key_values=_cache(prefix.layers, ids.shape[0]) if prefix is not None else None,
        position_ids=positions[None, :].expand_as(ids), use_cache=prefix is not None,
        return_dict=True,
    ).last_hidden_state


@torch.no_grad()
def construct_prefix(model, tokens):
    device = next(model.parameters()).device
    output = model.model(input_ids=_tensor(tokens, device)[None, :], use_cache=True, return_dict=True)
    return Prefix(tuple((k.detach(), v.detach()) for k, v in output.past_key_values), len(tokens))


def answer_losses(model, prefix, parts, visible=None):
    """One vector of FP32 token losses per candidate, in input order."""
    device = next(model.parameters()).device
    longest = max(end - 1 for _, _, end in parts)
    offset = prefix.original_length if prefix is not None else 0
    if offset + longest > model.config.max_position_embeddings:
        raise ValueError("Prefix and query exceed model context")
    ids = torch.zeros((len(parts), longest), dtype=torch.long, device=device)
    query_mask = torch.zeros_like(ids, dtype=torch.bool)
    select = torch.zeros_like(query_mask)
    targets, lengths = [], []
    for row, (tokens, start, end) in enumerate(parts):
        ids[row, :end - 1] = _tensor(tokens[:end - 1], device)
        query_mask[row, :end - 1] = True
        select[row, start - 1:end - 1] = True
        targets.extend(tokens[start:end])
        lengths.append(end - start)
    if prefix is not None:
        if visible is None:
            visible = torch.ones((len(parts), prefix.layers[0][0].shape[2]),
                                 dtype=torch.bool, device=device)
        query_mask = torch.cat((visible, query_mask), dim=1)
    hidden = _forward(model, prefix, ids, query_mask)
    logits = model.lm_head(hidden[select])
    return F.cross_entropy(logits.float(), _tensor(targets, device), reduction="none").split(lengths)


def training_mask(owner, group, rng, dropout):
    visible = owner[None, :] != _tensor(group, owner.device)[:, None]
    # BOS has no owner and serves as a stable, unmasked prefix anchor.
    keep = torch.rand(visible.shape, generator=rng, device=owner.device) >= dropout
    return visible & (keep | (owner[None, :] < 0))


def adapt(model, prefix, demos, owner, settings, seed, *, profile=False):
    """Optimize both sides of the full KV cache, using all demos once per update."""
    device = next(model.parameters()).device
    microbatch = settings["microbatch_size"]
    if len(demos) != microbatch * settings["gradient_accumulation"]:
        raise ValueError("Demonstration count must equal microbatch size × gradient accumulation")
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("CT-KV requires a frozen model in evaluation mode")
    if model.is_gradient_checkpointing:
        raise ValueError("This cache path requires gradient checkpointing disabled")
    stats = {}
    phase_seconds = dict(forward=0.0, backward=0.0, optimizer=0.0)
    sync_seconds = 0.0

    @contextmanager
    def phase(name):
        nonlocal sync_seconds
        if not profile:
            yield
            return
        start = time.perf_counter()
        synchronize(device)
        sync_seconds += time.perf_counter() - start
        start = time.perf_counter()
        yield
        synchronize(device)
        phase_seconds[name] += time.perf_counter() - start

    with measure(device, stats):
        layers = tuple(tuple(tensor.detach().requires_grad_(True) for tensor in pair)
                       for pair in prefix.layers)
        tuned = Prefix(layers, prefix.original_length)
        params = [tensor for pair in layers for tensor in pair]
        optimizer = torch.optim.Adam(params, lr=settings["learning_rate"], foreach=False)
        steps = settings["optimization_steps"]
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
        order_rng = torch.Generator().manual_seed(seed)
        mask_rng = torch.Generator(device=device).manual_seed(seed)
        owner = _tensor(owner, device)
        labels_per_step = sum(end - start for _, start, end in demos)
        history = []
        for _ in range(steps):
            order = torch.randperm(len(demos), generator=order_rng).tolist()
            total = torch.zeros((), device=device)
            for begin in range(0, len(demos), microbatch):
                group = order[begin:begin + microbatch]
                visible = training_mask(owner, group, mask_rng, settings["token_dropout"])
                with phase("forward"):
                    losses = answer_losses(model, tuned, [demos[i] for i in group], visible)
                    loss = torch.cat(losses).sum() / labels_per_step
                with phase("backward"):
                    loss.backward()
                total += loss.detach()
                del losses, loss
            with phase("optimizer"):
                if settings["gradient_clip_norm"] is not None:
                    torch.nn.utils.clip_grad_norm_(params, settings["gradient_clip_norm"])
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            history.append(total)
        del optimizer, scheduler
        for tensor in params:
            tensor.requires_grad_(False)
    losses = torch.stack(history)
    if not torch.isfinite(losses).all() or not all(torch.isfinite(t).all() for t in params):
        raise ValueError("Non-finite CT-KV loss or cache")
    stats.update(optimizer_steps=steps, backward_calls=steps * settings["gradient_accumulation"],
                 loss_per_step=losses.tolist())
    if profile:
        stats.update(phase_seconds=phase_seconds, pre_phase_sync_wall_seconds=sync_seconds)
    return tuned, stats
