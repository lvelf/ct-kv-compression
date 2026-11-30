"""Pinned BBH CT-KV objective with genuine online stopping and optional diagnostics.

Each CT update visits all demonstration answers exactly once. A CPU generator
drives the original minibatch shuffle and token dropout. All budgets, including
online stopping, share the predeclared 16-update cosine schedule.
"""
import math
from time import perf_counter

import torch

from bbh_eval import ctkv

CHECKPOINTS = (0, 2, 4, 8, 16)
SCHEDULE_LENGTH = 16


def _clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


def _snapshot(prefix, scope):
    # The frozen tensors never change. Copy only those that a later step can update.
    with torch.no_grad():
        return ctkv.Prefix(tuple(tuple(x.detach().clone() if k in scope else x.detach()
                                       for k, x in zip("kv", pair))
                                 for pair in prefix.layers), prefix.original_length)


def _nbytes(tensor):
    return tensor.numel() * tensor.element_size()


def _finite(value, name):
    if not math.isfinite(value):
        raise ValueError(f"Non-finite {name}: {value}")
    return value


@torch.inference_mode()
def _training_nll(model, prefix, owners, parts):
    """Deterministic per-answer-token training NLL, leave each demo out, no dropout."""
    total = torch.zeros((), dtype=torch.float32, device=owners.device)
    for lo in range(0, len(parts), 2):
        group = parts[lo:lo + 2]
        ix = torch.arange(lo, lo + len(group), device=owners.device)
        visible = owners[None, :] != ix[:, None]
        total += ctkv._answer_loss_sum(model, prefix, group, visible)
    return total.item() / sum(end - question for _, question, end in parts)


def fit_feedback(model, instruction_ids, demos, validation, *, policy="fixed",
                 scope="kv", steps=16, optimizer_seed=0, method="full", budget=1.0,
                 selection_seed=0, min_delta=0.0, patience=1, diagnostic=False,
                 eos_ids=(), newline_ids=()):
    """Return (selected Prefix, metadata). No test questions enter this function.

    policy='fixed' returns the requested step on the shared schedule. With
    diagnostic=True it also measures training/validation NLL at the predefined
    checkpoints, off the adaptation timer. policy='early' checks validation NLL
    during the actual run, stores the best available prefix, and stops after
    'patience' consecutive non-improving checks. All stopping checks and best-
    cache handling count toward the measured online time. Step 0 can be *selected*
    only after a later check establishes that no update helped.
    """
    if policy == "online":
        policy = "early"
    if steps not in CHECKPOINTS or policy not in {"fixed", "early"} or scope not in {"k", "v", "kv"}:
        raise ValueError("Unsupported CT step budget, policy, or update target.")
    if not math.isfinite(min_delta) or min_delta < 0 or not isinstance(patience, int) or patience < 1:
        raise ValueError("Invalid stopping tolerance or patience.")
    if method not in {"full", "random", "answer_attention"} or not (0 < budget <= 1):
        raise ValueError("Unsupported cache selection.")
    if (method == "full") != (budget == 1.0):
        raise ValueError("Use full selection for the complete cache and a selection rule for compression.")
    if not instruction_ids or not demos or ((policy == "early" or diagnostic) and not validation):
        raise ValueError("Missing instruction, demonstrations, or required validation examples.")
    if policy == "early" and diagnostic:
        raise ValueError("Training-set diagnostics run only in the separate fixed-budget comparison.")
    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    model.eval().requires_grad_(False)
    terminators = set(eos_ids) | set(newline_ids)
    parts = [ctkv._targets(demo, terminators) for demo in demos]
    label_count = sum(end - q for _, q, end in parts)
    prefix_ids = list(instruction_ids)
    owner_ids = [-1] * len(prefix_ids)
    for i, (tokens, _, _) in enumerate(parts):
        prefix_ids.extend(tokens)
        owner_ids.extend([i] * len(tokens))
    if len(prefix_ids) + max(end - 1 for _, _, end in parts) > model.config.max_position_embeddings:
        raise ValueError("Training exceeds the pinned model context window.")
    probe_examples = validation if diagnostic or policy == "early" else ()
    for demo in probe_examples:
        _, _, end = ctkv._targets(demo, ())
        if len(prefix_ids) + end - 1 > model.config.max_position_embeddings:
            raise ValueError("Validation exceeds the pinned model context window.")

    # Peak for fixed runs excludes optional diagnostic probes. Online validation
    # and saved copies are included in the online method's peak and time.
    def peak():
        return torch.cuda.max_memory_allocated(device) if cuda else 0

    def reset_peak():
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)

    reset_peak()
    start = _clock(device)
    owners = torch.tensor(owner_ids, device=device, dtype=torch.long)
    with torch.no_grad():
        encoded = torch.tensor([prefix_ids], device=device, dtype=torch.long)
        outputs = model.model(input_ids=encoded, use_cache=True)
        layers = tuple((key.detach(), value.detach()) for key, value in outputs.past_key_values)
        del outputs, encoded
        init_end = _clock(device)
        idx = ctkv._select(model, layers, owners, method, budget, selection_seed, demos, terminators)
        if len(idx) != len(owners):
            layers = tuple((key.index_select(2, idx), value.index_select(2, idx)) for key, value in layers)
            owners = owners.index_select(0, idx)
    selection_end = _clock(device)
    prefix = ctkv.Prefix(layers, len(prefix_ids))
    trainable = [tensor for pair in layers for k, tensor in zip("kv", pair) if k in scope and steps]
    per_step_loss = []
    trace = []
    diagnostic_seconds = validation_seconds = 0.0
    adapt_peak = diagnostics_peak = 0
    best_prefix = None
    best_loss = math.inf
    best_step = 0
    stale = 0
    executed = 0
    gradient_bytes = state_bytes = 0
    reason = "budget_exhausted"

    def check(step):
        nonlocal best_prefix, best_loss, best_step, stale
        nonlocal adapt_peak, diagnostics_peak, diagnostic_seconds, validation_seconds
        if not diagnostic and policy != "early":
            return False
        probe_start = _clock(device)
        if diagnostic:
            adapt_peak = max(adapt_peak, peak())
            reset_peak()
        validation_loss = _finite(ctkv.validation_nll(model, prefix, validation), "validation NLL")
        point = dict(step=step, validation_nll=validation_loss)
        if diagnostic:
            point["train_nll"] = _finite(_training_nll(model, prefix, owners, parts), "training NLL")
            trace.append(point)
            diagnostic_seconds += _clock(device) - probe_start
            diagnostics_peak = max(diagnostics_peak, peak())
            reset_peak()
            return False
        trace.append(point)
        if validation_loss < best_loss - min_delta:
            best_loss, best_step, stale = validation_loss, step, 0
            # If budget is exhausted there can be no future in-place optimizer step.
            del best_prefix
            best_prefix = prefix if step == steps else _snapshot(prefix, scope)
        else:
            stale += 1
        validation_seconds += _clock(device) - probe_start
        return stale >= patience

    check(0)
    if steps:
        for tensor in trainable:
            tensor.requires_grad_(True)
        opt = torch.optim.Adam(trainable, lr=1e-3, foreach=False)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=SCHEDULE_LENGTH)
        rng = torch.Generator(device="cpu").manual_seed(optimizer_seed)
        for step in range(1, steps + 1):
            opt.zero_grad(set_to_none=True)
            order = torch.randperm(len(demos), generator=rng).tolist()
            loss_total = torch.zeros((), dtype=torch.float32, device=device)
            for lo in range(0, len(demos), 2):
                group = order[lo:lo + 2]
                loss = ctkv._loss(model, prefix, owners, group, demos, terminators, rng) / label_count
                loss.backward()
                loss_total += loss.detach()
                del loss
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            if step == 1:
                gradient_bytes = sum(_nbytes(t.grad) for t in trainable if t.grad is not None)
                state_bytes = sum(_nbytes(t) for state in opt.state.values() for t in state.values()
                                  if isinstance(t, torch.Tensor) and t.device == device)
            per_step_loss.append(_finite(loss_total.item(), "update loss"))
            executed = step
            if step in CHECKPOINTS and check(step):
                reason = "no_validation_improvement" if step < steps else "budget_exhausted"
                break
        opt.zero_grad(set_to_none=True)
        del opt, sched
        for tensor in trainable:
            tensor.requires_grad_(False)
    selected_step = best_step if policy == "early" else executed
    selected = best_prefix if policy == "early" else prefix
    elapsed = _clock(device) - start
    adapt_peak = max(adapt_peak, peak())
    kept = [i - len(instruction_ids) for i in idx.tolist() if i >= len(instruction_ids)]
    nbytes = sum(_nbytes(t) for pair in selected.layers for t in pair)
    return selected, dict(
        policy=policy, method=method, budget=budget, train_scope=scope,
        steps_run=executed, selected_step=selected_step, requested_steps=steps,
        schedule_length=SCHEDULE_LENGTH, stop_reason=reason,
        min_delta=min_delta if policy == "early" else None, patience=patience if policy == "early" else None,
        optimizer_seed=optimizer_seed, selection_seed=selection_seed, microbatch=2,
        loss_per_step=per_step_loss, trace=trace,
        prefix_init_seconds=init_end - start, selection_seconds=selection_end - init_end,
        adaptation_seconds=elapsed - diagnostic_seconds, validation_seconds=validation_seconds,
        diagnostic_seconds=diagnostic_seconds, wall_including_diagnostics_seconds=elapsed,
        peak_allocated_bytes=adapt_peak if cuda else None,
        diagnostic_peak_allocated_bytes=diagnostics_peak if cuda and diagnostic else None,
        retained_cache_bytes=nbytes, n_instruction_tokens=len(instruction_ids),
        n_demo_tokens=len(prefix_ids) - len(instruction_ids), n_retained_demo_tokens=len(kept),
        retained_demo_indices=kept, trainable_numel=sum(t.numel() for t in trainable),
        gradient_bytes=gradient_bytes, optimizer_device_state_bytes=state_bytes,
    )
