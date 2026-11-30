"""Re-evaluate both CT endpoints from a single frozen TTT fit for each failed 11/30 pair."""
import argparse
import fcntl
import hashlib
import json
import platform
import re
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

ORIGINAL_SOURCE_SHA256 = 'd2588ec27367f08e5049d1c934a5b469c5f714c0794399e453f2bf984af2643a'


@dataclass
class Pair:
    name: str
    jobs: tuple
    prefix_hash: str
    original_fingerprints: tuple
    smoke: bool = False


def repair_hash():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def plan(original):
    from design import build_jobs
    from run import read_completed, source_signature

    if source_signature() != ORIGINAL_SOURCE_SHA256:
        raise ValueError('The original experiment source does not match the uploaded 11/30 release.')
    groups = defaultdict(dict)
    for job in build_jobs('ttt'):
        if job['ttt_steps'] > 0:
            key = (job['task'], job['demo_seed'], job['shots'], job['ttt_steps'])
            groups[key][job['updates']] = job
    if len(groups) != 54:
        raise ValueError('Expected 54 positive-budget TTT pairs.')
    result = []
    for (task, seed, shots, ttt_steps), arms in sorted(groups.items()):
        control, tuned = arms[0], arms[8]
        allowed = {'arm', 'updates', 'id', 'policy', 'method'}
        if any(control[k] != tuned[k] for k in control if k not in allowed):
            raise ValueError(f'Incompatible paired jobs for {control["id"]}')
        metrics = [read_completed(original / 'runs' / job['id'], job, ORIGINAL_SOURCE_SHA256)
                   for job in (control, tuned)]
        if any(m is None for m in metrics):
            raise ValueError(f'Missing original endpoint for {control["id"]}')
        first, second = metrics
        fps = (first['ttt_fingerprint'], second['ttt_fingerprint'])
        if any(not re.fullmatch('[0-9a-f]{64}', fp) for fp in fps):
            raise ValueError(f'Missing original adapter fingerprint for {control["id"]}')
        if first['prompt_prefix_sha256'] != second['prompt_prefix_sha256']:
            raise ValueError(f'Original prompt mismatch for {control["id"]}')
        expected_mismatch = task == 'date_understanding' or (task == 'boolean_expressions' and shots == 20)
        if expected_mismatch != (fps[0] != fps[1]):
            raise ValueError(f'Original fingerprint pattern differs from the 11/30 archive for {control["id"]}')
        if expected_mismatch:
            name = f'{task}-s{seed}-k{shots}-ttt{ttt_steps}'
            result.append(Pair(name, (control, tuned), first['prompt_prefix_sha256'], fps))
    if len(result) != 36:
        raise ValueError(f'Expected exactly 36 failed original pairs, found {len(result)}')
    return result


def smoke_pair(pairs):
    # Use a long 20-shot Date prompt, full effective TTT batch and the same two evaluation branches.
    pair = next(p for p in pairs if p.name == 'date_understanding-s0-k20-ttt4')
    jobs = tuple({**j, 'id': 'smoke-' + j['id'], 'test_ids': j['test_ids'][:2],
                  'smoke': True, 'ttt_steps': 1, 'updates': min(j['updates'], 2),
                  'arm': f"ttt1_ct{min(j['updates'], 2)}"} for j in pair.jobs)
    return Pair('smoke-' + pair.name, jobs, pair.prefix_hash, pair.original_fingerprints, True)


def adapter_hash(model):
    """Digest every FP32 LoRA element, in explicitly named order, outside all endpoint timers."""
    from ttt import TARGET_MODULES
    digest = hashlib.sha256()
    for index, layer in enumerate(model.model.layers):
        for name in TARGET_MODULES:
            parent = layer.self_attn if name in TARGET_MODULES[:3] else layer.mlp
            projection = getattr(parent, name)
            for part in ('a', 'b'):
                tensor = getattr(projection, part)
                if tensor.requires_grad or str(tensor.dtype) != 'torch.float32':
                    raise ValueError(f'Expected a frozen FP32 adapter at {index}/{name}/{part}')
                layout = f'{index}/{name}/{part}/{tuple(tensor.shape)}/{tensor.dtype}\n'
                digest.update(layout.encode('ascii'))
                cpu_array = tensor.detach().to('cpu').contiguous().numpy()
                digest.update(memoryview(cpu_array).cast('B'))
    return digest.hexdigest()


def score_endpoint(pair, job, model, tok, prepared, ttt_stats, adapter_digest, output, release):
    import torch
    import transformers
    from adapt import fit_feedback
    from run import encoded_json, evaluate, fingerprint

    inst, demos, stop, _, _, test, meta = prepared
    eos = model.generation_config.eos_token_id
    ends = [] if eos is None else [eos] if isinstance(eos, int) else list(eos)
    newline = tok.encode('\n', add_special_tokens=False) + tok.encode('\n\n', add_special_tokens=False)
    cache, ct = fit_feedback(model, inst, demos, stop, policy='fixed', scope=job['scope'],
            steps=job['updates'], optimizer_seed=job['optimizer_seed'], method='full', budget=job['budget'],
            selection_seed=job['selection_seed'], eos_ids=ends, newline_ids=newline, diagnostic=False)
    device = next(model.parameters()).device
    cuda = device.type == 'cuda'
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    rows = evaluate(model, tok, cache, job['task'], test, meta['max_new_tokens'])
    if cuda:
        torch.cuda.synchronize(device)
    inference_seconds = perf_counter() - started
    peak = torch.cuda.max_memory_allocated(device) if cuda else None
    del cache
    raw = b''.join(encoded_json(row) for row in rows)
    correct = sum(row['exact_match'] for row in rows)
    metrics = {**ttt_stats, **ct, **meta, **job, 'n_scored': len(rows), 'n_correct': correct,
               'accuracy': correct / len(rows), 'n_invalid': sum(row['valid_format'] is False for row in rows),
               'ttt_seconds': ttt_stats['ttt_seconds'], 'ct_seconds': ct['adaptation_seconds'],
               'adaptation_seconds': ttt_stats['ttt_seconds'] + ct['adaptation_seconds'],
               'adaptation_peak_allocated_bytes': max(ttt_stats['ttt_peak_bytes'], ct['peak_allocated_bytes']) if cuda else None,
               'inference_seconds': inference_seconds, 'inference_peak_bytes': peak,
               'source_sha256': ORIGINAL_SOURCE_SHA256, 'job_sha256': fingerprint(job),
               'repair_source_sha256': release, 'paired_adapter_sha256': adapter_digest, 'pair_id': pair.name,
               'predictions_sha256': hashlib.sha256(raw).hexdigest(), 'audit_predictions_sha256': None,
               'status': 'complete', 'torch': str(torch.__version__), 'transformers': transformers.__version__,
               'python': platform.python_version(), 'cuda': torch.version.cuda, 'dtype': str(next(model.parameters()).dtype),
               'gpu': torch.cuda.get_device_name(device) if cuda else None,
               'gpu_total_bytes': torch.cuda.get_device_properties(device).total_memory if cuda else None}
    output.mkdir()
    (output / 'predictions.jsonl').write_bytes(raw)
    (output / 'metrics.json').write_bytes(encoded_json(metrics))


def run_pair(pair, model, tokenizer, output, release):
    from run import prepare, encoded_json
    from ttt import fit_ttt

    control, tuned = pair.jobs
    prepared = prepare(control, tokenizer, model.config.max_position_embeddings)
    if prepared[-1]['prompt_prefix_sha256'] != pair.prefix_hash:
        raise ValueError(f'Original prompt differs for {pair.name}')
    inst, demos = prepared[:2]
    # One adapter stays attached and frozen while both arms build separate demonstration caches.
    with fit_ttt(model, inst, demos, steps=control['ttt_steps'], optimizer_seed=control['optimizer_seed']) as (adapted, stats):
        before = adapter_hash(adapted)
        checks = {'before_ct0': before}
        for job, checkpoint in ((control, 'after_ct0'), (tuned, 'after_ct8')):
            score_endpoint(pair, job, adapted, tokenizer, prepared, stats, before, output / job['id'], release)
            checks[checkpoint] = adapter_hash(adapted)
            if checks[checkpoint] != before:
                raise ValueError(f'Frozen adapter changed during {job["id"]}')
    metadata = {'pair_id': pair.name, 'job_ids': [j['id'] for j in pair.jobs], 'smoke': pair.smoke,
                'ttt_fit_count': 1, 'ttt_steps': control['ttt_steps'], 'ct_steps': [j['updates'] for j in pair.jobs],
                'ttt_seconds_shared': stats['ttt_seconds'], 'adapter_sha256': before,
                'adapter_checkpoints': checks, 'sampled_adapter_fingerprint': stats['ttt_fingerprint'],
                'original_sampled_fingerprints': list(pair.original_fingerprints),
                'original_source_sha256': ORIGINAL_SOURCE_SHA256, 'repair_source_sha256': release}
    (output / 'pair.json').write_bytes(encoded_json(metadata))


def completed(pair, path, release):
    from run import read_completed
    if not path.exists():
        return False
    data = json.loads((path / 'pair.json').read_bytes())
    expected = {'pair_id': pair.name, 'job_ids': [j['id'] for j in pair.jobs], 'smoke': pair.smoke,
                'ttt_fit_count': 1, 'ttt_steps': pair.jobs[0]['ttt_steps'], 'ct_steps': [j['updates'] for j in pair.jobs],
                'original_source_sha256': ORIGINAL_SOURCE_SHA256, 'repair_source_sha256': release,
                'original_sampled_fingerprints': list(pair.original_fingerprints)}
    digest = data['adapter_sha256']
    if (any(data[k] != v for k, v in expected.items()) or not re.fullmatch('[0-9a-f]{64}', digest)
            or data['adapter_checkpoints'] != dict.fromkeys(('before_ct0', 'after_ct0', 'after_ct8'), digest)):
        raise ValueError(f'Invalid pair provenance/digest at {path}')
    metrics = [read_completed(path / j['id'], j, ORIGINAL_SOURCE_SHA256) for j in pair.jobs]
    for j, m in zip(pair.jobs, metrics):
        if (m is None or m['paired_adapter_sha256'] != digest or m['pair_id'] != pair.name
                or m['prompt_prefix_sha256'] != pair.prefix_hash or m['repair_source_sha256'] != release
                or m['steps_run'] != j['updates'] or m['selected_step'] != j['updates']
                or m['ttt_fingerprint'] != data['sampled_adapter_fingerprint']
                or m['ttt_seconds'] != data['ttt_seconds_shared'] or len(m['ttt_losses']) != j['ttt_steps']):
            raise ValueError(f'Invalid paired endpoint at {path / j["id"]}')
    if metrics[0]['ttt_losses'] != metrics[1]['ttt_losses']:
        raise ValueError(f'Different TTT fit traces at {path}')
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--original-results', type=Path)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--smoke', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--status', action='store_true')
    mode.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    source = args.source.resolve()
    original = (args.original_results or source / 'results').resolve()
    output = args.output.resolve()
    if original == output or original in output.parents or output in original.parents:
        parser.error('Use a separate repair output directory outside the original results.')
    sys.path.insert(0, str(source))
    from run import load_tokenizer, preflight, warm_up

    pairs = plan(original)
    if args.smoke:
        pairs = [smoke_pair(pairs)]
    base = output / 'smoke' if args.smoke else output
    runs = base / 'pairs'
    release = repair_hash()
    if args.status:
        n = sum(completed(p, runs / p.name, release) for p in pairs)
        print(f'{n}/{len(pairs)} complete pairs; {len(pairs)-n} remaining.', flush=True)
        return
    if args.model is None:
        parser.error('Provide --model with the pinned local model snapshot.')
    if args.preflight:
        tokenizer, limit = load_tokenizer(args.model)
        preflight([j for p in pairs for j in p.jobs], tokenizer, limit)
        return
    runs.mkdir(parents=True, exist_ok=True)
    # Smoke and the formal run also share the same process lock.
    with (output / 'worker.lock').open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Another repair worker is already running.') from None
        pending = [p for p in pairs if not completed(p, runs / p.name, release)]
        previously_done = len(pairs) - len(pending)
        print(f'{previously_done}/{len(pairs)} verified pairs complete. Each pending pair shares one TTT fit.', flush=True)
        if not pending:
            return
        if (output / 'STOP').exists():
            print('STOP is present; paused before starting a pair.', flush=True)
            return
        from environment import gpu, packages
        import torch
        from transformers import AutoModelForCausalLM
        packages()
        gpu()
        tokenizer, limit = load_tokenizer(args.model)
        preflight([j for p in pending for j in p.jobs], tokenizer, limit)
        model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, low_cpu_mem_usage=True,
                     torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda').eval().requires_grad_(False)
        warm_up(model, tokenizer, True)
        for i, pair in enumerate(pending, previously_done + 1):
            if (output / 'STOP').exists():
                print('Paused between pairs; completed pairs are ready to resume.', flush=True)
                return
            print(f'[{i}/{len(pairs)}] Starting {pair.name}', flush=True)
            with tempfile.TemporaryDirectory(dir=runs, prefix='.partial-') as tmp:
                staging = Path(tmp)
                run_pair(pair, model, tokenizer, staging, release)
                completed(pair, staging, release)
                staging.rename(runs / pair.name)
            print(f'[{i}/{len(pairs)}] Verified and saved {pair.name}', flush=True)


if __name__ == '__main__':
    main()
