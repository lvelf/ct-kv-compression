"""Run registered BBH feedback configurations on one GPU, with atomic, verifiable results."""
import argparse
import contextlib
import fcntl
import hashlib
import json
import platform
import re
import tempfile
from functools import lru_cache
from pathlib import Path
from time import perf_counter

from bbh_eval.prepare_benchmark_splits import BENCHMARK_HASHES, SPEC_SHA, benchmark_rows
from bbh_eval.prepare_splits import REVISION
from bbh_eval.run_llama_icl import MODEL, MODEL_REV, PROMPT_SOURCE, encode_example, encode_instruction, score

ROOT = Path(__file__).resolve().parent
STAGES = ('early', 'value', 'ttt')


def encoded_json(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n').encode()


def fingerprint(value):
    return hashlib.sha256(encoded_json(value)).hexdigest()


@lru_cache(None)
def source_signature():
    files = [ROOT / name for name in ('design.py', 'run.py', 'ttt.py', 'adapt.py', 'data/manifest.json')]
    files.extend(sorted((ROOT / 'bbh_eval').glob('*.py')))
    return fingerprint({str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


@lru_cache(None)
def manifest():
    value = json.loads((ROOT / 'data' / 'manifest.json').read_bytes())
    if value['dataset_revision'] != REVISION or value['task_spec_sha256'] != SPEC_SHA:
        raise ValueError('BBH dataset revision or Fewshot-TTT specification hash changed')
    return value


@lru_cache(None)
def task_rows(task):
    cfg = manifest()['tasks'][task]
    if cfg['sha256'] != BENCHMARK_HASHES[task]:
        raise ValueError(f'Unexpected input-file hash for {task}')
    return benchmark_rows(task, ROOT / 'data' / 'bbh')


def reduced_jobs(jobs, stage, smoke):
    jobs = [job for job in jobs if stage == 'all' or job['stage'] == stage]
    if not jobs:
        raise ValueError(f'No registered jobs for {stage}')
    if smoke:
        mini, seen = [], set()
        for job in jobs:
            key = (job['stage'], job['method'], job['policy'], job['scope'], bool(job['ttt_steps']), bool(job['updates']))
            # Exercise the longest shot/task combination with a production-sized LoRA batch.
            if (job['stage'] == 'ttt' and job['task'] == 'date_understanding' and job['shots'] == 20
                    and job['demo_seed'] == 0 and job['ttt_steps'] and job['updates']):
                key = ('20-shot Date resource check',)
            if key in seen:
                continue
            seen.add(key)
            mini.append({**job, 'id': 'smoke-' + job['id'], 'smoke': True,
                         'test_ids': job['test_ids'][:2], 'val_ids': job['val_ids'][:2], 'audit_ids': job['audit_ids'][:2],
                         'ttt_steps': min(job['ttt_steps'], 1), 'updates': min(job['updates'], 2)})
        jobs = mini
    # The order is reproducible and interleaves methods within each stage for timed comparisons.
    jobs.sort(key=lambda j: (STAGES.index(j['stage']), fingerprint('feedback-order-v1:' + j['id'])))
    if len({j['id'] for j in jobs}) != len(jobs) or any(not re.fullmatch(r'[A-Za-z0-9_.-]+', j['id']) for j in jobs):
        raise ValueError('Job IDs must be unique and safe for per-job directories')
    return jobs


@lru_cache(maxsize=128)
def prepare_inputs(task, demo_ids, val_ids, audit_ids, test_ids, tok, limit):
    cfg = manifest()['tasks'][task]
    rows = task_rows(task)
    groups = (demo_ids, val_ids, audit_ids, test_ids)
    sets = [set(group) for group in groups]
    if any(not group or len(ids) != len(group) or min(ids) < 0 or max(ids) >= len(rows)
           for ids, group in zip(sets, groups)):
        raise ValueError(f'Empty, duplicate or invalid IDs for {task}')
    support = set(cfg['support_pool_ids'])
    if any(not ids <= support for ids in sets[:3]) or not sets[-1] <= set(cfg['test_ids']):
        raise ValueError(f'Support or evaluation IDs outside the registered pools for {task}')
    texts = [{rows[i]['input'].strip() for i in ids} for ids in groups]
    for a in range(len(groups)):
        for b in range(a):
            if sets[a] & sets[b] or texts[a] & texts[b]:
                raise ValueError(f'Row ID or question-text leakage between partitions {b} and {a} in {task}')
    spec = (cfg['task_prompt'], cfg['answer_format'], cfg['generation_length'])
    inst = encode_instruction(tok, task, spec)
    def labelled(ids):
        return [encode_example(tok, rows[i]['input'], rows[i]['target']) for i in ids]
    demos, val_labels, audit_labels = (labelled(ids) for ids in groups[:3])
    prefix = inst + [t for tokens, _, _ in demos for t in tokens]
    prefix_text = f'{spec[0]} {spec[1]}\n\n' + ''.join(f"Q: {rows[i]['input']}\nA: {rows[i]['target']}\n\n" for i in demo_ids)
    maximum = len(prefix) + max(end - 1 for _, _, end in demos + val_labels + audit_labels)
    def queries(ids):
        nonlocal maximum
        result = []
        for i in ids:
            question = rows[i]['input']
            query = encode_example(tok, question)[0]
            direct = [tok.bos_token_id] + tok.encode(prefix_text + f'Q: {question}\nA:', add_special_tokens=False)
            if prefix + query != direct:
                raise ValueError(f'{task} row {i}: direct prompt differs from cached segment encoding')
            maximum = max(maximum, len(direct) + spec[2])
            result.append((i, question, query, rows[i]['target']))
        return result
    audit, test = queries(audit_ids), queries(test_ids)
    if maximum > limit:
        raise ValueError(f'{task}: maximum input+answer {maximum} exceeds context {limit}; no truncation')
    info = dict(model_id=MODEL, revision=MODEL_REV, dataset_revision=REVISION, dataset_sha256=cfg['sha256'],
                task_spec_sha256=SPEC_SHA, prompt_source=PROMPT_SOURCE, prompt_protocol='bbh-direct-qa-v1',
                prompt_prefix_sha256=hashlib.sha256(prefix_text.encode()).hexdigest(), n_instruction_tokens=len(inst),
                n_demo_tokens=len(prefix)-len(inst), max_new_tokens=spec[2], max_positions=maximum)
    return inst, demos, val_labels, audit_labels, audit, test, info


def prepare(job, tok, limit):
    if len(job['demo_ids']) != job['shots']:
        raise ValueError(f"{job['id']}: demo count differs from requested shot count")
    return prepare_inputs(job['task'], *(tuple(job[k]) for k in ('demo_ids', 'val_ids', 'audit_ids', 'test_ids')), tok, limit)


def evaluate(model, tok, cache, task, rows, cap):
    from bbh_eval.ctkv import decode
    result = []
    for row_id, question, query, gold in rows:
        raw, tokens = decode(model, tok, cache, query, cap)
        pred, valid, exact = score(task, question, raw, gold)
        result.append(dict(row_id=row_id, gold=gold, prediction=pred, raw_generated_text=raw,
                           generated_token_ids=tokens, exact_match=exact, valid_format=valid))
    return result


def run_one(job, model, tok, out, code_hash=None):
    """Run one independent adaptation on the injected base model; out is a new/empty directory."""
    import torch
    import transformers
    from adapt import fit_feedback
    from bbh_eval.ctkv import validation_nll
    from ttt import fit_ttt
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f'Output must be empty: {out}')
    device = next(model.parameters()).device
    cuda = device.type == 'cuda'
    def sync():
        if cuda:
            torch.cuda.synchronize(device)
    inst, demos, stop, audit, audit_q, test_q, meta = prepare(job, tok, model.config.max_position_embeddings)
    mode = job['method'] if job['method'] != 'icl' else 'full'
    eos = model.generation_config.eos_token_id
    ends = [] if eos is None else [eos] if isinstance(eos, int) else list(eos)
    newline = tok.encode('\n', add_special_tokens=False) + tok.encode('\n\n', add_special_tokens=False)
    diag = job['stage'] == 'value'
    if diag and job['policy'] == 'online':
        raise ValueError('Audit split cannot be used to decide when to stop')
    model.eval().requires_grad_(False)
    if job['ttt_steps']:
        pipeline = fit_ttt(model, inst, demos, steps=job['ttt_steps'], optimizer_seed=job['optimizer_seed'])
    else:
        pipeline = contextlib.nullcontext((model, dict(ttt_seconds=0., ttt_peak_bytes=None)))
    audit_stats = {}
    with pipeline as (adapted, ttt_stats):
        cache, ct_stats = fit_feedback(adapted, inst, demos, audit if diag else stop,
            policy='online' if job['policy'] in ('online','early') else 'fixed', scope=job['scope'], steps=job['updates'],
            optimizer_seed=job['optimizer_seed'], method=mode, budget=job['budget'], selection_seed=job['selection_seed'],
            eos_ids=ends, newline_ids=newline, diagnostic=diag)
        if diag:
            for entry in ct_stats['trace']:
                entry['audit_nll'] = entry['validation_nll']
            audit_rows = evaluate(adapted, tok, cache, job['task'], audit_q, meta['max_new_tokens'])
            audit_stats = dict(audit_nll=validation_nll(adapted, cache, audit),
                               audit_accuracy=sum(r['exact_match'] for r in audit_rows)/len(audit_rows),
                               probe_split='audit')
            (out/'audit_predictions.jsonl').write_bytes(b''.join(encoded_json(r) for r in audit_rows))
        sync()
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        started = perf_counter()
        rows = evaluate(adapted, tok, cache, job['task'], test_q, meta['max_new_tokens'])
        sync()
        inference = perf_counter() - started
        inference_peak = torch.cuda.max_memory_allocated(device) if cuda else None
        del cache
    raw = b''.join(encoded_json(row) for row in rows)
    (out/'predictions.jsonl').write_bytes(raw)
    correct = sum(row['exact_match'] for row in rows)
    ct_time = ct_stats['adaptation_seconds']
    peak = max((ttt_stats.get('ttt_peak_bytes') or 0), (ct_stats.get('peak_allocated_bytes') or 0)) if cuda else None
    metrics = {**ttt_stats, **ct_stats, **audit_stats, **meta, **job,
               'ct_seconds': ct_time, 'adaptation_seconds': ttt_stats['ttt_seconds'] + ct_time,
               'adaptation_peak_allocated_bytes':peak, 'inference_seconds':inference,'inference_peak_bytes':inference_peak,
               'n_scored':len(rows),'n_correct':correct,'accuracy':correct/len(rows),
               'n_invalid':sum(row['valid_format'] is False for row in rows), 'status':'complete',
               'source_sha256':code_hash or source_signature(), 'job_sha256':fingerprint(job),
               'predictions_sha256':hashlib.sha256(raw).hexdigest(),
               'audit_predictions_sha256':hashlib.sha256((out/'audit_predictions.jsonl').read_bytes()).hexdigest() if diag else None,
               'torch':str(torch.__version__), 'transformers':transformers.__version__, 'python':platform.python_version(),
               'cuda':torch.version.cuda,'dtype':str(next(model.parameters()).dtype),
               'gpu':torch.cuda.get_device_name(device) if cuda else None,
               'gpu_total_bytes':torch.cuda.get_device_properties(device).total_memory if cuda else None}
    (out/'metrics.json').write_bytes(encoded_json(metrics))
    return metrics


def read_completed(directory, job, code_hash):
    """Only previously published, matching metrics with complete prediction files count."""
    if not directory.exists():
        return None
    try:
        metrics = json.loads((directory/'metrics.json').read_bytes())
        if (metrics.get('job_sha256') != fingerprint(job) or metrics.get('source_sha256') != code_hash or
                metrics.get('status') != 'complete' or any(metrics.get(k) != v for k, v in job.items())):
            raise ValueError('job/source fingerprint or configuration differs')
        raw = (directory/'predictions.jsonl').read_bytes()
        records = [json.loads(line) for line in raw.splitlines()]
        correct = sum(r['exact_match'] for r in records)
        if (metrics['predictions_sha256'] != hashlib.sha256(raw).hexdigest() or
                [r['row_id'] for r in records] != job['test_ids'] or metrics['n_scored'] != len(records) or
                metrics['n_correct'] != correct or metrics['accuracy'] != correct / len(records)):
            raise ValueError('predictions or reported aggregate mismatch')
        if job['stage'] == 'value':
            audit = (directory/'audit_predictions.jsonl').read_bytes()
            if (metrics.get('audit_predictions_sha256') != hashlib.sha256(audit).hexdigest() or
                    [json.loads(l)['row_id'] for l in audit.splitlines()] != job['audit_ids']):
                raise ValueError('audit predictions mismatch')
        return metrics
    except (KeyError, TypeError, ValueError, IndexError, OSError, ZeroDivisionError) as exc:
        raise RuntimeError(f'Cannot resume from {directory}: {exc}. Preserve this directory and restore the original release, or use a new results root.') from exc


def load_tokenizer(snapshot):
    from transformers import AutoConfig, AutoTokenizer
    from environment import snapshot_complete
    if snapshot is None or not snapshot_complete(snapshot):
        raise ValueError(f'Expected complete local {MODEL} snapshot at {MODEL_REV}. Run study.sh access.')
    config = AutoConfig.from_pretrained(snapshot, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError('The pinned prompt encoder requires a fast tokenizer with offsets')
    return tokenizer, config.max_position_embeddings


def preflight(jobs, tokenizer, limit):
    longest = max(prepare(job, tokenizer, limit)[-1]['max_positions'] for job in jobs)
    print(f'Validated exact prompt IDs, split disjointness and context for {len(jobs)} configurations. Maximum {longest}/{limit} positions. GPU memory is checked by smoke.', flush=True)


def warm_up(model, tokenizer, warm_ttt):
    """Exercise inference/backprop on two synthetic prompts outside all reported timers."""
    import torch
    from adapt import fit_feedback
    from ttt import fit_ttt
    spec = ('Return the supplied answer.', 'Answer with one letter.', 1)
    inst = encode_instruction(tokenizer, 'warmup', spec)
    demos = [encode_example(tokenizer, 'First letter?', 'A'), encode_example(tokenizer, 'Second letter?', 'B')]
    with fit_ttt(model, inst, demos, steps=1 if warm_ttt else 0) as (adapted, _):
        fit_feedback(adapted, inst, demos, [], steps=2)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def run_cli(args):
    from design import build_jobs
    jobs = reduced_jobs(build_jobs(), args.stage, args.smoke)
    release = source_signature()
    base = args.results / 'smoke' if args.smoke else args.results
    runs = base / 'runs'
    if args.preflight:
        tokenizer, limit = load_tokenizer(args.model)
        preflight(jobs, tokenizer, limit)
        return
    if args.status:
        for stage in STAGES:
            group = [j for j in jobs if j['stage'] == stage]
            if group:
                count = sum(read_completed(runs / j['id'], j, release) is not None for j in group)
                print(f'{stage}: {count}/{len(group)} complete, {len(group)-count} remaining')
        return
    if args.model is None:
        raise ValueError('Specify --model, or use study.sh start')
    runs.mkdir(parents=True, exist_ok=True)
    with (base/'worker.lock').open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another worker is already writing this results directory') from None
        pending = [job for job in jobs if read_completed(runs/job['id'], job, release) is None]
        print(f'{len(jobs)-len(pending)}/{len(jobs)} already verified; {len(pending)} to run.', flush=True)
        if not pending or (args.results/'STOP').exists():
            return
        from environment import gpu, packages
        packages()
        gpu()
        import torch
        from transformers import AutoModelForCausalLM
        tokenizer, limit = load_tokenizer(args.model)
        preflight(pending, tokenizer, limit)
        model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, low_cpu_mem_usage=True,
                    torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda').eval().requires_grad_(False)
        warm_up(model, tokenizer, any(j['ttt_steps'] for j in pending))
        for index, job in enumerate(pending, 1):
            if (args.results/'STOP').exists():
                print('Stopped between configurations; all published results are complete.', flush=True)
                return
            print(f'[{index}/{len(pending)}] {job["id"]}', flush=True)
            with tempfile.TemporaryDirectory(prefix='.partial-', dir=runs) as temporary:
                destination = Path(temporary)
                metrics = run_one(job, model, tokenizer, destination, release)
                read_completed(destination, job, release)
                destination.rename(runs / job['id'])
            print(f'  {metrics["n_correct"]}/{metrics["n_scored"]}, CT steps executed={metrics["steps_run"]}, returned={metrics["selected_step"]}, adaptation={metrics["adaptation_seconds"]:.3f}s', flush=True)
        print(f'Finished all {len(jobs)} requested configurations.', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=('all', *STAGES), default='all')
    p.add_argument('--model', type=Path)
    p.add_argument('--results', type=Path, default=ROOT/'results')
    p.add_argument('--smoke', action='store_true', help='Run reduced configurations under RESULTS/smoke only')
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--status', action='store_true')
    modes.add_argument('--preflight', action='store_true', help='Verify all prompt encodings and positions with the real tokenizer')
    run_cli(p.parse_args())


if __name__ == '__main__':
    main()
