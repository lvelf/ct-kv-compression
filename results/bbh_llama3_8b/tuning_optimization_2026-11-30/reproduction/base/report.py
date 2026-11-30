"""Validate strict-scored BBH runs and summarize paired accuracy, cost, and generalization."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from design import STAGE_COUNTS, build_jobs
from run import fingerprint, source_signature, task_rows
from bbh_eval.run_llama_icl import score

STAGES = tuple(STAGE_COUNTS)
CHECKS = ('id', 'stage', 'task', 'arm', 'shots', 'demo_seed', 'optimizer_seed', 'budget', 'updates', 'ttt_steps')
GROUP = ('stage', 'task', 'shots', 'budget')
PRACTICAL_MARGIN_PP = 1.0


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def number(x):
    if x is None:
        return None
    require(isinstance(x, (int, float)) and math.isfinite(x), f'Invalid numeric value {x!r}')
    return float(x)


def verified_predictions(path, checksum, job, expected_ids):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == checksum, f'Changed prediction file in {path}')
    dataset = task_rows(job['task'])
    records = {}
    for line in raw.splitlines():
        if not line.strip():
            continue
        p = json.loads(line)
        rid = p['row_id']
        require(type(rid) is int and rid in expected_ids and rid not in records, f'Unexpected or duplicate row in {path}')
        example = dataset[rid]
        pred, valid, correct = score(job['task'], example['input'], p['raw_generated_text'], example['target'])
        require(p['gold'] == example['target'] and p['exact_match'] is correct and p['prediction'] == pred and
                p['valid_format'] is valid, f'Strict score does not match the raw answer in {path}, row {rid}')
        records[rid] = (p['gold'],correct)
    require(set(records)==expected_ids, f'Incomplete or different prediction rows in {path}')
    return records


def read_run(root, job):
    folder = root / 'runs' / job['id']
    metrics_path, preds_path = folder / 'metrics.json', folder / 'predictions.jsonl'
    if not metrics_path.is_file() and not preds_path.is_file():
        return None
    require(metrics_path.is_file() and preds_path.is_file(), f"Incomplete output in {folder}")
    m = load_json(metrics_path)
    require(m['status']=='complete' and m['job_sha256']==fingerprint(job) and m['source_sha256']==source_signature(),
            f'Incomplete or different job/source fingerprint in {folder}')
    require(all(m.get(k)==v for k,v in job.items()), f'Job configuration does not match the plan in {folder}')
    for field in CHECKS:
        require(m[field] == job[field], f"{job['id']} differs from the plan on {field}")
    demo, val, audit, test = [job[f] for f in ('demo_ids', 'val_ids', 'audit_ids', 'test_ids')]
    groups = [set(g) for g in (demo, val, audit, test)]
    require(len(demo) == job['shots'], f"Unexpected demo count: {job['id']}")
    for g, sg in zip((demo, val, audit, test), groups):
        require(len(sg) == len(g), f"Repeated ID in {job['id']}")
    require(sum(map(len, groups)) == len(set.union(*groups)), f"Overlapping splits: {job['id']}")
    records = verified_predictions(preds_path, m['predictions_sha256'], job, groups[-1])
    n = len(records)
    require(n == m['n_scored'] and n > 0, f'Wrong prediction count in {folder}')
    correct = sum(v[1] for v in records.values())
    require(correct == m['n_correct'] and math.isclose(m['accuracy'], correct/n, abs_tol=1e-7),
            f'Accuracy differs from prediction rows in {folder}')
    duration = number(m['adaptation_seconds'])
    require(duration is not None and duration >= 0, f'Missing or negative time in {folder}')
    require(0 <= m['selected_step'] <= m['steps_run'] <= job['updates'], f'Unexpected CT step count in {folder}')
    if job['policy'] != 'online':
        require(m['steps_run'] == job['updates'], f'Wrong fixed update count in {folder}')
    if job['stage'] == 'value':
        audit_rows = verified_predictions(folder/'audit_predictions.jsonl', m['audit_predictions_sha256'], job, groups[2])
        audit_correct = sum(v[1] for v in audit_rows.values())
        require(math.isclose(m['audit_accuracy'],audit_correct/len(audit_rows),abs_tol=1e-7), f'Wrong audit accuracy in {folder}')
        for field in ('audit_nll', 'audit_accuracy'):
            require(number(m.get(field)) is not None, f'Missing {field} in {folder}')
        require(0 <= m['audit_accuracy'] <= 1 and m['audit_nll'] >= 0, f'Invalid audit data in {folder}')
    return (job, m, records)


def write_csv(folder, filename, rows, fields):
    fields = list(dict.fromkeys(list(fields) + [k for r in rows for k in r]))
    with (folder / filename).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 7) if isinstance(v, float) else v) for k,v in r.items()})


def avg_or_blank(values):
    values = list(values)
    return statistics.mean(values) if values and all(v is not None for v in values) else None


def latest_train_nll(m):
    for row in reversed(m.get('trace', [])):
        if row['step'] == m['selected_step'] and row.get('train_nll') is not None:
            return number(row['train_nll'])
    return None


def absolute(job, m):
    train = latest_train_nll(m)
    audit = number(m.get('audit_nll'))
    return {**{k:job[k] for k in (*GROUP, 'arm', 'demo_seed', 'updates', 'ttt_steps')},
            'id':job['id'], 'n_test':m['n_scored'], 'n_correct':m['n_correct'],
            'test_accuracy_pct':100*m['accuracy'], 'adaptation_s':m['adaptation_seconds'],
            'steps_run':m['steps_run'], 'selected_step':m['selected_step'],
            'validation_s':number(m.get('validation_seconds')), 'diagnostic_s':number(m.get('diagnostic_seconds')),
            'ttt_s':number(m.get('ttt_seconds')), 'ct_s':number(m.get('ct_seconds')),
            'audit_accuracy_pct':100*m['audit_accuracy'] if m.get('audit_accuracy') is not None else None,
            'audit_nll':audit, 'train_nll':train,
            'audit_minus_train_nll':audit-train if audit is not None and train is not None else None,
            'retained_cache_bytes':number(m.get('retained_cache_bytes'))}


def conditions(rows):
    groups = defaultdict(list)
    fields = (*GROUP, 'arm', 'updates', 'ttt_steps')
    for r in rows:
        groups[tuple(r[k] for k in fields)].append(r)
    result = []
    for key, runs in sorted(groups.items()):
        row = dict(zip(fields, key))
        row['n_demo_seeds'] = len(runs)
        for f in ('test_accuracy_pct','adaptation_s','steps_run','selected_step','validation_s','diagnostic_s',
                  'ttt_s','ct_s','train_nll','audit_accuracy_pct','audit_nll','audit_minus_train_nll','retained_cache_bytes'):
            row[f] = avg_or_blank(r[f] for r in runs)
        row['seed_sd_accuracy_pp'] = statistics.stdev(r['test_accuracy_pct'] for r in runs) if len(runs)>1 else None
        result.append(row)
    return result


def planned_pairs(group):
    stage = next(iter(group.values()))[0]['stage']
    if stage == 'early':
        return [('online','fixed16'), ('online','icl'), ('fixed16','icl')]
    if stage == 'value':
        return [('v','kv'), ('v','k'), ('v','icl'), ('k','icl'), ('kv','icl')]
    # Pair each stacked method with the same TTT budget and the standalone CT-8 anchor.
    by_steps = {(j['ttt_steps'],j['updates']):arm for arm,(j,_,_) in group.items()}
    pairs = []
    for (t,c),arm in sorted(by_steps.items()):
        if t>0 and c>0:
            for ref in ((t,0), (0,c)):
                if ref in by_steps:
                    pairs.append((arm,by_steps[ref]))
        elif (t>0 or c>0) and (0,0) in by_steps:
            pairs.append((arm,by_steps[0,0]))
    return pairs


def paired(runs):
    groups = defaultdict(dict)
    for run in runs:
        j = run[0]
        key = tuple(j[k] for k in (*GROUP, 'demo_seed'))
        require(j['arm'] not in groups[key], 'Multiple optimizer replicates per arm require nested aggregation')
        groups[key][j['arm']] = run
    out = []
    for key, group in sorted(groups.items()):
        for a,b in planned_pairs(group):
            if a not in group or b not in group:
                continue
            j1,m1,p1 = group[a]
            j0,m0,p0 = group[b]
            for f in ('demo_ids','val_ids','audit_ids','test_ids'):
                require(j1[f] == j0[f], f'Unmatched {f} in {j1["id"]} vs {j0["id"]}')
            require(p1.keys() == p0.keys() and all(p1[i][0]==p0[i][0] for i in p0), 'Paired gold IDs differ')
            fixed = sum(p1[i][1] and not p0[i][1] for i in p1)
            broken = sum(p0[i][1] and not p1[i][1] for i in p1)
            base = dict(zip((*GROUP, 'demo_seed'),key))
            row = dict(base, arm=a, reference=b, n_test=len(p1), fixed=fixed, broken=broken,
                       accuracy_delta_pp=100*(fixed-broken)/len(p1),
                       seconds_saved=m0['adaptation_seconds']-m1['adaptation_seconds'],
                       arm_seconds=m1['adaptation_seconds'], reference_seconds=m0['adaptation_seconds'],
                       arm_steps_run=m1['steps_run'], arm_selected_step=m1['selected_step'])
            if j1['stage']=='ttt' and j1['ttt_steps']>0 and j1['ttt_steps']==j0['ttt_steps']:
                a_hash,b_hash=m1.get('ttt_fingerprint'),m0.get('ttt_fingerprint')
                row['paired_lora_fingerprint_match']=bool(a_hash and b_hash and a_hash==b_hash)
            d1,d0 = absolute(j1,m1),absolute(j0,m0)
            for f in ('audit_accuracy_pct','audit_nll','audit_minus_train_nll'):
                row[f+'_delta'] = d1[f]-d0[f] if d0[f] is not None and d1[f] is not None else None
            out.append(row)
    return out


def summarize_pairs(rows, expected):
    groups = defaultdict(list)
    fields = (*GROUP,'arm','reference')
    for row in rows:
        groups[tuple(row[k] for k in fields)].append(row)
    output = []
    for key, reps in sorted(groups.items()):
        r = dict(zip(fields,key))
        r['n_paired_seeds'] = len(reps)
        for f in ('accuracy_delta_pp','seconds_saved','arm_seconds','reference_seconds','arm_steps_run','arm_selected_step',
                  'audit_accuracy_pct_delta','audit_nll_delta','audit_minus_train_nll_delta'):
            r[f] = avg_or_blank(x[f] for x in reps)
        r['min_seed_delta_pp'] = min(x['accuracy_delta_pp'] for x in reps)
        r['max_seed_delta_pp'] = max(x['accuracy_delta_pp'] for x in reps)
        r['fixed_across_seed_question_pairs'] = sum(x['fixed'] for x in reps)
        r['broken_across_seed_question_pairs'] = sum(x['broken'] for x in reps)
        r['paired_question_seed_rows'] = sum(x['n_test'] for x in reps)
        if any('paired_lora_fingerprint_match' in x for x in reps):
            r['paired_lora_fingerprints_match']=all(x.get('paired_lora_fingerprint_match') for x in reps)
        if r['stage']=='early' and (r['arm'],r['reference'])==('online','fixed16'):
            all_seeds = {j['demo_seed'] for j in expected if all(j[k]==r[k] for k in GROUP) and j['arm']=='online'}
            if {x['demo_seed'] for x in reps} == all_seeds:
                r['descriptive_1pp_and_faster'] = r['accuracy_delta_pp'] >= -PRACTICAL_MARGIN_PP-1e-10 and r['seconds_saved']>0
        output.append(r)
    return output


def collect_traces(runs):
    rows=[]
    for j,m,_ in runs:
        for point in m.get('trace', []):
            p=dict(point)
            if j['stage']=='value':
                train, audit = number(p.get('train_nll')), number(p.get('audit_nll',p.get('validation_nll')))
                p['audit_nll'] = audit
                p['audit_minus_train_nll'] = audit-train if train is not None and audit is not None else None
                p['probe_split']='audit'
            rows.append({**{k:j[k] for k in (*GROUP,'arm','demo_seed')},'id':j['id'],**p})
    return rows


def make_plots(out, means, diffs):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    ttt = [r for r in means if r['stage']=='ttt']
    if ttt:
        tasks=sorted({r['task'] for r in ttt})
        shots=sorted({r['shots'] for r in ttt})
        fig,axes=plt.subplots(len(tasks),len(shots),figsize=(4.3*len(shots),3.65*len(tasks)),squeeze=False,layout='constrained')
        for i,task in enumerate(tasks):
            for k,shot in enumerate(shots):
                ax=axes[i,k]
                data=[r for r in ttt if r['task']==task and r['shots']==shot]
                series=[('CT-KV alone',[r for r in data if r['ttt_steps']==0],'updates','#007971','o'),
                        ('TTT alone',[r for r in data if r['updates']==0],'ttt_steps','#b44d15','s'),
                        ('TTT + 8 CT-KV steps',[r for r in data if r['updates']==8],'ttt_steps','#575ab0','^')]
                for label,rows,budget,color,marker in series:
                    if not rows:
                        continue
                    seq=sorted(rows,key=lambda r:r[budget])
                    ax.plot([r['adaptation_s'] for r in seq],[r['test_accuracy_pct'] for r in seq],label=label,
                            linewidth=1.5,marker=marker,color=color,alpha=.88)
                    for r in seq:
                        if r[budget]>0:
                            ax.annotate(str(r[budget]),(r['adaptation_s'],r['test_accuracy_pct']),xytext=(3,4),
                                        textcoords='offset points',fontsize=7,color=color)
                ax.set_title(f"{task.replace('_',' ')} · {shot} demonstrations",fontsize=10)
                ax.set_xlabel('Total adaptation (s)')
                if k==0:
                    ax.set_ylabel('Test accuracy (%)')
                ax.grid(alpha=.22)
                ax.legend(fontsize=7)
        fig.suptitle('Accuracy and measured adaptation time · labels show update budgets')
        fig.savefig(out/'accuracy_vs_time.png',dpi=180)
        plt.close(fig)
    early=[r for r in diffs if r['stage']=='early' and r['arm']=='online' and r['reference']=='fixed16']
    if early:
        fig,axs=plt.subplots(1,2,figsize=(8,3.75),layout='constrained')
        labels=[r['task'].replace('_','\n') for r in early]
        for ax,field,title,unit in ((axs[0],'accuracy_delta_pp','Test accuracy change','percentage points'),
                                    (axs[1],'seconds_saved','Adaptation time saved','seconds')):
            ax.bar(labels,[r[field] for r in early],color=['#247875' if r[field]>=0 else '#bc6441' for r in early])
            ax.axhline(0,color='#333333',lw=.7)
            ax.set_title(title); ax.set_ylabel(unit)
        fig.suptitle('Online stopping compared with fixed 16 updates')
        fig.savefig(out/'early_stopping.png',dpi=180)
        plt.close(fig)
    return True


def fmt(v,digits=2):
    return '—' if v is None else f'{v:.{digits}f}'


def markdown(path, coverage, pairs, means, plotted):
    lines=['# BBH Follow-up Experiment (11/30)', '', f'Coverage: {sum(r["complete"] for r in coverage)} / {sum(r["planned"] for r in coverage)} formal configurations.',
           '', '| Stage | Completed | Planned |','|---|---:|---:|']
    for r in coverage:
        lines.append(f"| {r['stage']} | {r['complete']} | {r['planned']} |")
    if any(r['complete']!=r['planned'] for r in coverage):
        lines.extend(['','Partial results. Check `coverage.csv` and `missing_jobs.csv` before drawing conclusions.'])
    lines.extend(['','Condition means give equal weight to demonstration seeds. Paired differences use identical prompts, held-out sets and test questions within each seed. Question–seed pairs reuse test questions across seeds. `paired_by_seed.csv` shows individual differences, corrections and newly introduced errors. Three demonstration seeds give limited precision.'])
    early=[p for p in pairs if p['stage']=='early' and (p['arm'],p['reference'])==('online','fixed16')]
    if early:
        lines.extend(['','## Online stopping versus fixed 16 updates','','The online arm reserves one extra demonstration for the stopping signal. Each time difference includes the validation checks used to make stopping decisions. A positive saving means the online policy took fewer seconds. The practical screen requires at most 1.00 percentage point lower mean accuracy and a positive mean time saving on **each** task. This is a descriptive threshold.',
                      '', '| Task | Seeds | Accuracy change (pp) | Time saved (s) | CT steps executed | Returned checkpoint | Met per-task screen |', '|---|---:|---:|---:|---:|---:|---|'])
        for r in early:
            flag=r.get('descriptive_1pp_and_faster')
            lines.append(f"| {r['task']} | {r['n_paired_seeds']} | {fmt(r['accuracy_delta_pp'])} | {fmt(r['seconds_saved'])} | {fmt(r['arm_steps_run'],1)} | {fmt(r['arm_selected_step'],1)} | {'Pending' if flag is None else ('Yes' if flag else 'No')} |")
        if plotted:
            lines+=['','![Paired accuracy change and time saved](early_stopping.png)']
    value=[r for r in pairs if r['stage']=='value' and r['arm']=='v' and r['reference'] in ('kv','icl')]
    if value:
        lines+=['','## Value-only on reserved tasks','','Positive test accuracy change favors V-only. A smaller audit-minus-training NLL gap means the held-out answer loss is closer to the leave-one-out training loss. Read the gap alongside held-out accuracy and absolute audit NLL in `conditions.csv`. A gap can narrow when training performance deteriorates. `checkpoints.csv` records the trajectories. These tasks were reserved for this method comparison and appeared in the earlier benchmark-wide evaluation.',
                '', '| Task | V compared with | Seeds | Test accuracy change (pp) | Audit NLL change | Audit-minus-train NLL gap change |', '|---|---|---:|---:|---:|---:|']
        for r in value:
            lines.append(f"| {r['task']} | {r['reference']} | {r['n_paired_seeds']} | {fmt(r['accuracy_delta_pp'])} | {fmt(r['audit_nll_delta'],4)} | {fmt(r['audit_minus_train_nll_delta'],4)} |")
    ttt=[r for r in means if r['stage']=='ttt']
    if ttt:
        lines+=['','## Standalone and stacked adaptation','','`ttt_cost_curve.csv` gives test accuracy and total adaptation seconds for each shot count and update budget. `ttt_stacked_gain.csv` pairs each TTT+CT-KV arm with TTT alone at the same TTT budget and reports the additional accuracy and seconds. Same-budget increments are included only when every available paired seed has matching sampled adapter fingerprints. Inspect `paired_by_seed.csv` for mismatches. These are measured costs for this implementation and hardware.']
        if plotted:
            lines+=['','![Standalone and stacked accuracy versus total adaptation time](accuracy_vs_time.png)']
    path.write_text('\n'.join(lines)+'\n',encoding='utf-8')


def analyze(root, stage, verify=False, plots=True):
    root=Path(root)
    require(root.is_dir(), f'Results directory does not exist: {root}')
    jobs=build_jobs(stage=stage)
    require(len({j['id'] for j in jobs})==len(jobs) and jobs, 'Expected unique planned jobs')
    results=[]
    missing=[]
    for job in jobs:
        run=read_run(root,job)
        if run is None:
            missing.append({**{k:job[k] for k in ('id','stage','arm','task','shots','demo_seed','budget')}})
        else:
            results.append(run)
    coverage=[dict(stage=s,planned=sum(j['stage']==s for j in jobs),complete=sum(j['stage']==s for j,_,_ in results)) for s in STAGES if stage in ('all',s)]
    out=root/'analysis'/stage
    out.mkdir(exist_ok=True,parents=True)
    write_csv(out,'coverage.csv',coverage,['stage','planned','complete'])
    write_csv(out,'missing_jobs.csv',missing,['id','stage','arm','task','shots','demo_seed','budget'])
    rows=[absolute(j,m) for j,m,_ in results]
    means=conditions(rows)
    matched=paired(results)
    diffs=summarize_pairs(matched,jobs)
    write_csv(out,'runs.csv',rows,['id',*GROUP,'arm','demo_seed'])
    write_csv(out,'conditions.csv',means,[*GROUP,'arm','n_demo_seeds'])
    write_csv(out,'paired_by_seed.csv',matched,[*GROUP,'arm','reference','demo_seed','accuracy_delta_pp','seconds_saved'])
    write_csv(out,'paired_summary.csv',diffs,[*GROUP,'arm','reference','n_paired_seeds','accuracy_delta_pp','seconds_saved'])
    write_csv(out,'checkpoints.csv',collect_traces(results),['id','stage','arm','task','step','train_nll','validation_nll','audit_nll','audit_minus_train_nll'])
    if stage in ('all','ttt'):
        ttt=[r for r in means if r['stage']=='ttt']
        arms={r['arm']:(r['ttt_steps'],r['updates']) for r in ttt}
        write_csv(out,'ttt_cost_curve.csv',ttt,['task','shots','ttt_steps','updates','arm','n_demo_seeds','test_accuracy_pct','adaptation_s'])
        increments=[]
        for r in diffs:
            if r['stage']!='ttt':continue
            t,c=arms[r['arm']]
            if t>0 and c>0 and arms[r['reference']]==(t,0) and r.get('paired_lora_fingerprints_match'):
                increments.append({**r,'ttt_steps':t,'ct_steps':c,'extra_adaptation_s':-r['seconds_saved']})
        write_csv(out,'ttt_stacked_gain.csv',increments,['task','shots','ttt_steps','ct_steps','n_paired_seeds','accuracy_delta_pp','extra_adaptation_s'])
    plotted=make_plots(out,means,diffs) if plots and results else False
    markdown(out/'REPORT.md',coverage,diffs,means,plotted)
    print(f'{len(results)} / {len(jobs)} configurations validated. Report: {out / "REPORT.md"}')
    mismatches = [p for p in matched if p.get('paired_lora_fingerprint_match') is False]
    if mismatches:
        message=f'{len(mismatches)} same-budget TTT pairs have different or missing sampled adapter fingerprints.'
        print(message)
        if verify:
            raise SystemExit(message)
    if verify and missing:
        raise SystemExit(f'{len(missing)} configurations are missing; see {out / "missing_jobs.csv"}')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True,help='Formal results directory containing runs/')
    parser.add_argument('--stage',choices=('all',*STAGES),default='all')
    parser.add_argument('--verify',action='store_true',help='Exit unsuccessfully unless every planned run exists and validates')
    parser.add_argument('--no-plots',action='store_true')
    a=parser.parse_args()
    analyze(a.root,a.stage,a.verify,not a.no_plots)
