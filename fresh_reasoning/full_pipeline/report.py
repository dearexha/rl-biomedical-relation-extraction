from collections import defaultdict
from ..contracts import load, require, save, sha, sources
from ..evaluation import completed, compare
from .data import checked, policy


def select(run):
    checked(run)
    scores = {}
    for epoch in range(1, 6):
        scores[str(epoch)] = {}
        for seed in (3407, 3408):
            rows, summary, sig = completed(run / f'dev_direct_{seed}_epoch_{epoch}', 'dev')
            require(summary['official_reconciled'] and len(rows) == len(load(run / 'frozen/dev.json')), 'Incomplete Dev')
            require(sig['data'] == sha(run / 'frozen/manifest.json'), 'Wrong Dev freeze')
            scores[str(epoch)][str(seed)] = summary
    means = {int(e): sum(s['biored_f1'] for s in byseed.values()) / 2 for e, byseed in scores.items()}
    epoch = max(means, key=lambda e: (means[e], -e))
    selected = scores[str(epoch)]
    valid = all(s['invalid'] / s['pairs'] <= .01 and s['TP'] > 0 and s['TN'] > 0 for s in selected.values())
    floor = policy()['baseline_f1'] - policy()['max_baseline_drop']
    passed = valid and means[epoch] >= floor
    save(run / 'sft_comparison.json', dict(scores=scores, means=means, selected_common_epoch=epoch,
         baseline_floor=floor, continuation_eligible=passed, test_inference=False))
    save(run / 'selection.json', dict(epoch=epoch, passed=passed, sources=sources(), means=means,
         rule='Mean official Dev Relation F1 across two seeds; earliest exact tie'))
    require(passed, 'SFT parent failed existing validity/performance floor; retained sft_comparison.json')


def report(run):
    checked(run)
    epoch = load(run / 'selection.json')['epoch']
    results, diagnostics = {}, {}
    for seed in (3407, 3408):
        parent = run / f'dev_direct_{seed}_epoch_{epoch}'
        results[str(seed)] = dict(sft=load(parent / 'summary.json'))
        for kind in ('continued', 'grpo'):
            folder = run / f'dev_{kind}_{seed}'
            _, summary, _ = completed(folder, 'dev')
            results[str(seed)][kind] = summary
            compare(run / 'frozen', parent, folder, run / f'{kind}_vs_parent_{seed}.json')
        compare(run / 'frozen', run / f'dev_continued_{seed}', run / f'dev_grpo_{seed}', run / f'grpo_vs_control_{seed}.json')
        totals = defaultdict(int)
        class_counts = {lab: defaultdict(int) for lab in ('Relation', 'No_Relation')}
        kls, entropies = [], []
        for p in sorted((run / f'train_grpo_{seed}/steps').glob('*.json')):
            s = load(p)
            totals['updates'] += 1
            totals['groups'] += s['prompt_exposures']
            totals['zero_variance_groups'] += s['zero_variance_groups']
            totals['sampled_tokens'] += s['sampled_tokens']
            kls.append(s['mean_kl']); entropies.append(s['entropy'])
            for label, counts in s['class_counts'].items():
                for k, v in counts.items(): class_counts[label][k] += v
        require(totals['updates'] > 0, 'Missing GRPO diagnostics')
        diagnostics[str(seed)] = dict(totals=dict(totals), class_counts={k:dict(v) for k,v in class_counts.items()},
             zero_variance_fraction=totals['zero_variance_groups']/totals['groups'],
             mean_kl=sum(kls)/len(kls), max_kl=max(kls), mean_entropy=sum(entropies)/len(entropies),
             rollout_accuracy_is_not_held_out_accuracy=True)
    means = {kind:sum(results[str(s)][kind]['biored_f1'] for s in (3407,3408))/2 for kind in ('sft','continued','grpo')}
    save(run / 'comparison.json', dict(results=results, means=means, grpo_diagnostics=diagnostics,
         selected_common_epoch=epoch, all_eligible_gold_pairs=True, class_rebalancing=False,
         test_inference=False, reasoning_supervision=False,
         exposure_matching='Same prompt schedule, parent, optimizer updates and LR; generated tokens/compute are not matched'))


def export(run):
    import tarfile
    files = [p for p in run.glob('*.json')]
    files += [run / 'frozen/manifest.json', run / 'frozen/config.json', run / 'targets/manifest.json']
    files += list(run.glob('dev_*/summary.json')) + list(run.glob('dev_*/completed.json'))
    files += list(run.glob('dev_*/rows.jsonl')) + list(run.glob('dev_*/signature.json'))
    files += [run/'frozen/dev.json',run/'frozen/dev.PubTator',run/'frozen/reference.tar']
    files += list(run.glob('train_*/completed.json')) + list(run.glob('train_*/token_counts_per_epoch.json'))
    files += list(run.glob('*tests.log'))
    require(all(p.exists() for p in files), 'Missing report file')
    save(run / 'export_manifest.json', {str(p.relative_to(run)):sha(p) for p in files})
    archive = run / 'full_pipeline_report.tar.gz'
    require(not archive.exists(), 'Preserve existing export')
    with tarfile.open(archive, 'w:gz') as t:
        for p in files + [run / 'export_manifest.json']:
            t.add(p, arcname=str(p.relative_to(run)), recursive=False)
    print('REPORT:', archive, '\nSHA256:', sha(archive), flush=True)
