"""Complete-only evidence for explicitly selected, harmonized 12 kHz CWRU data.

CPU-only. `--phase svm` may run once support preparation is complete; the main
analysis is gated on all 564 classifier results and 36 support-bound pools.
"""
from __future__ import annotations

import argparse
import itertools
import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

import analyze_review_rerun as A
import paper_evidence_analysis as E
import paper_harmonized_prepare as D
import paper_harmonized_rerun as H
import paper_svm_baseline as S
import review_rerun_protocol as P

ROOT = P.WORKSPACE / 'results/paper_cwru_12k_20261019'
OUT = ROOT / 'analysis'
DATA = P.WORKSPACE / 'data/paper_cwru_12k_20261019'
METRICS = ('accuracy', 'f1_macro', 'fault_conditional_accuracy')
METHODS = ('none', 'diffusion', 'jitter', 'mix')
SCOPES = ('draw0', 'draw1', 'draw2')


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8-sig'))


def csv(out: Path, name: str, rows) -> pd.DataFrame:
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    frame.to_csv(out / name, index=False, encoding='utf-8-sig')
    return frame


def metrics(true: np.ndarray, pred: np.ndarray) -> dict:
    if true.ndim != 1 or pred.shape != true.shape or not np.isin(pred, range(10)).all():
        raise ValueError('Incorrect prediction dimensions or class ids')
    fault = true != 0
    if not fault.any():
        raise ValueError('Fault-condition metric requires fault cases')
    return dict(accuracy=float(np.mean(true == pred)),
        f1_macro=float(f1_score(true, pred, labels=range(10), average='macro', zero_division=0)),
        fault_conditional_accuracy=float(np.mean(true[fault] == pred[fault])))


def load_split(draw: int, fold: int, shot: int, data: Path = DATA) -> tuple:
    path = D.support_path(draw, fold, shot, data)
    meta = read(path / 'metadata.json')
    if (meta.get('scheme') != D.VERSION or meta.get('target_sampling_rate_hz') != 12000 or
        (meta['draw'], meta['fold'], meta['n_shot']) != (draw, fold, shot) or
        meta['source_audit_sha256'] != P.file_hash(data / 'source_audit.json')):
        raise ValueError('Not this harmonized data protocol')
    arrays = {}
    for name in D.ARRAY_NAMES:
        file = path / f'{name}.npy'
        value = np.load(file, allow_pickle=False)
        if (P.file_hash(file) != meta['file_sha256'][file.name] or
            P.array_hash(value) != meta['array_sha256'][name] or not np.isfinite(value).all()):
            raise ValueError('Changed prepared support/validation/test')
        arrays[name] = value
    n_test = len(arrays['test_y']) // 10
    for part, n in (('train', shot), ('val', 20), ('test', n_test)):
        if (arrays[f'{part}_X'].shape != (10*n, 1024) or
            not np.array_equal(np.bincount(arrays[f'{part}_y'], minlength=10), np.full(10, n))):
            raise ValueError('Invalid balanced split shape or labels')
    if n_test != meta['common_windows_per_record']:
        raise ValueError('Test count does not match explicit source preparation')
    return arrays, meta, path


def run_svm(out: Path = OUT, data: Path = DATA) -> None:
    dest = out / 'svm'
    dest.mkdir(parents=True, exist_ok=True)
    audit = read(data / 'source_audit.json')
    if audit['scheme'] != D.VERSION:
        raise ValueError('Cannot use historical CWRU splits')
    support_meta = {}
    # Source reconstruction is independent of generator and classifier artifacts.
    for draw, fold, shot in itertools.product(range(3), range(4), (1, 3, 5)):
        D.verify_support(draw, fold, shot, data_root=data, source_root=P.WORKSPACE)
        path = D.support_path(draw, fold, shot, data) / 'metadata.json'
        support_meta[f'{draw}/{fold}/{shot}'] = P.file_hash(path)
    code_files = [Path(__file__), Path(S.__file__)]
    payload = dict(version='harmonized-12k-feature-svm-v1', feature_names=S.FEATURES, grid=S.GRID,
        selection='first maximum validation accuracy; train-only StandardScaler; no refit with validation',
        train_labels_per_class='K', validation_labels_per_class=20, settings=36,
        source_audit_sha256=P.file_hash(data / 'source_audit.json'), split_metadata=support_meta,
        code_sha256={p.name: P.file_hash(p) for p in code_files}, numpy=np.__version__, sklearn=S.sklearn.__version__)
    fingerprint = P.object_hash(payload)
    manifest_path = dest / 'manifest.json'
    if manifest_path.exists() and read(manifest_path)['fingerprint'] != fingerprint:
        raise ValueError('SVM protocol/code/data changed; use a new output directory')
    if not manifest_path.exists():
        P.dump(manifest_path, dict(fingerprint=fingerprint, payload=payload, created_utc=P.now()))
        for p in code_files:
            (dest / p.name).write_bytes(p.read_bytes())
    for draw, fold, shot in itertools.product(range(3), range(4), (1, 3, 5)):
        key = f'd{draw}_f{fold}_k{shot}'
        folder = dest / key
        result_path = folder / 'result.json'
        if result_path.exists():
            saved = read(result_path)
            if saved['fingerprint'] != fingerprint:
                raise ValueError('SVM resume fingerprint mismatch')
            for name, digest in saved['files'].items():
                if P.file_hash(folder / name) != digest:
                    raise ValueError('Changed SVM result artifact')
            continue
        start = time.perf_counter()
        arrays, meta, split = load_split(draw, fold, shot, data)
        feature_start = time.perf_counter()
        train, val = S.features(arrays['train_X']), S.features(arrays['val_X'])
        feature_sec = time.perf_counter() - feature_start
        fit_start = time.perf_counter()
        scaler, model, grid = S.select_model(train, arrays['train_y'], val, arrays['val_y'])
        fit_sec = time.perf_counter() - fit_start
        test_start = time.perf_counter()
        pred = model.predict(scaler.transform(S.features(arrays['test_X'])))
        test_sec = time.perf_counter() - test_start
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / 'predictions.npz', true=arrays['test_y'], pred=pred)
        joblib.dump(dict(scaler=scaler, classifier=model, features=S.FEATURES), folder / 'model.joblib')
        row = dict(draw=draw, bundle=f'draw{draw}', fold=fold, shot=shot, method='feature_svm',
            **metrics(arrays['test_y'], pred), selected_C=model.C, selected_gamma=model.gamma, grid=grid,
            scaler_fit_samples=int(scaler.n_samples_seen_), scaler_mean=scaler.mean_.tolist(), scaler_scale=scaler.scale_.tolist(),
            train_val_features_sec=feature_sec, grid_fit_predict_sec=fit_sec, test_features_predict_sec=test_sec,
            elapsed_sec=time.perf_counter() - start, fingerprint=fingerprint, n_test=len(pred),
            split_metadata_sha256=P.file_hash(split / 'metadata.json'), sources=meta['array_sha256'],
            processor=platform.processor(), finished_utc=P.now(),
            files={p.name: P.file_hash(p) for p in (folder / 'predictions.npz', folder / 'model.joblib')})
        P.dump(result_path, row)
        print(f'SVM {key} acc={row["accuracy"]:.6f} fault_acc={row["fault_conditional_accuracy"]:.6f}', flush=True)
    P.dump(dest / 'status.json', dict(complete=True, completed=36, fingerprint=fingerprint, finished_utc=P.now()))


def require_complete(classification: Path, out: Path) -> dict:
    manifest_path = classification / 'manifest.json'
    if not manifest_path.exists():
        P.dump(out / 'status.json', dict(complete=False, reason='classification_manifest_missing'))
        raise RuntimeError('Main analysis blocked until the harmonized classification campaign is complete')
    manifest = read(manifest_path)
    payload = manifest['payload']
    expected = {H.tag(k) for k in H.matrix(False)}
    actual_plan = {H.tag(k) for k in payload['protocol']['matrix']}
    actual = {p.stem for p in (classification / 'runs').glob('*.json')}
    if (P.object_hash(payload) != manifest['fingerprint'] or payload['protocol']['smoke_only'] or
        payload['protocol']['target_sampling_rate'] != 12000 or actual_plan != expected):
        raise ValueError('Wrong or corrupt harmonized classifier protocol')
    if actual != expected:
        P.dump(out / 'status.json', dict(complete=False, completed=len(actual & expected), planned=len(expected),
            missing=sorted(expected - actual), unexpected=sorted(actual - expected)))
        raise RuntimeError(f'No main results: {len(actual & expected)}/{len(expected)} classification records')
    return manifest


def scopes(draw: int) -> list[dict]:
    definitions = []
    for k in (1, 3, 5):
        definitions.append(('main', 'dual', k, METHODS, A.PRIMARY))
        if draw == 0:
            definitions.append(('repeat', 'dual', k, METHODS + ('repeat',),
                (('repeat', 'none'), ('diffusion', 'repeat'), ('jitter', 'repeat'), ('mix', 'repeat'))))
            definitions.append(('raw', 'raw', k, ('none', 'mix'), (('mix', 'none'),)))
    if draw == 0:
        definitions.append(('standardization', 'dual', 1,
            ('diffusion', 'mix', 'diffusion_zscore', 'mix_zscore'),
            (('diffusion_zscore', 'diffusion'), ('mix_zscore', 'mix'))))
    return [dict(name=f'{backbone}_{kind}_k{k}', kind=kind, backbone=backbone, shot=k,
        folds=list(range(4)), seeds=list(range(3)), methods=methods, comparisons=comparisons,
        expected=[(f, k, backbone, m, s) for f, m, s in itertools.product(range(4), methods, range(3))])
        for kind, backbone, k, methods, comparisons in definitions]


def summary_statistics(rows: list[dict], out: Path) -> tuple:
    summaries, folds, contrasts, paired = [], [], [], []
    previous = A.METRICS
    try:
        A.METRICS = METRICS
        for draw in range(3):
            indexed = {A.key(r): r for r in rows if r['draw'] == draw}
            calculated = A.calculate(scopes(draw), indexed, False)
            for target, records in zip((summaries, folds, contrasts, paired), calculated):
                target.extend(dict(draw=draw, bundle=f'draw{draw}', **r) for r in records)
    finally:
        A.METRICS = previous
    return (csv(out, 'method-summary.csv', summaries), csv(out, 'fold-summary.csv', folds),
            csv(out, 'paired-contrasts.csv', contrasts), csv(out, 'paired-seed-differences.csv', paired))


def prediction_details(rows: list[dict], classification: Path, out: Path) -> tuple:
    classes, counts, runs = [], [], []
    for row in rows:
        with np.load(classification / row['artifacts']['predictions']['path']) as data:
            true, pred = data['true'], data['pred']
        recalculated = metrics(true, pred)
        if any(abs(row[m] - recalculated[m]) > 1e-12 for m in METRICS):
            raise ValueError('Unexpected metric after validation')
        key = dict(bundle=f'draw{row["draw"]}', fold=row['fold'], shot=row['shot'],
                   backbone=row['backbone'], method=row['method'], seed=row['seed'])
        precision, recall, f1, support = precision_recall_fscore_support(true, pred, labels=range(10), zero_division=0)
        for c in range(10):
            classes.append(dict(key, class_id=c, class_name=D.CLASSES[c], precision_pct=100*precision[c],
                recall_pct=100*recall[c], f1_pct=100*f1[c], n_test=int(support[c])))
        cm = confusion_matrix(true, pred, labels=range(10))
        for c, j in itertools.product(range(10), range(10)):
            counts.append(dict(key, true_class=D.CLASSES[c], pred_class=D.CLASSES[j], count=int(cm[c,j])))
        runs.append(dict(key, accuracy_pct=100*row['accuracy'], f1_macro_pct=100*row['f1_macro'],
            fault_conditional_accuracy_pct=100*row['fault_conditional_accuracy'], n_test=len(true),
            elapsed_sec=row['elapsed_sec'], preprocessing_sec=row['preprocessing_sec'], training_sec=row['training_sec'],
            test_evaluation_sec=row['test_evaluation_sec'], model_params=row['model_params'], gpu=row['gpu'],
            samples_seen=row['samples_seen'],
            cwt_cache_all_hit=all(c['cache_hit'] for c in row['cache'].values()) if row['cache'] else None))
    return csv(out, 'class-metrics.csv', classes), csv(out, 'confusion-counts.csv', counts), csv(out, 'run-metrics-cost.csv', runs)


def class_contrasts(classes: pd.DataFrame, out: Path) -> pd.DataFrame:
    all_rows = []
    for bundle, k, (method, baseline), c in itertools.product(SCOPES, (1, 3, 5), E.CONTRASTS, range(10)):
        part = classes[(classes.bundle == bundle) & (classes.backbone == 'dual') & (classes.shot == k) & (classes.class_id == c)]
        a = part[part.method == method].pivot(index='fold', columns='seed', values='recall_pct')
        b = part[part.method == baseline].pivot(index='fold', columns='seed', values='recall_pct')
        if a.shape != (4, 3) or b.shape != (4, 3):
            raise ValueError('Missing full class contrast')
        delta = (a-b).to_numpy()
        low, high = A.bootstrap(delta, f'12k/{bundle}/{k}/{method}/{baseline}/{c}')
        all_rows.append(dict(bundle=bundle, shot=k, contrast=f'{method}-{baseline}', class_id=c, class_name=D.CLASSES[c],
            n_folds=4, n_seeds=3, recall_difference_pp=float(delta.mean()),
            conditional_seed_ci_low=low, conditional_seed_ci_high=high,
            positive_folds=int(np.sum(delta.mean(1)>1e-12)), negative_folds=int(np.sum(delta.mean(1)<-1e-12))))
    return csv(out, 'class-contrasts-common3.csv', all_rows)


def generation_details(manifest: dict, out: Path) -> tuple:
    rows, costs = [], []
    paths = manifest['payload']['paths']
    for draw, fold, k in itertools.product(range(3), range(4), (1, 3, 5)):
        key = dict(draw=draw, fold=fold, shot=k, method='none')
        arrays, info = H.load_arrays(key, Path(paths['data_root']), Path(paths['generator_root']))
        if info != manifest['payload']['sources'][H.source_key(key)]:
            raise ValueError('Generator/source changed after classification freeze')
        pool = Path(info['pool_dir'])
        fake = np.load(pool / 'fake_X.npy', allow_pickle=False)
        fake_y = np.load(pool / 'fake_y.npy', allow_pickle=False)
        for c in range(10):
            rows.append(dict(bundle=f'draw{draw}', fold=fold, shot=k, class_id=c, class_name=D.CLASSES[c],
                **E.pool_metrics(arrays['real_X'][arrays['real_y']==c], fake[fake_y==c])))
        gen = pool.parents[1]
        for stage, filename in (('generator_training', 'training_complete.json'), ('generator_sampling_and_pool_save', 'generation_complete.json')):
            receipt = read(gen / filename)
            if receipt['config_sha256'] != P.file_hash(gen / 'config.json'):
                raise ValueError('Wrong generator timing source')
            costs.append(dict(bundle=f'draw{draw}', fold=fold, shot=k, stage=stage,
                elapsed_sec=receipt['elapsed_seconds'], peak_cuda_allocated_bytes=receipt['peak_cuda_allocated_bytes'],
                optimizer_updates=receipt.get('optimizer_updates'), source_sha256=P.file_hash(gen/filename)))
    return csv(out, 'generation-diagnostics.csv', rows), csv(out, 'generator-cost.csv', costs)


def svm_details(out: Path) -> pd.DataFrame:
    path = out / 'svm'
    manifest = read(path / 'manifest.json')
    if P.object_hash(manifest['payload']) != manifest['fingerprint'] or not read(path/'status.json')['complete']:
        raise ValueError('SVM results incomplete or corrupt')
    rows = []
    for draw, fold, k in itertools.product(range(3), range(4), (1, 3, 5)):
        folder = path / f'd{draw}_f{fold}_k{k}'
        row = read(folder / 'result.json')
        if (row['draw'], row['fold'], row['shot']) != (draw,fold,k) or row['fingerprint'] != manifest['fingerprint']:
            raise ValueError('Wrong SVM source')
        if row['scaler_fit_samples'] != 10*k:
            raise ValueError('SVM scaler used more than support')
        for name, digest in row['files'].items():
            if P.file_hash(folder/name) != digest:
                raise ValueError('Changed SVM artifact')
        with np.load(folder/'predictions.npz') as data:
            if P.array_hash(data['true']) != row['sources']['test_y']:
                raise ValueError('Changed SVM target')
            measured = metrics(data['true'], data['pred'])
        if any(abs(row[m]-measured[m]) > 1e-12 for m in METRICS):
            raise ValueError('Changed SVM metrics')
        rows.append({n: row[n] for n in ('draw','bundle','fold','shot',*METRICS,'n_test','selected_C',
            'selected_gamma','train_val_features_sec','grid_fit_predict_sec','test_features_predict_sec','elapsed_sec')})
    return csv(out, 'svm-results.csv', rows)


def backbone_comparison(rows: list[dict], out: Path) -> pd.DataFrame:
    indexed = {(r['draw'],r['fold'],r['shot'],r['backbone'],r['method'],r['seed']):r for r in rows}
    result = []
    for shot, method, metric in itertools.product((1,3,5), ('none','mix'), METRICS):
        delta = np.array([[100*(indexed[(0,f,shot,'dual',method,s)][metric] -
            indexed[(0,f,shot,'raw',method,s)][metric]) for s in range(3)] for f in range(4)])
        low,high = A.bootstrap(delta, f'12k/backbone/{shot}/{method}/{metric}')
        result.append(dict(shot=shot, method=method, metric=metric, contrast='dual-raw',
            mean_difference_pp=float(delta.mean()), conditional_seed_ci_low=low,conditional_seed_ci_high=high,
            positive_folds=int(np.sum(delta.mean(1)>1e-12)),negative_folds=int(np.sum(delta.mean(1)<-1e-12))))
    return csv(out,'backbone-contrasts.csv',result)


def write_summary_tables(out: Path, generation: pd.DataFrame, costs: pd.DataFrame,
                         runs: pd.DataFrame, svm: pd.DataFrame) -> None:
    svm_summary = svm.groupby(['bundle','shot']).agg(accuracy=('accuracy','mean'),f1_macro=('f1_macro','mean'),
        fault_conditional_accuracy=('fault_conditional_accuracy','mean'),fold_sd=('accuracy','std'),
        fold_min=('accuracy','min'),fold_max=('accuracy','max'),n_folds=('fold','size')).reset_index()
    csv(out,'svm-summary.csv',svm_summary)
    gen_summary = generation.groupby(['bundle','shot']).agg(rms_ratio=('rms_ratio','mean'),
        rms_min=('rms_ratio','min'),rms_max=('rms_ratio','max'),psd_js_distance=('psd_js_distance','mean'),
        psd_correlation=('psd_correlation','mean')).reset_index()
    csv(out,'generation-summary.csv',gen_summary)
    runtime = runs.groupby(['bundle','backbone','shot','method']).agg(n_runs=('elapsed_sec','size'),
        total_median_sec=('elapsed_sec','median'),train_median_sec=('training_sec','median'),
        train_q25_sec=('training_sec',lambda x:x.quantile(.25)),train_q75_sec=('training_sec',lambda x:x.quantile(.75)),
        preprocess_median_sec=('preprocessing_sec','median'),test_evaluation_median_sec=('test_evaluation_sec','median')).reset_index()
    csv(out,'classifier-cost-summary.csv',runtime)
    gen_cost = costs.groupby(['shot','stage']).agg(n=('elapsed_sec','size'),median_sec=('elapsed_sec','median'),
        q25_sec=('elapsed_sec',lambda x:x.quantile(.25)),q75_sec=('elapsed_sec',lambda x:x.quantile(.75)),
        sum_sec=('elapsed_sec','sum')).reset_index()
    csv(out,'generator-cost-summary.csv',gen_cost)


def final_figures(out: Path) -> None:
    import paper_final_figures as F
    F.OUT=out/'final_figures';F.OUT.mkdir(parents=True,exist_ok=True)
    F.BUNDLES=SCOPES;F.SUPPORT={b:f'S{i}' for i,b in enumerate(SCOPES)}
    spec=F.configure()
    produced=[F.flow_figure(spec),F.paired_figure(pd.read_csv(out/'run-metrics-cost.csv'),spec),
        F.class_figure(pd.read_csv(out/'class-contrasts-common3.csv'),spec),
        generation_figure(pd.read_csv(out/'generation-diagnostics.csv'),F,spec)]
    P.dump(F.OUT/'export-verification.json',dict(protocol='harmonized-12k-only',figures=produced,
        source_sha256={p.name:P.file_hash(p) for p in (out/'run-metrics-cost.csv',out/'class-contrasts-common3.csv',out/'generation-diagnostics.csv')}))


def generation_figure(data: pd.DataFrame, F, spec):
    """Same compact composition, with bounds derived from every new pool."""
    import matplotlib.pyplot as plt
    if len(data)!=360 or not np.isfinite(data.rms_ratio).all() or min(data.rms_ratio)<=0:
        raise ValueError('Expected all positive finite RMS diagnostics')
    low=min(.65,float(data.rms_ratio.min())*.88)
    high=max(1.2,float(data.rms_ratio.max())*1.12)
    ticks=[x*10.**e for e in range(-8,9) for x in (1,2,5) if low<=x*10.**e<=high]
    if len(ticks)>6:ticks=ticks[::2]
    fig,axes=plt.subplots(3,2,figsize=(160/25.4,5.5))
    fig.subplots_adjust(left=.12,right=.985,top=.96,bottom=.085,wspace=.32,hspace=.28)
    for i,bundle in enumerate(SCOPES):
        for j,metric in enumerate(('rms_ratio','psd_js_distance')):
            ax=axes[i,j]
            for x,k in enumerate((1,3,5)):
                part=data[(data.bundle==bundle)&(data.shot==k)].sort_values(['fold','class_id'])
                if len(part)!=40:raise ValueError('Incomplete generation diagnostic group')
                values=part[metric].to_numpy()
                ax.scatter(x+np.tile(np.linspace(-.16,.16,10),4),values,s=8,alpha=.5,color='#0072B2',linewidths=0)
                ax.plot([x-.21,x+.21],[values.mean()]*2,color='black',linewidth=1.5)
            ax.text(.025,.94,f'S{i}',transform=ax.transAxes,va='top',fontsize=9,
                    bbox=dict(facecolor='white',edgecolor='none',alpha=.8,pad=1))
            ax.set_xticks(range(3),(1,3,5));ax.set_xlim(-.45,2.45)
            if i==2:ax.set_xlabel('每类支持样本数 K')
            if metric=='rms_ratio':
                ax.set_yscale('log');ax.set_ylim(low,high)
                ax.set_yticks(ticks,[f'{v:g}' for v in ticks]);ax.minorticks_off()
                ax.set_ylabel('RMS 比（生成/支持）');ax.axhline(1,color='#888888',ls='--',lw=.7)
            else:
                ax.set_ylim(0,1);ax.set_yticks([0,.25,.5,.75,1],['0','0.25','0.5','0.75','1'])
                ax.set_ylabel('PSD 的 JS 距离')
            ax.tick_params(length=2,pad=2);ax.grid(axis='y',lw=.5,alpha=.18)
    return F.export(fig,'figure-03-generation-cn',5.5,spec)


def analyze(out: Path=OUT, classification: Path=ROOT/'classification') -> None:
    out.mkdir(parents=True,exist_ok=True)
    manifest=require_complete(classification,out)
    rows=H.read_valid_rows(classification,manifest)
    if len(rows)!=564:
        raise ValueError('Incomplete verified classification rows')
    summary_statistics(rows, out)
    classes, _, runs = prediction_details(rows, classification, out)
    class_contrasts(classes,out)
    generation,costs=generation_details(manifest,out)
    svm=svm_details(out)
    if read(out/'svm/manifest.json')['payload']['source_audit_sha256']!=P.file_hash(
            Path(manifest['payload']['paths']['data_root'])/'source_audit.json'):
        raise ValueError('SVM and neural classifiers do not share the data preparation audit')
    backbone_comparison(rows, out)
    write_summary_tables(out, generation, costs, runs, svm)
    final_figures(out)
    P.dump(out/'verification.json',dict(complete=True,created_utc=P.now(),n_classifiers=564,n_generators=36,n_svm=36,
        classification_fingerprint=manifest['fingerprint'],analysis_code_sha256=P.file_hash(Path(__file__)),
        source_audit_sha256=P.file_hash(Path(manifest['payload']['paths']['data_root'])/'source_audit.json'),
        test_counts=sorted(runs.n_test.unique().tolist()),old_protocol_results_included=False))
    P.dump(out/'status.json',dict(complete=True,completed=564,finished_utc=P.now()))
    print(f'COMPLETE: {out}',flush=True)


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=('svm','analyze','all'),default='all')
    p.add_argument('--output',type=Path,default=OUT)
    p.add_argument('--data-root',type=Path,default=DATA)
    p.add_argument('--classification-root',type=Path,default=ROOT/'classification')
    args=p.parse_args()
    if args.phase in ('svm','all'):run_svm(args.output,args.data_root)
    if args.phase in ('analyze','all'):analyze(args.output,args.classification_root)


if __name__=='__main__':main()
