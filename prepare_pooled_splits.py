#!/usr/bin/env python3
"""Pool existing train/val/test CSVs; create reproducible pooled 70/15/15 CSVs.

This does NOT read GDFs or overwrite the original CSVs.

If the source CSVs contain subject/session/run metadata, use the SAME per-subject,
whole-run allocation as the earlier pooled Colab notebook (76/16/16 runs with
full BCI-IV-2a data). Otherwise, because the saved 22-channel CSVs contain NO
run identifiers, perform stratified trial-level splitting with clear warnings.

Output model-facing CSVs retain the header expected by training_common.py:
  subject,label,ch01_t0000,...,ch22_tXXXX
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

INPUT_NAMES = ('train', 'val', 'test')
N_CHANNELS = 22


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-dir', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--force', action='store_true', help='Replace pooled outputs, NEVER source CSVs')
    parser.add_argument('--skip-duplicate-check', action='store_true')
    return parser.parse_args()


def load_inputs(root):
    frames, feature_columns = [], None
    metadata_fields = ('subject', 'label', 'session', 'run', 'trial_index')
    for name in INPUT_NAMES:
        path = root / f'{name}.csv'
        if not path.is_file():
            raise FileNotFoundError(f'Missing input file: {path}')
        cols = pd.read_csv(path, nrows=0).columns.tolist()
        if 'subject' not in cols or 'label' not in cols:
            raise ValueError(f'{path.name}: expected subject and label columns')
        features = [c for c in cols if c not in metadata_fields]
        if len(features) == 0 or len(features) % N_CHANNELS:
            raise ValueError(f'{path.name}: expected 22 x time EEG feature columns')
        n_times = len(features) // N_CHANNELS
        canonical = [f'ch{ch:02d}_t{t:04d}' for ch in range(1, N_CHANNELS+1)
                     for t in range(n_times)]
        if features != canonical:
            raise ValueError(f'{path.name}: feature columns are not channel-major 22 x time')
        if feature_columns is None:
            feature_columns = features
        elif features != feature_columns:
            raise ValueError('The source CSV files have inconsistent EEG feature columns')

        dtype = {c: np.float32 for c in features}
        dtype.update({'subject': np.int16, 'label': np.int8})
        if 'session' in cols:
            dtype['session'] = 'string'
        for key in ('run', 'trial_index'):
            if key in cols:
                dtype[key] = np.int32
        print(f'Loading {path.name} ...', flush=True)
        frame = pd.read_csv(path, dtype=dtype, low_memory=False)
        frame['source_file'] = path.name
        frame['source_row'] = np.arange(len(frame), dtype=np.int32)
        frames.append(frame)
        print(f'  {len(frame):,} trials; {n_times} samples x 22 channels', flush=True)

    original = pd.concat(frames, ignore_index=True)
    del frames
    if original.empty or not original['label'].isin(range(4)).all():
        raise ValueError('Empty dataset or unexpected labels (expected 0,1,2,3)')
    if not original['subject'].between(1, 9).all():
        raise ValueError('Subject values must be integers 1..9')
    if not np.isfinite(original[feature_columns].to_numpy(dtype=np.float32)).all():
        raise ValueError('NaN/Inf EEG features found in pooled data')
    print(f'Total loaded: {len(original):,} trials', flush=True)
    return original, feature_columns


def check_duplicates(df, features):
    """Reject exact duplicate EEG feature vectors to avoid train/test leakage."""
    print('Checking for duplicated EEG trials (float32 fingerprints) ...', flush=True)
    values = df[features].to_numpy(dtype=np.float32, copy=False)
    seen = {}
    duplicates = []
    for index in range(len(values)):
        digest = hashlib.blake2b(np.ascontiguousarray(values[index]).tobytes(),
                                 digest_size=16).digest()
        if digest in seen:
            duplicates.append((seen[digest], index))
        else:
            seen[digest] = index
    if duplicates:
        examples = duplicates[:5]
        raise ValueError(f'Found {len(duplicates)} duplicate EEG trial pairs; first pairs: '
                         f'{examples}. Resolve input duplication before splitting.')
    print('No exact duplicate EEG trials detected.', flush=True)


def previous_pooled_run_allocation(df, seed):
    """Mirror original 9-subject/12-runs-each pooled notebook algorithm."""
    subjects = sorted(df['subject'].unique().astype(int).tolist())
    if subjects != list(range(1, 10)):
        raise ValueError('Run-wise reproduction requires all nine subjects A01...A09.')
    sessions = {'T', 'E'}
    for sid in subjects:
        per_sid = df.loc[df['subject'] == sid]
        if set(per_sid['session'].astype(str)) != sessions:
            raise ValueError(f'A{sid:02d}: expected both sessions T and E')
        for sess in ('T', 'E'):
            block = per_sid[per_sid['session'] == sess]
            runs = set(block['run'].astype(int))
            if runs != set(range(1, 7)):
                raise ValueError(f'A{sid:02d}{sess}: expected runs 1..6, found {sorted(runs)}')
            # The previous pooled notebook assumes 48 trials per run.
            observed = block.groupby('run').size()
            if not (observed == 48).all():
                raise ValueError(f'A{sid:02d}{sess}: expected all runs to have 48 trials; '
                                 'the source may have dropped artifact trials. '
                                 'Use complete source CSVs or a trial-level split.')
    if 'trial_index' in df.columns:
        dup_keys = df.duplicated(subset=['subject', 'session', 'trial_index'])
        if dup_keys.any():
            raise ValueError('Duplicate subject/session/trial_index metadata in source CSVs')
    rng = np.random.default_rng(seed)
    subject_order = rng.permutation(np.array(subjects)).tolist()
    plan = {sid: {'train': 8, 'val': 2, 'test': 2} for sid in subjects}
    n_runs = len(subjects)*12
    target_train = round(.70*n_runs)
    target_val = round(.15*n_runs)
    target_test = n_runs - target_train - target_val
    for donor, target in (('val', target_val), ('test', target_test)):
        to_move = 2*len(subjects) - target
        for sid in subject_order:
            if not to_move:
                break
            if plan[sid]['train'] == 8 and plan[sid][donor] == 2:
                plan[sid]['train'] += 1
                plan[sid][donor] -= 1
                to_move -= 1
        if to_move:
            raise RuntimeError('Could not reproduce run allocation')
    run_keys = {name:set() for name in INPUT_NAMES}
    for pos, sid in enumerate(subject_order):
        available = {sess:rng.permutation(np.arange(1,7)).tolist() for sess in ('T','E')}
        n_val, n_test = plan[sid]['val'], plan[sid]['test']
        val_sessions = ['T','E'] if n_val == 2 else ['T' if pos % 2 == 0 else 'E']
        if n_test == 2:
            test_sessions = ['T','E']
        elif n_val == 1:
            test_sessions = ['E' if val_sessions[0] == 'T' else 'T']
        else:
            test_sessions = ['E' if pos % 2 == 0 else 'T']
        for sess in val_sessions:
            run_keys['val'].add((sid, sess, available[sess].pop()))
        for sess in test_sessions:
            run_keys['test'].add((sid, sess, available[sess].pop()))
        for sess in ('T','E'):
            for run in available[sess]:
                run_keys['train'].add((sid,sess,run))
    mapping = {key:sp for sp in INPUT_NAMES for key in run_keys[sp]}
    keys = list(zip(df['subject'].astype(int), df['session'].astype(str), df['run'].astype(int)))
    if len(mapping) != 108 or len(keys) != 5184:
        raise RuntimeError('Unexpected metadata or size while reproducing run-wise split')
    groups = np.array([mapping[key] for key in keys])
    return {s: np.flatnonzero(groups == s) for s in INPUT_NAMES}, 'grouped_by_recording_run', []


def split_trials(df, seed):
    """Stratify at subject/class/original-session level, preserving exact proportions."""
    n = len(df)
    # CSVs from the earlier official T->E protocol: old train+val=T, old test=E.
    session_guess = df['source_file'].map({'train.csv':'T','val.csv':'T','test.csv':'E'})
    df['inferred_session'] = session_guess
    if session_guess.isna().any():
        raise RuntimeError('Unexpected source file values')
    stratify = (df['subject'].astype(str) + '_' + df['label'].astype(str)
                + '_' + session_guess)
    # Robust fallback if an uncommon class/subject/session cell is too small.
    key_counts = stratify.value_counts()
    warnings = [
        'No run IDs in source CSVs: this is NOT the prior run-wise 70/15/15 split.',
        'Trial-level stratification can share recording runs between train/val/test.',
        'Original source assumption: train.csv and val.csv are T-session; test.csv is E-session.',
        'Previously discarded trials cannot be recovered by pooling existing CSVs.',
    ]
    if (key_counts < 4).any():
        stratify = df['subject'].astype(str) + '_' + df['label'].astype(str)
        warnings.append('Some subject/class/session strata were too small; used subject/class strata.')
    n_train = round(.70 * n)
    n_val = round(.15 * n)
    all_indices = np.arange(n)
    i_train, i_other = train_test_split(all_indices, train_size=n_train,
                                       random_state=seed, stratify=stratify)
    i_val, i_test = train_test_split(i_other, train_size=n_val,
                                    random_state=seed+1,
                                    stratify=stratify.iloc[i_other])
    return {'train':np.sort(i_train),'val':np.sort(i_val),'test':np.sort(i_test)}, \
        'subject_class_session_stratified_trial_level', warnings


def split_indices(df, seed):
    columns = set(df.columns)
    if {'session','run'}.issubset(columns) and df['session'].notna().all() and df['run'].notna().all():
        return previous_pooled_run_allocation(df, seed)
    return split_trials(df, seed)


def standardize_train_only(df, feats, index_sets):
    """Re-estimate statistics on the NEW train split, never validation or test.

    Source CSVs were already standardized against a different T-only train split;
    restandardizing from the new pooled training split updates that reference.
    """
    n_times = len(feats) // N_CHANNELS
    all_x = df[feats].to_numpy(dtype=np.float32, copy=True)
    y_sub = df['subject'].to_numpy(dtype=np.int16)
    stats = {}
    for sid in sorted(np.unique(y_sub)):
        train_i = index_sets['train'][y_sub[index_sets['train']] == sid]
        if not len(train_i):
            raise ValueError(f'No pooled training samples for A{int(sid):02d}')
        train_samples = all_x[train_i].reshape(-1, N_CHANNELS, n_times)
        mu = train_samples.mean(axis=(0,2), dtype=np.float64).astype(np.float32)
        sigma = train_samples.std(axis=(0,2), dtype=np.float64).astype(np.float32)
        sigma = np.maximum(sigma, 1e-6)
        stats[int(sid)] = (mu, sigma)
        # Transform each subject using only its NEW pooled training statistics.
        local = np.flatnonzero(y_sub == sid)
        arr = all_x[local].reshape(-1, N_CHANNELS, n_times)
        arr -= mu[None,:,None]
        arr /= sigma[None,:,None]
        all_x[local] = arr.reshape(len(local), -1)
    return all_x, stats


def write_split_csvs(df, features, data, index_sets, dest):
    columns = ['subject','label'] + features
    for name, idx in index_sets.items():
        path = dest / f'{name}.csv'
        for offset in range(0, len(idx), 96):
            chunk = idx[offset:offset+96]
            table = pd.DataFrame(data[chunk], columns=features)
            table.insert(0,'label',df['label'].to_numpy(dtype=np.int64)[chunk])
            table.insert(0,'subject',df['subject'].to_numpy(dtype=np.int64)[chunk])
            table.to_csv(path, mode='w' if offset == 0 else 'a',
                         header=(offset == 0), index=False, float_format='%.9g')
        print(f'Wrote {path}: {len(idx):,} rows', flush=True)
        if pd.read_csv(path, nrows=0).columns.tolist() != columns:
            raise RuntimeError(f'Unexpected output header for {path}')


def main():
    args = parse_args()
    root = args.project_dir.expanduser().resolve()
    target = (args.output_dir or (root / 'pooled_70_15_15')).expanduser().resolve()
    if target == root or target in (root / 'train.csv',root / 'val.csv',root / 'test.csv'):
        raise ValueError('Output must be a subdirectory, never the source directory')
    if not target.is_relative_to(root):
        raise ValueError(f'Output folder must remain inside the project root: {root}')
    source = {root/f'{name}.csv' for name in INPUT_NAMES}
    if any((target/f'{name}.csv') in source for name in INPUT_NAMES):
        raise RuntimeError('Refusing to overwrite original CSVs')
    target.mkdir(parents=True, exist_ok=True)
    (root/'outputs'/'pooled').mkdir(parents=True, exist_ok=True)
    existing = [target/f'{s}.csv' for s in INPUT_NAMES if (target/f'{s}.csv').exists()]
    if existing and not args.force:
        raise FileExistsError(f'Pooled split already exists at {target}. '
                              'To deliberately regenerate it, specify --force; '
                              'do not mix old checkpoints with the regenerated data.')

    df, features = load_inputs(root)
    if not args.skip_duplicate_check:
        check_duplicates(df, features)
    sets, policy, warnings = split_indices(df, args.seed)
    n = len(df)
    assert sum(len(idx) for idx in sets.values()) == n
    for a,b in (('train','val'),('train','test'),('val','test')):
        assert not np.intersect1d(sets[a],sets[b]).size
    print(f'SPLIT POLICY: {policy}', flush=True)
    for warning in warnings:
        print('WARNING:', warning, file=sys.stderr, flush=True)
    for split, indices in sets.items():
        print(f'  {split:5s}: {len(indices):5d} trials ({len(indices)/n:.2%})', flush=True)

    print('Re-normalizing EEG using only the NEW training data ...', flush=True)
    normalized, stats = standardize_train_only(df, features, sets)
    write_split_csvs(df, features, normalized, sets, target)
    stats_file = target/'training_normalization.npz'
    np.savez(stats_file, **{f'subject_{sid:02d}_{name}':a for sid,(mu,sigma) in stats.items()
                            for name,a in (('mean',mu),('std',sigma))})

    metadata_cols = [x for x in ('subject','label','session','run','trial_index',
                                 'inferred_session','source_file','source_row') if x in df.columns]
    manifest_parts = []
    for name, idx in sets.items():
        frame = df.iloc[idx][metadata_cols].copy()
        frame.insert(0,'pooled_split',name)
        manifest_parts.append(frame)
    pd.concat(manifest_parts,ignore_index=True).to_csv(target/'split_manifest.csv',index=False)

    summary_rows = []
    for name, idx in sets.items():
        f = df.iloc[idx]
        for sid in sorted(df['subject'].unique()):
            for label in range(4):
                summary_rows.append({'split':name,'subject':int(sid),'label':label,
                                     'trials':int(((f['subject']==sid)&(f['label']==label)).sum())})
    pd.DataFrame(summary_rows).to_csv(target/'split_subject_class_counts.csv',index=False)
    data_report = {'seed':args.seed,'policy':policy,'total_samples':n,
                   'n_times':len(features)//N_CHANNELS,
                   'split_counts':{s:len(ids) for s,ids in sets.items()},
                   'split_percentages':{s:round(100*len(ids)/n,4) for s,ids in sets.items()},
                   'warnings':warnings,
                   'input_files':[str(root/f'{s}.csv') for s in INPUT_NAMES],
                   'note':'Class labels unchanged; new train-only subject/channel normalization.'}
    with (target/'split_report.json').open('w') as f:
        json.dump(data_report,f,indent=2)
    print(f'\nPooled experiment CSVs ready: {target}', flush=True)
    print('Original train.csv, val.csv, test.csv have NOT been modified.', flush=True)


if __name__ == '__main__':
    main()
