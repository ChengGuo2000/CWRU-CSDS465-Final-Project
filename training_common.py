"""Shared, leakage-aware CSV pipeline and evaluation for CSDS 465 CNN comparisons.

Input: train.csv, val.csv, test.csv in the project root. The files must already
be preprocessed and contain 'subject', 'label', followed by channel-major EEG
samples, e.g. ch01_t0000 ... ch22_t0499. NO GDF reading, splitting, or
normalization is performed here. Every model uses identical training settings.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import random
import signal
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, classification_report,
                             cohen_kappa_score, confusion_matrix, f1_score)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

CLASS_NAMES = ('Left hand', 'Right hand', 'Feet', 'Tongue')
NUM_CLASSES = 4
N_CHANNELS = 22
_STOP_REQUESTED = False


def on_usr1(signum, frame):
    """Ask the training loop to checkpoint after the ongoing epoch."""
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print(f'Got signal {signum}; will checkpoint at end of this epoch.', flush=True)


def parse_args():
    p = argparse.ArgumentParser(description='Train one EEG CNN from the fixed CSV splits.')
    p.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parent)
    p.add_argument('--results-dir', type=Path, default=None)
    p.add_argument('--epochs', type=int, default=500)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--weight-decay', type=float, default=1e-2)
    p.add_argument('--label-smoothing', type=float, default=0.05)
    p.add_argument('--num-workers', type=int, default=2)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--save-every', type=int, default=10)
    p.add_argument('--fresh', action='store_true', help='Start anew, overwriting this model\'s checkpoints')
    p.add_argument('--no-amp', action='store_true', help='Disable automatic mixed precision')
    p.add_argument('--skip-macs', action='store_true', help='Skip THOP MAC computation')
    p.add_argument('--cpu-repeats', type=int, default=30)
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def read_csv_split(path: Path):
    """Read unchanged saved samples, checking exact channel-major header order."""
    print(f'Reading {path} ...', flush=True)
    if not path.is_file():
        raise FileNotFoundError(f'Missing saved split: {path}')
    df = pd.read_csv(path, dtype=np.float32, low_memory=False)
    if list(df.columns[:2]) != ['subject', 'label']:
        raise ValueError(f'{path}: first columns must be subject,label, got {list(df.columns[:2])}')
    n_features = len(df.columns) - 2
    if n_features <= 0 or n_features % N_CHANNELS:
        raise ValueError(f'{path}: feature columns must be divisible by 22 (got {n_features})')
    n_times = n_features // N_CHANNELS
    expected_cols = [f'ch{c:02d}_t{t:04d}' for c in range(1, N_CHANNELS+1)
                     for t in range(n_times)]
    if list(df.columns[2:]) != expected_cols:
        raise ValueError(f'{path}: unexpected EEG feature order; expected channel-major columns')
    x = np.ascontiguousarray(df.iloc[:, 2:].to_numpy(dtype=np.float32).reshape(-1, 1, N_CHANNELS, n_times))
    labels = df['label'].to_numpy(dtype=np.int64)
    subjects = df['subject'].to_numpy(dtype=np.int64)
    del df
    gc.collect()
    if len(x) == 0 or not np.isfinite(x).all():
        raise ValueError(f'{path}: empty data or NaN/Inf encountered')
    if not np.isin(labels, range(NUM_CLASSES)).all():
        raise ValueError(f'{path}: labels must be integers 0,1,2,3')
    if not np.isin(subjects, range(1, 10)).all():
        raise ValueError(f'{path}: subjects must be in A01..A09 (values 1..9)')
    print(f'{path.name}: X={x.shape}, labels={np.bincount(labels, minlength=NUM_CLASSES).tolist()}', flush=True)
    return {'X':x, 'y':labels, 'subject':subjects}


def plot_curves(history, target_dir: Path, slug: str):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history['epoch'], history['train_loss'], label='Train loss')
    axes[0].plot(history['epoch'], history['val_loss'], label='Validation loss')
    axes[0].set(xlabel='Epoch', ylabel='Cross-entropy', title='Loss')
    axes[1].plot(history['epoch'], history['train_accuracy'], label='Train accuracy')
    axes[1].plot(history['epoch'], history['val_accuracy'], label='Validation accuracy')
    axes[1].set(xlabel='Epoch', ylabel='Accuracy', title='Accuracy', ylim=(0, 1))
    for ax in axes:
        ax.legend(); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(target_dir / f'{slug}_learning_curves.png', dpi=170)
    plt.close(fig)


def plot_confusion(y_true, y_pred, target_dir: Path, slug: str):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(target_dir / f'{slug}_confusion_matrix.csv')
    fig, ax = plt.subplots(figsize=(6.7, 5.4))
    ax.imshow(cm, cmap='Blues')
    ax.set_xticks(range(NUM_CLASSES), CLASS_NAMES, rotation=30, ha='right')
    ax.set_yticks(range(NUM_CLASSES), CLASS_NAMES)
    ax.set(xlabel='Predicted class', ylabel='True class', title=f'{slug} — test confusion matrix')
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, str(cm[i, j]), va='center', ha='center',
                    color='white' if cm[i, j] > cm.max()/2 else 'black')
    fig.tight_layout(); fig.savefig(target_dir / f'{slug}_confusion_matrix.png', dpi=170)
    plt.close(fig)


def evaluate(model, loader, device):
    model.eval()
    y_true, y_pred, confidence = [], [], []
    with torch.inference_mode():
        for xb, yb in loader:
            logits = model(xb.to(device, non_blocking=True))
            prob = torch.softmax(logits.float(), dim=1)
            confidence.extend(prob.max(1).values.cpu().tolist())
            y_pred.extend(prob.argmax(1).cpu().tolist())
            y_true.extend(yb.tolist())
    return np.asarray(y_true), np.asarray(y_pred), np.asarray(confidence)


def cpu_latency(model: nn.Module, n_channels: int, n_times: int, repeats: int):
    cpu_model = copy.deepcopy(model).to('cpu').eval()
    dummy = torch.zeros(1, 1, n_channels, n_times)
    original_threads = torch.get_num_threads()
    torch.set_num_threads(min(4, original_threads))
    try:
        with torch.inference_mode():
            for _ in range(5): cpu_model(dummy)
            times = []
            for _ in range(repeats):
                start = time.perf_counter()
                cpu_model(dummy)
                times.append((time.perf_counter() - start) * 1000.)
    finally:
        torch.set_num_threads(original_threads)
    return float(np.median(times))


def gpu_latency(model, device, n_channels, n_times, repeats=30):
    if device.type != 'cuda':
        return float('nan')
    model.eval()
    dummy = torch.zeros(1, 1, n_channels, n_times, device=device)
    with torch.inference_mode():
        for _ in range(10): model(dummy)
        sync(device)
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            model(dummy); sync(device)
            times.append((time.perf_counter() - start)*1000.)
    return float(np.median(times))


def count_macs(model, n_channels, n_times):
    # Prefer THOP. Fallback on torch.profiler to count convolution/linear FLOPs.
    cpu_model = copy.deepcopy(model).cpu().eval()
    dummy = torch.zeros(1, 1, n_channels, n_times)
    try:
        from thop import profile
        with torch.inference_mode():
            macs, _ = profile(cpu_model, inputs=(dummy,), verbose=False)
        return int(macs), 'thop'
    except ImportError:
        from torch.profiler import profile, ProfilerActivity
        with torch.inference_mode():
            with profile(activities=[ProfilerActivity.CPU], with_flops=True) as p:
                cpu_model(dummy)
        conv_linear_flops = sum(event.flops for event in p.key_averages())
        return int(conv_linear_flops / 2), 'torch.profiler (conv/linear FLOPs / 2)'


def save_json(path: Path, obj):
    # JSON cannot encode NaN/Inf (e.g. absent GPU latency on a CPU smoke test).
    def clean(value):
        if isinstance(value, dict):
            return {str(k): clean(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(v) for v in value]
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value
    with path.open('w') as f:
        json.dump(clean(obj), f, indent=2, allow_nan=False, default=str)


def main(model_ctor, slug: str, model_label: str, extra_note: str = ''):
    global _STOP_REQUESTED
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.save_every < 1:
        raise ValueError('epochs, batch-size, and save-every must all be positive')
    root = args.data_dir.resolve()
    split_description = (
        'pooled_70_15_15: re-split T+E CSVs (see split_report.json)'
        if root.name == 'pooled_70_15_15'
        else 'original: T-session train/validation; E-session test'
    )
    outdir = (args.results_dir or root/'results'/slug).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp = device.type == 'cuda' and not args.no_amp
    print(f'=== {model_label} ===', flush=True)
    print(f'Root: {root} | Results: {outdir} | Device: {device} | AMP: {amp}', flush=True)

    paths = [root / f'{split}.csv' for split in ('train', 'val', 'test')]
    dataset_signature = {p.name: {'size': p.stat().st_size, 'mtime_ns': p.stat().st_mtime_ns}
                         for p in paths}
    splits = {name: read_csv_split(root / f'{name}.csv') for name in ('train','val','test')}
    n_times = splits['train']['X'].shape[-1]
    if any(sp['X'].shape[-1] != n_times for sp in splits.values()):
        raise ValueError('All splits must have the same input length')
    if n_times != 500:
        print(f'NOTE: Using {n_times} time samples (expected 500 for cue 0.5–2.5 s).', flush=True)

    pin = device.type == 'cuda'
    ds = {name: TensorDataset(torch.from_numpy(d['X']), torch.from_numpy(d['y']))
          for name, d in splits.items()}
    generator = torch.Generator().manual_seed(args.seed)
    loaders = {name: DataLoader(ds[name], batch_size=args.batch_size,
                               shuffle=(name == 'train'),
                               generator=generator if name == 'train' else None,
                               num_workers=args.num_workers, pin_memory=pin,
                               persistent_workers=args.num_workers > 0)
               for name in ds}
    model = model_ctor(n_times).to(device)
    model.eval()
    with torch.no_grad():
        dryrun = model(torch.zeros(2, 1, N_CHANNELS, n_times, device=device))
    model.train()
    if tuple(dryrun.shape) != (2, NUM_CLASSES):
        raise RuntimeError(f'Model returned {tuple(dryrun.shape)}, expected (2,4)')
    print(f'Model: {sum(p.numel() for p in model.parameters() if p.requires_grad):,} trainable parameters', flush=True)
    if extra_note: print(f'Architecture: {extra_note}', flush=True)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5,
                                                           patience=3, min_lr=1e-6)
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    best_path = outdir / f'{slug}_best.pt'
    last_path = outdir / f'{slug}_last.pt'
    history, best_val, best_epoch, elapsed_prior, first_epoch = [], float('inf'), 0, 0.0, 1

    if args.fresh:
        for p in (best_path,last_path):
            if p.exists(): p.unlink()
    elif last_path.is_file():
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        if checkpoint.get('dataset_signature') != dataset_signature:
            raise RuntimeError('Saved CSVs changed since checkpoint. Use --fresh to retrain.')
        if checkpoint.get('model_slug') != slug or checkpoint.get('n_times') != n_times:
            raise RuntimeError('Checkpoint incompatible with requested model or input length.')
        if checkpoint.get('training_settings') != {'seed': args.seed, 'batch_size': args.batch_size,
             'lr': args.lr, 'weight_decay': args.weight_decay,
             'label_smoothing': args.label_smoothing, 'epochs': args.epochs}:
            raise RuntimeError('Training settings differ from checkpoint; use --fresh to restart.')
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        scaler.load_state_dict(checkpoint['scaler_state_dict'])
        best_val, best_epoch = checkpoint['best_val_loss'], checkpoint['best_epoch']
        history = checkpoint['history']
        elapsed_prior = checkpoint['total_training_wall_seconds']
        first_epoch = checkpoint['epoch']+1
        torch.set_rng_state(checkpoint['torch_rng_state'].cpu())
        np.random.set_state(checkpoint['numpy_rng_state'])
        random.setstate(checkpoint['python_rng_state'])
        generator.set_state(checkpoint['loader_rng_state'].cpu())
        if device.type == 'cuda' and checkpoint.get('cuda_rng_state') is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in checkpoint['cuda_rng_state']])
        print(f'Resuming after epoch {first_epoch-1} (best epoch {best_epoch})', flush=True)

    settings = {'seed': args.seed,'batch_size': args.batch_size,'lr': args.lr,
                'weight_decay': args.weight_decay,'label_smoothing': args.label_smoothing,
                'epochs': args.epochs}
    save_json(outdir / f'{slug}_config.json', {
        'model':model_label, 'model_slug':slug, 'training_settings':settings,
        'input_shape':[1,N_CHANNELS,n_times], 'csv_source':str(root),
        'dataset_signature':dataset_signature, 'class_names':CLASS_NAMES,
        'validation_selection':'minimum validation loss',
        'test_policy':'evaluated only after all requested epochs',
        'split_policy':split_description + '; read existing CSVs, no additional splitting or normalization',
        'architecture_note':extra_note})
    signal.signal(signal.SIGUSR1, on_usr1)
    signal.signal(signal.SIGTERM, on_usr1)

    def snapshot(epoch, accumulated):
        return {'model_state_dict':model.state_dict(), 'optimizer_state_dict':optimizer.state_dict(),
                'scheduler_state_dict':scheduler.state_dict(),'scaler_state_dict':scaler.state_dict(),
                'epoch':epoch,'best_epoch':best_epoch,'best_val_loss':best_val,
                'history':history,'total_training_wall_seconds':accumulated,
                'n_times':n_times,'model_slug':slug,'training_settings':settings,
                'dataset_signature':dataset_signature, 'torch_rng_state':torch.get_rng_state(),
                'numpy_rng_state':np.random.get_state(), 'python_rng_state':random.getstate(),
                'loader_rng_state':generator.get_state(),
                'cuda_rng_state':torch.cuda.get_rng_state_all() if device.type=='cuda' else None}

    def one_epoch(loader, train):
        model.train(train)
        total_loss, correct, n = 0.0, 0, 0
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            if train:
                # Fixed, training-only augmentation from the previous Colab experiment.
                scale = 1 + 0.05 * torch.randn(xb.size(0), 1, 1, 1, device=device)
                xb = xb*scale + 0.01*torch.randn_like(xb)
                optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(train):
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                    logits = model(xb)
                    loss = criterion(logits, yb)
                if train:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                    # EEGNet optionally applies the original paper's max-norm constraints.
                    if hasattr(model, 'constrain_weights'):
                        model.constrain_weights()
            total_loss += float(loss.detach().item()) * len(yb)
            correct += int((logits.argmax(1) == yb).sum().item())
            n += len(yb)
        return {'loss':total_loss/max(n,1),'accuracy':correct/max(n,1)}

    sync(device)
    start = time.perf_counter()
    for epoch in range(first_epoch, args.epochs+1):
        epoch_start = time.perf_counter()
        t0 = time.perf_counter()
        tr = one_epoch(loaders['train'], True)
        sync(device)
        train_sec = time.perf_counter()-t0
        t0 = time.perf_counter()
        va = one_epoch(loaders['val'], False)
        sync(device)
        val_sec = time.perf_counter()-t0
        scheduler.step(va['loss'])
        if va['loss'] < best_val - 1e-4:
            best_val, best_epoch = va['loss'], epoch
            torch.save({'model_state_dict': model.state_dict(), 'epoch':epoch,
                        'val_loss':best_val, 'model':model_label,
                        'input_shape':[1,N_CHANNELS,n_times]}, best_path)
        sync(device)
        epoch_sec = time.perf_counter()-epoch_start
        history.append({'epoch':epoch,'train_loss':tr['loss'],'train_accuracy':tr['accuracy'],
                        'val_loss':va['loss'],'val_accuracy':va['accuracy'],
                        'train_wall_seconds':train_sec,'val_wall_seconds':val_sec,
                        'epoch_wall_seconds':epoch_sec,
                        'learning_rate':optimizer.param_groups[0]['lr']})
        print(f'{slug} {epoch:03d}/{args.epochs} | train {tr["accuracy"]:.4f} '
              f'val {va["accuracy"]:.4f} | loss {va["loss"]:.4f} | '
              f'train {train_sec:.2f}s | epoch {epoch_sec:.2f}s | '
              f'lr {optimizer.param_groups[0]["lr"]:.2e}', flush=True)
        if epoch % args.save_every == 0 or epoch == args.epochs or _STOP_REQUESTED:
            sync(device)
            elapsed = elapsed_prior + (time.perf_counter()-start)
            torch.save(snapshot(epoch, elapsed), last_path)
            pd.DataFrame(history).to_csv(outdir / f'{slug}_training_history.csv', index=False)
        if _STOP_REQUESTED:
            print(f'{slug}: saved progress at epoch {epoch}; rerun sbatch to resume.', flush=True)
            return
    sync(device)
    total_wall = elapsed_prior + (time.perf_counter()-start)
    history_df = pd.DataFrame(history)
    history_df.to_csv(outdir / f'{slug}_training_history.csv', index=False)
    plot_curves(history_df, outdir, slug)
    print(f'Trained {args.epochs} epochs | wall-clock {total_wall:.2f}s '
          f'({total_wall/60:.2f} minutes), best epoch {best_epoch}', flush=True)

    # Evaluate the independent test set exactly once with the best validation checkpoint.
    if not best_path.is_file():
        raise FileNotFoundError(f'Best-validation checkpoint missing: {best_path}')
    best_weights = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(best_weights['model_state_dict'])
    y_true, y_pred, confidence = evaluate(model, loaders['test'], device)
    subjects = splits['test']['subject']
    if len(y_true) != len(subjects): raise RuntimeError('Test subjects not aligned with predictions')
    accuracy = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average='macro', zero_division=0))
    kappa = float(cohen_kappa_score(y_true, y_pred))
    report = classification_report(y_true,y_pred,labels=list(range(NUM_CLASSES)),
                                   target_names=CLASS_NAMES,output_dict=True,zero_division=0)
    pd.DataFrame(report).transpose().to_csv(outdir / f'{slug}_classification_report.csv')
    pd.DataFrame({'subject':subjects,'true_label':y_true,'pred_label':y_pred,
                  'prediction_confidence':confidence}).to_csv(outdir / f'{slug}_test_predictions.csv',index=False)
    plot_confusion(y_true,y_pred,outdir,slug)
    per_subject = []
    for sid in sorted(np.unique(subjects)):
        mask = subjects == sid
        per_subject.append({'subject':f'A{sid:02d}','test_trials':int(mask.sum()),
                            'accuracy':float(accuracy_score(y_true[mask],y_pred[mask])),
                            'macro_f1':float(f1_score(y_true[mask],y_pred[mask],average='macro',zero_division=0))})
    psub = pd.DataFrame(per_subject)
    psub.to_csv(outdir / f'{slug}_subject_results.csv',index=False)
    fig, ax = plt.subplots(figsize=(9,4))
    ax.bar(psub['subject'],psub['accuracy'])
    ax.set(xlabel='Subject',ylabel='Test accuracy',ylim=(0,1),title=f'{model_label} per-subject test accuracy')
    ax.axhline(.25,linestyle='--',color='gray',label='Chance (25%)')
    ax.legend();fig.tight_layout();fig.savefig(outdir / f'{slug}_subject_accuracy.png',dpi=170);plt.close(fig)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    weights_mib = sum(p.numel()*p.element_size() for p in model.state_dict().values())/1024**2
    macs = float('nan')
    macs_estimator = 'skipped'
    if not args.skip_macs:
        try: macs, macs_estimator = count_macs(model,N_CHANNELS,n_times)
        except Exception as exc: print(f'MAC estimate unavailable: {exc}', flush=True)
    cpu_ms = cpu_latency(model,N_CHANNELS,n_times,args.cpu_repeats)
    gpu_ms = gpu_latency(model,device,N_CHANNELS,n_times)
    summary = {'model':model_label,'slug':slug,'seed':args.seed,
               'split_mode':split_description,
               'train_trials':len(splits['train']['y']),
               'val_trials':len(splits['val']['y']),
               'test_trials':len(y_true),'subjects':int(len(np.unique(subjects))),
               'epochs_requested':args.epochs,'epochs_trained':len(history),
               'best_checkpoint_epoch':best_epoch,'best_val_loss':best_val,
               'accuracy':accuracy,'macro_f1':macro_f1,'kappa':kappa,
               'parameters':n_params,'macs_per_trial':macs,
               'macs_estimator':macs_estimator,
               'weight_size_mib':weights_mib,
               'cpu_latency_ms_median':cpu_ms,'gpu_latency_ms_median':gpu_ms,
               'total_training_wall_seconds':total_wall,
               'total_training_wall_minutes':total_wall/60,
               'mean_train_epoch_seconds':float(history_df['train_wall_seconds'].mean()),
               'mean_total_epoch_seconds':float(history_df['epoch_wall_seconds'].mean()),
               'device':str(device),'input_samples':n_times}
    pd.DataFrame([summary]).to_csv(outdir / f'{slug}_summary.csv', index=False)
    save_json(outdir / f'{slug}_summary.json', summary)
    print(f'FINAL {model_label}: accuracy={accuracy:.4f} macro-F1={macro_f1:.4f} '
          f'kappa={kappa:.4f} params={n_params:,} total training={total_wall/60:.2f} min',flush=True)
    print(f'Saved outputs to {outdir}',flush=True)


if __name__ == '__main__':
    raise SystemExit('Run a model entrypoint instead, e.g. python resnet18.py --epochs 500')
