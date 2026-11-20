#!/usr/bin/env python3
"""Aggregate completed ViT results without altering model-specific result folders.

Run from the 465_project directory after training:
    python summarize_vit_study.py
Creates a CSV comparison and one accuracy-vs-parameters figure per data split.
Original T->E and pooled trials are deliberately plotted separately.
"""
from __future__ import annotations
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SIZES = ('10k','100k','1m','10m')
FAMILIES = ('purevit','convvit')
PROTOCOLS = ('original','pooled_70_15_15')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-dir', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    root = args.project_dir.resolve()
    store = root/'results'/'vit_study'
    store.mkdir(parents=True, exist_ok=True)
    rows = []
    missing = []
    for protocol in PROTOCOLS:
        for family in FAMILIES:
            for size in SIZES:
                slug = f'{family}_{size}'
                path = store/protocol/slug/f'{slug}_summary.csv'
                if path.is_file():
                    record = pd.read_csv(path).iloc[0].to_dict()
                    record['protocol'] = protocol
                    record['family'] = family
                    record['size_tier'] = size
                    rows.append(record)
                else:
                    missing.append(str(path.relative_to(root)))
    if not rows:
        print('No completed model summaries found; run the SLURM jobs first.')
        return
    df = pd.DataFrame(rows)
    table_path = store/'vit_model_comparison.csv'
    df.to_csv(table_path, index=False)
    print(f'Saved {table_path} ({len(df)} of 16 experiments completed).')
    for protocol in PROTOCOLS:
        subset = df[df['protocol']==protocol]
        if subset.empty:
            continue
        fig, ax = plt.subplots(figsize=(8,5))
        for family in FAMILIES:
            part = subset[subset['family']==family].sort_values('parameters')
            if not part.empty:
                ax.plot(part['parameters'], part['accuracy'], '-o', label=family)
                for _, r in part.iterrows():
                    ax.annotate(str(r['size_tier']), (r['parameters'], r['accuracy']),
                                xytext=(0, 7), textcoords='offset points', ha='center')
        ax.set_xscale('log')
        ax.set(xlabel='Trainable parameters (log scale)', ylabel='Test accuracy',
               title=f'ViT architecture comparison: {protocol}', ylim=(0,1))
        ax.grid(alpha=.3)
        ax.legend()
        fig.tight_layout()
        destination = store/f'{protocol}_accuracy_vs_parameters.png'
        fig.savefig(destination, dpi=170)
        plt.close(fig)
        print(f'Saved {destination}')
    if missing:
        print(f'{len(missing)} runs have no final summary yet (running, failed, or incomplete).')
        for name in missing:
            print(f'  - {name}')


if __name__=='__main__':
    main()
