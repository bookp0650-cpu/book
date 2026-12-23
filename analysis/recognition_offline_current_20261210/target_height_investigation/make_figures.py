#!/usr/bin/env python3
"""Visualize new numeric comparisons using existing images, without editing them."""
import csv
import hashlib
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]


def rows(name):
    with (OUT / name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def main():
    comparisons = rows('offline_same_cloud_75_vs_90.csv')
    manip = [r for r in comparisons if r['dataset'] == 'manip_current']
    roc = [r for r in comparisons if r['dataset'] == 'ROC_final_100']
    selected = [next(r for r in manip if r['trial_id'] == '001'),
                max(manip, key=lambda r: abs(float(r['book_tilt_camera_xy_deg']))),
                max(roc, key=lambda r: float(r['delta_camera_norm_mm'])),
                next(r for r in roc if r['trial_id'] == '0059')]
    fig, axes = plt.subplots(2, 2, figsize=(11, 10))
    manifest = []
    for ax, r in zip(axes.flat, selected):
        shot = (ROOT / r['source_pointcloud']).parent
        p = shot / 'after_init_rgb.png'
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        ax.imshow(rgb)
        points = [json.loads(r[f'uv_{h}']) for h in [75, 90]]
        colors = ['#00a4ff', '#ff2828']
        for h, point, c in zip([75, 90], points, colors):
            ax.scatter(*point, s=90, c=c, edgecolor='white', linewidth=1.1, label=f'{h} mm')
        ax.legend(loc='upper left', fontsize=9, framealpha=.9)
        x, y = np.array(points).T
        ax.plot(x, y, color='yellow', linewidth=1.2)
        left, right = max(0, min(x)-110), min(rgb.shape[1]-1, max(x)+110)
        top, bottom = max(0, min(y)-100), min(rgb.shape[0]-1, max(y)+100)
        ax.set_xlim(left, right)
        ax.set_ylim(bottom, top)
        ax.set_xlabel('Raw camera u [px]')
        ax.set_ylabel('Raw camera v [px]')
        ax.set_title(f"{r['dataset']} / {r['trial_id']} A{r['attempt_id'] or '-'}\n"
                     f"tilt {float(r['book_tilt_camera_xy_deg']):.2f} deg, "
                     f"3D shift {float(r['delta_camera_norm_mm']):.2f} mm", fontsize=10)
        manifest.append({'rgb_path': str(p), 'sha256_before': digest,
                         'sha256_after': hashlib.sha256(p.read_bytes()).hexdigest(),
                         'comparison_row': r})
    fig.suptitle('Same saved cloud: target height 75 mm (blue) / 90 mm (red)\n'
                 'New offline selections; no robot motion or success prediction', fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, .94])
    fig.savefig(OUT / 'same_input_target_comparison.png', dpi=180)
    fig.savefig(OUT / 'same_input_target_comparison.pdf')
    plt.close(fig)

    original = rows('roc_final_100_heights.csv')
    mfinal = rows('manip_final_100_heights.csv')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist([float(r['selected_minus_configured_mm']) for r in original],
                 bins=np.linspace(-3.1, 8.1, 24), alpha=.7, label='ROC: H=75 mm, n=100')
    axes[0].hist([float(r['selected_minus_configured_mm']) for r in mfinal],
                 bins=np.linspace(-3.1, 8.1, 24), alpha=.6, label='Manip final: H=90 mm, n=100')
    axes[0].axvline(-3, color='gray', linestyle=':')
    axes[0].axvline(3, color='gray', linestyle=':')
    axes[0].set_xlabel('Selected height - configured height [mm]')
    axes[0].set_ylabel('Count')
    axes[0].legend(fontsize=8)
    axes[1].hist([float(r['delta_camera_norm_mm']) for r in roc], bins=20, alpha=.7, label='ROC saved clouds')
    axes[1].hist([float(r['delta_camera_norm_mm']) for r in manip], bins=20, alpha=.6, label='Manip saved clouds')
    axes[1].set_xlabel('Offline 3D target displacement, 75 to 90 [mm]')
    axes[1].set_ylabel('Count')
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / 'height_and_displacement_distributions.png', dpi=180)
    fig.savefig(OUT / 'height_and_displacement_distributions.pdf')
    plt.close(fig)
    (OUT / 'figure_input_integrity.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    assert all(r['sha256_before'] == r['sha256_after'] for r in manifest)
    print('Saved 2 PNG and 2 PDF figures; source images unchanged.')


if __name__ == '__main__':
    main()
