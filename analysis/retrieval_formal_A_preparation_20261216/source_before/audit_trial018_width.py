"""Saved-data-only audit of experiment 018; no perception/hardware imports."""
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics


def main():
    script = Path(__file__).resolve().parent
    project = script.parents[4]
    trial = script.parent / 'trials/018_20261204_175406_846682_f92635ce8c24'
    sources = {}

    def read(path):
        raw = path.read_bytes()
        sources[str(path)] = {'sha256': hashlib.sha256(raw).hexdigest(), 'size': len(raw)}
        return json.loads(raw)

    group = read(trial / 'result.json')
    master_path = project / 'master_json/master_20260216.json'
    books = read(master_path)
    book, = [b for b in books if b['book_name'] == group['book_title']]
    gt = float(book['book_width'])
    assert gt == 15.8 and book['ISBN_number'] == group['book_id']
    old_root = project / 'captures/thesis/ret/final_results/20261103/selected_result_ft_expE_ck16_3angle_remove_islands/1~100'
    previous = []
    for i in range(16, 21):
        path = old_root / f'{i:04d}' / 'result.json'
        data = read(path)
        assert data['target_title'] == group['book_title'] and data['gt_width_mm'] == gt
        previous.append({'path': str(path), 'gt_width_mm': data['gt_width_mm']})
    rows = []
    for entry in group['attempts']:
        row = entry['row']
        directory = trial / str(row['attempt_id'])
        assert str(directory) == row['capture_path']
        assert row['trial_id'] == '018' and row['book_title'] == group['book_title']
        recognition = read(directory / 'sam3_refined_sam2_width_result.json')
        duplicate = read(directory / 'offline_recognition_result.json')
        adjusted = read(directory / 'adjusted_roll.json')
        correction = read(directory / 'tracking/reprojection_y_correction.json')
        diagnostics = read(directory / 'experiment_insert_diagnostics.json')
        attempt = read(directory / 'attempt_result.json')
        assert attempt['row'] == row
        assert recognition['query'] == group['book_title']
        assert recognition['returned_shot_dir'] == row['original_capture_path']
        width = float(recognition['pred_book_width_mm'])
        assert duplicate['pred_book_width_mm'] == width
        assert duplicate['roll_rad'] == recognition['roll_rad']
        dy = correction['pose_after_mm_rad'][1] - correction['pose_before_mm_rad'][1]
        assert math.isclose(dy, row['actual_delta_y_mm'], abs_tol=1e-9)
        samples = [s['currents_A'][0] for s in diagnostics['joint_samples'] if s['currents_A'][0] is not None]
        peak = max(abs(v) for v in samples)
        assert math.isclose(peak, diagnostics['max_abs_currents_A'][0], abs_tol=1e-9)
        current_file, = directory.glob('j1_current_log_*.csv')
        raw = current_file.read_bytes()
        sources[str(current_file)] = {'sha256': hashlib.sha256(raw).hexdigest(), 'size': len(raw)}
        csv_lines = list(csv.reader(raw.decode().splitlines()))
        assert math.isclose(float(csv_lines[1][2]), peak, abs_tol=1e-9)
        rows.append({'trial_id': '018', 'attempt_id': row['attempt_id'], 'book_title': group['book_title'],
                     'gt_book_width_mm': gt, 'estimated_book_width_mm': width,
                     'signed_width_error_mm': width - gt, 'absolute_width_error_mm': abs(width - gt),
                     'estimated_book_roll_deg': math.degrees(recognition['roll_rad']),
                     'reaching_adjusted_roll_deg': adjusted['adjusted_roll_deg'],
                     'actual_tcp_delta_y_mm': dy, 'abs_actual_tcp_delta_y_mm': abs(dy),
                     'max_abs_j1_current_A': peak, 'max_signed_j1_current_A': max(samples),
                     'j1_sample_count': len(samples), 'j1_threshold_A': diagnostics['j1_threshold_A'],
                     'current_threshold_detected': diagnostics['current_threshold_detected'],
                     'program_status': row['program_status'], 'attempt_manual_success': None,
                     'experiment_manual_success': group['result']['manual_success'], 'log_directory': str(directory)})
    assert len(rows) == 4
    output = script / 'trial018_width_error_audit'
    output.mkdir(exist_ok=False)
    with (output / 'trial018_width_error.csv').open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {'gt_source': str(master_path), 'gt_width_mm': gt, 'past_evaluation_gt': previous,
               'mean_signed_error_mm': statistics.mean(r['signed_width_error_mm'] for r in rows),
               'mean_absolute_error_mm': statistics.mean(r['absolute_width_error_mm'] for r in rows),
               'max_absolute_error_mm': max(r['absolute_width_error_mm'] for r in rows),
               'all_underestimated': all(r['signed_width_error_mm'] < 0 for r in rows),
               'all_current_threshold_detected': all(r['current_threshold_detected'] for r in rows)}
    (output / 'evidence.json').write_text(json.dumps({'summary': summary, 'attempts': rows, 'sources': sources},
        ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    lines = [
        '実験018 書籍幅推定誤差と異常電流の調査（保存済みログのみ）', '',
        '対象書籍: ' + group['book_title'],
        '現行GT: ' + str(master_path) + ' の book_width = 15.8 mm。ISBNも一致。',
        '評価コード detection/pro_handbook/thesis/thesis_ret.py は同じMASTER_JSONのbook_widthをgt_width_mmとして使用。',
        '過去の採用評価結果0016～0020のgt_width_mmもすべて15.8 mm。再測定や認識再実行は行っていない。', '',
        '試行 | GT mm | 推定幅 mm | 符号付き誤差 mm | 絶対誤差 mm | 認識roll deg | リーチング用roll deg | 実TCP ΔY mm | 最大|J1| A | 内部結果',
    ]
    for r in rows:
        lines.append(f"{r['attempt_id']} | {gt:.1f} | {r['estimated_book_width_mm']:.6f} | {r['signed_width_error_mm']:+.6f} | {r['absolute_width_error_mm']:.6f} | {r['estimated_book_roll_deg']:.6f} | {r['reaching_adjusted_roll_deg']:.6f} | {r['actual_tcp_delta_y_mm']:+.6f} | {r['max_abs_j1_current_A']:.6f} | 異常電流で停止・退避（出庫未完了）")
    lines += ['', f"平均符号付き誤差: {summary['mean_signed_error_mm']:.6f} mm、平均絶対誤差: {summary['mean_absolute_error_mm']:.6f} mm。",
        '全4試行がcurrent_threshold。各試行の操作者Y/Nは仕様上なく、実験全体の最終判定はN（manual_success=0）。',
        '空把持検出値はnullで、挿入中に停止したため把持判定に至っていない。空把持なしと解釈しない。', '',
        '値の定義と照合:',
        '推定幅: sam3_refined_sam2_width_result.json / pred_book_width_mm。offline_recognition_result.jsonとの一致を確認。',
        '認識roll: 同JSONのroll_radをdegに換算した変換前のPCA角度。リーチング用傾きはadjusted_roll.json / adjusted_roll_deg。',
        '実TCP補正: tracking/reprojection_y_correction.json の pose_after_mm_rad[1] - pose_before_mm_rad[1]。指令値のコピーではない。',
        '最大J1: experiment_insert_diagnostics.jsonのjoint_samplesからmax(abs(currents_A[0]))を独立計算。max_abs_currents_A[0]とj1_current_log CSVのmax_j1_current_absとも一致。',
        '最大J1は挿入監視区間で記録された標本の最大値。停止後や退避中を含む連続的な真のピークではない。閾値2.8 A、required_count=1。', '',
        '考察:',
        '全試行で実測幅より0.755～1.889 mm小さい値を推定している。現行経路ではその推定幅を開口関数へ渡すため、開口不足による接触は失敗要因の候補となる。',
        'ただし、過去試行の実際のハンド間隔や開口指令送信の直接記録はない。内部校正・ステップ換算もあるため、幅誤差がそのままハンド間隔不足になったとは断定できない。',
        '最大電流は試行2（4.3425 A）だが、最大幅誤差は試行1（1.889429 mm）。誤差と電流は単調に対応しない。',
        '4試行すべて異常検知で、非検知の対照がない。同一実験の連続リトライで独立標本でもなく、検知率との相関や因果効果は推定できない。',
        '実Y補正量は-0.268～-3.196 mmと異なり、傾き・到達位置・接触状態などの影響を分離できない。旧リトライは初回撮影姿勢へ完全復帰する変更前の動作であり、撮影条件も交絡し得る。',
        'したがって幅の過小推定は候補として記録するが、異常電流の原因とは確定しない。新仕様の本実験ログと旧試行を混在させない。', '',
        '入力ファイルごとのSHA-256、試行対応、GT出典、丸め前の値はevidence.jsonとtrial018_width_error.csvに保存。',
        '制御条件、認識・追跡・補正式、安全閾値は変更していない。',
    ]
    (output / 'report.txt').write_text('\n'.join(lines) + '\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
