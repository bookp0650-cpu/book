"""Read saved artifacts only; never import perception or hardware modules."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

FIELDS = ['estimated_book_width_mm', 'estimated_book_roll_deg', 'commanded_gripper_opening_mm']


def finite(value):
    if value is None or value == '' or isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def collect(root):
    root = Path(root).resolve()
    rows, evidence = [], []
    for manifest_path in sorted((root / 'trials').glob('*/result.json')):
        group = json.loads(manifest_path.read_text())
        if Path(group['trial_directory']).resolve() != manifest_path.parent:
            raise ValueError(f'Journal directory mismatch: {manifest_path}')
        for index, entry in enumerate(group['attempts'], 1):
            old = entry['row']
            if (old['trial_id'] != group['trial_id'] or old['attempt_id'] != index
                    or old['book_title'] != group['book_title']
                    or old['repetition'] != group['repetition']
                    or Path(old['capture_path']).resolve() != manifest_path.parent / str(index)):
                raise ValueError(f'Attempt identity mismatch: {manifest_path}:{index}')
            row = {key: old[key] for key in ('trial_id', 'attempt_id', 'book_title', 'repetition')}
            row.update(experiment_phase=group['phase'], attempt_phase=entry['phase'],
                       program_status=old['program_status'], **dict.fromkeys(FIELDS))
            details = {'identity': row.copy(), 'sources': {}, 'errors': []}
            directory = Path(old['capture_path'])
            if not directory.is_dir():
                directory = Path(old['original_capture_path'])
            row['log_directory'] = str(directory)

            def read(name):
                path = directory / name
                if not path.is_file():
                    return None
                raw = path.read_bytes()
                details['sources'][name] = {'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest()}
                try:
                    return json.loads(raw)
                except ValueError as exc:
                    details['errors'].append(f'{name}: {exc}')
                    return None

            recognized = []
            for name in ('sam3_refined_sam2_width_result.json', 'offline_recognition_result.json'):
                value = read(name)
                if value is None:
                    continue
                if (value.get('query') != old['book_title']
                        or value.get('returned_shot_dir') != old['original_capture_path']
                        or value.get('success') is not True):
                    details['errors'].append(f'{name}: recognition identity/success mismatch')
                    continue
                recognized.append((name, value))
            for field, source_key in ((FIELDS[0], 'pred_book_width_mm'), (FIELDS[1], 'roll_rad')):
                values = [(name, finite(data.get(source_key))) for name, data in recognized]
                valid = [(name, v) for name, v in values if v is not None]
                status = 'missing'
                if valid:
                    if any(not math.isclose(v, valid[0][1], rel_tol=0, abs_tol=1e-9) for _, v in valid):
                        status = 'inconsistent'
                    elif not details['errors']:
                        row[field] = math.degrees(valid[0][1]) if field == FIELDS[1] else valid[0][1]
                        status = 'saved'
                        details[field] = {'file': valid[0][0], 'key': source_key,
                                          'conversion': 'radians to degrees' if field == FIELDS[1] else 'none'}
                row[field + '_status'] = 'inconsistent' if details['errors'] else status
            adjusted = read('adjusted_roll.json')
            row['reaching_adjusted_roll_deg'] = finite((adjusted or {}).get('adjusted_roll_deg'))
            # Never infer an issued opening from recognized width or current code.
            command = finite(old.get(FIELDS[2]))
            row[FIELDS[2]] = command
            row[FIELDS[2] + '_status'] = 'saved' if command is not None else 'not_recorded'
            if command is not None:
                details[FIELDS[2]] = {'file': str(manifest_path), 'key': f'attempts[{index - 1}].row.{FIELDS[2]}'}
            details['values'] = row.copy()
            rows.append(row)
            evidence.append(details)
    return rows, evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument('--output-dir', type=Path, required=True,
                        help='New, separate output directory (existing paths are refused)')
    args = parser.parse_args()
    rows, evidence = collect(args.root)
    output = args.output_dir.resolve()
    root = args.root.resolve()
    if output == root or root / 'trials' in output.parents or root / 'backups' in output.parents:
        parser.error('Output must not be an experiment data/backup directory')
    output.mkdir(parents=True, exist_ok=False)
    with (output / 'saved_book_geometry.csv').open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    summary = {'attempts': len(rows), 'experiments': len({r['trial_id'] for r in rows}),
               'field_counts': {field: {status: sum(r[field + '_status'] == status for r in rows)
                   for status in sorted({r[field + '_status'] for r in rows})} for field in FIELDS}}
    (output / 'saved_book_geometry_evidence.json').write_text(json.dumps(
        {'summary': summary, 'attempts': evidence}, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
