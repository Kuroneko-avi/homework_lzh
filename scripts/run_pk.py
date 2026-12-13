"""Run one offline PK prediction and publish validated results atomically."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone
from tempfile import TemporaryDirectory
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    'official': (ROOT / 'pk/input/Test_Set.csv', 231),
    'sample': (ROOT / 'pk/examples/sample10.csv', 10),
    'rehearsal': (ROOT / 'pk/examples/rehearsal231.csv', 231),
}


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ['id', 'text']:
            raise ValueError('输入列必须为 id,text（不带答案列）')
        rows = list(reader)
    if any(None in row or not (row['id'] or '').strip() or not (row['text'] or '').strip() for row in rows):
        raise ValueError('输入存在空字段或多余列')
    if len({row['id'] for row in rows}) != len(rows):
        raise ValueError('输入 ID 重复')
    return rows


def main():
    parser = argparse.ArgumentParser(description='课题三：运行离线预测、校验 CSV 与元数据并归档')
    parser.add_argument('mode', choices=SOURCES)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--input', type=Path, help='使用另一个输入路径，默认按模式选取')
    parser.add_argument('--mapping', type=Path, default=ROOT/'teacher/topic3_banking77_two_level_mapping.json')
    args = parser.parse_args()
    default_input, expected_rows = SOURCES[args.mode]
    source = (args.input or default_input).resolve()
    mapping = args.mapping.resolve()
    try:
        rows = read_rows(source)
        if len(rows) != expected_rows:
            raise ValueError(f'{args.mode} 需要 {expected_rows} 条输入，实际 {len(rows)} 条')
        if args.mode == 'official' and sorted(row['text'] for row in rows) == sorted(row['text'] for row in read_rows(SOURCES['rehearsal'][0])):
            raise ValueError('输入是仓库公开模拟集，不是正式 Test_Set；请用 rehearsal 模式')
        input_hash, mapping_hash = sha256(source), sha256(mapping)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(2, f'输入检查失败：{error}\n')

    output_root = ROOT/'pk/results'
    output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    run_dir = output_root/f'{args.mode}-{stamp}-{uuid4().hex[:8]}'
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    with TemporaryDirectory(dir=output_root, prefix='.running-') as temporary:
        stage = Path(temporary)
        prediction = stage/'prediction.csv'
        common = ['--input', str(source), '--mapping', str(mapping), '--output', str(prediction)]
        subprocess.run([sys.executable, str(ROOT/'predict.py'), '--topic', '3', '--device', args.device, '--batch_size', '1', *common], check=True, env=env)
        subprocess.run([sys.executable, str(ROOT/'check_pk.py'), *common], check=True, env=env)
        if input_hash != sha256(source) or mapping_hash != sha256(mapping):
            raise RuntimeError('运行期间输入或映射发生变化，未发布结果')
        meta = stage/'prediction.csv.meta.json'
        manifest = dict(mode=args.mode, rows=len(rows), device=args.device, input_sha256=input_hash,
                        mapping_sha256=mapping_hash, prediction_sha256=sha256(prediction),
                        meta_sha256=sha256(meta), format_check='PASS (local checker)')
        (stage/'run.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
        stage.rename(run_dir)
    print(f'结果目录：{run_dir}')


if __name__ == '__main__':
    main()
