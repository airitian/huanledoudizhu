"""Prepare checksum-pinned baseline assets. No device connection or model execution."""
import argparse
import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
BASE = 'https://raw.githubusercontent.com/pineoncellar/DouZero_API/ca8c841552e08d602ad326d2c7450b683bf41226/baselines/douzero_WP/'
WP = {
    'landlord': '132e26479fcb69f457ddbf1ad32a7bdc3aa73cde80a28cc91f29a62c6075955a',
    'landlord_up': 'b849ea518e66f088d635d3a29956da880f7b5ca89fabc5f70fc356c106ca6a15',
    'landlord_down': '964720faf583f4905662c94aaf73b1a97352b76ae3686fcc949beabbacdd95d1',
}


def digest(path):
    with path.open('rb') as fh:
        return hashlib.file_digest(fh, 'sha256').hexdigest()


def prepare(path, source, expected, check):
    dest = ROOT / path
    if not dest.exists():
        if check:
            raise FileNotFoundError(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as folder:
            temp = Path(folder) / 'download'
            stream = source.open('rb') if isinstance(source, Path) else urlopen(source, timeout=90)
            with stream, temp.open('wb') as fh:
                shutil.copyfileobj(stream, fh)
            if digest(temp) != expected:
                raise ValueError(f'Checksum mismatch for {path}. No file installed.')
            # Never replace a custom checkpoint.
            with dest.open('xb') as fh:
                fh.write(temp.read_bytes())
    if digest(dest) != expected:
        raise ValueError(f'{path}: unexpected checksum. Existing file preserved.')
    print('OK', path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='No downloads or writes')
    parser.add_argument('--vision', action='store_true', help='Also install the repository cards15 model')
    parser.add_argument('--phone', action='store_true', help='Also prepare vision and the scrcpy server')
    parser.add_argument('--wp-dir', type=Path, help='Local directory of the three original WP files')
    args = parser.parse_args()
    for role, expected in WP.items():
        name = role + '.ckpt'
        source = args.wp_dir / name if args.wp_dir else BASE + name
        prepare('models/douzero_official/douzero_WP/' + name, source, expected, args.check)
    if args.vision or args.phone:
        prepare('models/yolo_cards_15.pt', ROOT / 'runs/detect/runs/detect/cards15/weights/best.pt',
                'edec43b6f7b473250b9e5e49e1d8ac8976c18ad0274890a92ad95a204652eafd', args.check)
    if args.phone:
        prepare('tools/scrcpy-server-v5.1', 'https://github.com/Genymobile/scrcpy/releases/download/v5.1/scrcpy-server-v5.1',
                '7adb82c9634e015df3b34d7eef44a2a0fde4cd2a5d302a886e438e47f15c1739', args.check)


if __name__ == '__main__':
    main()
