#!/usr/bin/env python3
"""Install the checked code overlay for the OmniHand offline release."""
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None

def main():
    if len(sys.argv) != 2:
        raise SystemExit('用法：python3 apply_update.py <已解包的 OmniHand 项目目录>')
    patch = Path(__file__).resolve().parent
    root = Path(sys.argv[1]).resolve()
    profile = root / 'root/data/omnihand_profiles/solver_v2.json'
    records = json.loads((patch/'manifest.json').read_text())['files']
    if not (root/'运行.sh').is_file() or not profile.is_file():
        raise SystemExit('目标不是已解包的 OmniHand 离线项目。')
    pending = []
    for rel, digests in records.items():
        dest, source = root/rel, patch/'files'/rel
        if not dest.resolve().is_relative_to(root) or dest.is_symlink():
            raise SystemExit(f'目标路径不安全：{rel}')
        if sha(source) != digests['new']:
            raise SystemExit(f'更新包文件校验失败：{rel}')
        current = sha(dest)
        if current == digests['new']:
            continue
        if current != digests['old']:
            raise SystemExit(f'目标文件不是发布版原件，未改动项目：{rel}')
        pending.append((rel, dest, source, current))
    if not pending:
        print('已是这一版，无需更新。')
        return
    backup = Path(tempfile.mkdtemp(prefix='omnihand-v2-backup-',dir=root))
    for rel,dest,_,current in pending:
        if current is not None:
            copy = backup/rel
            copy.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(dest,copy)
    touched = []
    try:
        for rel,dest,source,current in pending:
            with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False) as handle:
                temporary = Path(handle.name)
            try:
                shutil.copy2(source,temporary)
                temporary.replace(dest)
                touched.append((rel,dest,current))
            finally:
                temporary.unlink(missing_ok=True)
    except OSError:
        for rel,dest,current in reversed(touched):
            if current is None:
                dest.unlink(missing_ok=True)
            else:
                shutil.copy2(backup/rel,dest)
        raise
    print(f'已更新 {len(pending)} 个文件。原文件备份：{backup}')

if __name__=='__main__':
    main()
