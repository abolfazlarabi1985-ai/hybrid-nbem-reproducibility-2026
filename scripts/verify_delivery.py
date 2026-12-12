#!/usr/bin/env python3
"""Check every unmodified code-package file against its delivery SHA-256 manifest."""
from __future__ import annotations
from pathlib import Path
from hashlib import sha256
import csv,sys
ROOT=Path(__file__).resolve().parents[1]


def digest(path):
    h=sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def main():
    with (ROOT/'DELIVERY_SHA256.csv').open(newline='',encoding='utf8') as f:
        rows=list(csv.DictReader(f))
    actual=set()
    for record in rows:
        name=record['path'];p=ROOT/name
        if not p.is_file() or p.stat().st_size!=int(record['bytes']) or digest(p)!=record['sha256']:
            raise RuntimeError('Delivery file modified or missing: '+name)
        actual.add(name)
    excluded={'DELIVERY_SHA256.csv'}
    # The owner may legitimately add uploaded assets and a local restoration workspace.
    # These do not change any file originally delivered in this code package.
    def is_local_or_uploaded(p):
        rel=p.relative_to(ROOT)
        if any(x in rel.parts for x in ('__pycache__','.git','.venv','workspace')) or p.suffix=='.pyc':return True
        if rel.as_posix()=='assets/archive_manifest.json':return True
        if rel.parts[0]=='assets' and p.suffix.lower()=='.zip':return True
        return False
    present={p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_file() and not is_local_or_uploaded(p)}
    if present-actual-excluded:
        raise RuntimeError('Unexpected new file(s) in delivered code package: '+str(sorted(present-actual-excluded)))
    print('PASS: all',len(rows),'files match the delivered code-package SHA-256 hashes.')
if __name__=='__main__':
    try:main()
    except Exception as e:
        print('FAIL:',e,file=sys.stderr);sys.exit(2)
