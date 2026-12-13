#!/usr/bin/env python3
"""Check original research files against delivery and run-provenance hashes.

Three infrastructure/documentation files are intentionally revised after
initial delivery and therefore cannot match the historical delivery CSV.
"""
from __future__ import annotations
from pathlib import Path
from hashlib import sha256
import csv,sys,json
ROOT=Path(__file__).resolve().parents[1]


def digest(path):
    h=sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


# Superseded packaging/documentation files. This does NOT exempt science code.
UPDATED = {'README.md','scripts/artifact_archives.py','scripts/verify_delivery.py'}
SCIENCE = {'code/run_repaired.py','code/repaired_models.py',
           'code/run_stage1_compat.py',
           'code/nbem_article_experiments_v4_EXACT_USED.py',
           'code/dataset_config_v4_bank_corrected_final.json'}


def exact_or_line_endings_match(path,expected_hash,expected_bytes):
    raw=path.read_bytes()
    if len(raw)==expected_bytes and sha256(raw).hexdigest()==expected_hash:
        return 'exact'
    # Git may transform non-scientific text LF to CRLF (not other edits).
    if path.relative_to(ROOT).as_posix() in SCIENCE:
        return None
    if b'\0' in raw:
        return None
    normalized=raw.replace(b'\r\n',b'\n')
    candidates=(normalized,normalized.replace(b'\n',b'\r\n'))
    if any(len(b)==expected_bytes and sha256(b).hexdigest()==expected_hash for b in candidates):
        return 'line-endings'
    return None


def main():
    with (ROOT/'DELIVERY_SHA256.csv').open(newline='',encoding='utf8') as f:
        rows=list(csv.DictReader(f))
    original={record['path']:record for record in rows}
    if not UPDATED.issubset(original):
        raise RuntimeError('Original SHA-256 inventory missing expected updated paths')
    checked=0;line_endings=[]
    for name,record in original.items():
        path=ROOT/name
        if not path.is_file():
            raise RuntimeError('Expected source file missing: '+name)
        if name in UPDATED:
            continue  # Historical digest is superseded by this specific update.
        status=exact_or_line_endings_match(path,record['sha256'],int(record['bytes']))
        if status is None:
            raise RuntimeError('Original delivery file changed: '+name)
        if status=='line-endings':line_endings.append(name)
        checked+=1
    # The actual experimental source hashes are verified byte-for-byte, without
    # any newline normalization, against the original execution manifest.
    published=json.loads((ROOT/'provenance'/'run_manifest_public.json').read_text(encoding='utf8'))
    for filename,expected in published['sources'].items():
        scientific=ROOT/'code'/filename
        if not scientific.is_file() or digest(scientific)!=expected:
            raise RuntimeError('Actual-run scientific source hash mismatch: '+filename)
    for name in UPDATED:
        if not (ROOT/name).is_file():raise RuntimeError('Updated repository file missing: '+name)
    def ignored(path):
        rel=path.relative_to(ROOT)
        if any(x in rel.parts for x in ('__pycache__','.git','.venv','workspace','.pytest_cache')):
            return True
        if path.suffix.lower()=='.pyc':return True
        if rel.as_posix()=='assets/archive_manifest.json':return True
        if rel.parts[0]=='assets' and path.suffix.lower() in ('.zip','.rar'):
            return True
        return False
    on_disk={p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_file() and not ignored(p)}
    extra=on_disk-set(original)-{'DELIVERY_SHA256.csv'}
    if extra:raise RuntimeError('Unexpected file(s): '+repr(sorted(extra)))
    print('PASS:',checked,'unchanged original delivery files; 5 actual-run scientific source SHA-256 digests.')
    if line_endings:
        print('NOTE: harmless Git CRLF/LF conversion in:',', '.join(line_endings))
    print('NOTE: README and the two maintenance scripts are intentionally newer than DELIVERY_SHA256.csv.')
    print('NOTE: run artifact_archives.py verify-archives to check published RAR assets.')

if __name__=='__main__':
    try:main()
    except Exception as e:
        print('FAIL:',e,file=sys.stderr,flush=True);sys.exit(2)
