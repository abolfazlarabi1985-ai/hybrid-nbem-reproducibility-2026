#!/usr/bin/env python3
"""Authenticate and restore the 1,910 original standalone held-out predictions.

This file operates on the unmodified original server-created RAR package.
It never trains, reruns, or alters the original eight-model study.
RAR extraction needs WinRAR, UnRAR or 7-Zip, as does the original dataset RAR.
"""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import shutil
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
INDEX=ROOT/'assets/results/additional_two_standalone_archives.json'

def digest(path):
    h=sha256()
    with Path(path).open('rb') as stream:
        for b in iter(lambda:stream.read(4*1024*1024),b''):
            h.update(b)
    return h.hexdigest()

def safe_relative(name):
    p=PurePosixPath(name)
    if (not name or name.startswith('/') or not p.parts or
        p.is_absolute() or '..' in p.parts or '.' in p.parts or
        '\\' in name or ':' in name or p.as_posix()!=name):
        raise RuntimeError('Unsafe recorded relative filename: '+repr(name))
    return Path(*p.parts)

def read_index():
    info=json.loads(INDEX.read_text(encoding='utf8'))
    files=info.get('files',{})
    if (info.get('format')!='single_original_rar_archive' or
        info.get('added_fold_files')!=1910 or len(files)!=1918 or
        sum(n.startswith('folds/') and n.endswith('.json') for n in files)!=1910):
        raise RuntimeError('Standalone result index has wrong format or file counts')
    for name in files:
        safe_relative(name)
    packages=info.get('archives',[])
    if len(packages)!=1 or packages[0].get('members')!=1918:
        raise RuntimeError('Exactly one 1,918-member original archive is required')
    package=packages[0]
    relative=safe_relative(package['path'])
    if (relative.as_posix()!='assets/results/ADDITIONAL_TWO_STANDALONE_20261215.rar' or
        package.get('root_prefix')!='ADDITIONAL_TWO_STANDALONE_20261215/'):
        raise RuntimeError('Unexpected original archive location or root')
    archive=ROOT/relative
    if not archive.is_file() or archive.stat().st_size!=package['bytes'] or digest(archive)!=package['sha256']:
        raise RuntimeError('Original RAR file missing, altered, or incomplete: '+str(archive))
    run=json.loads((ROOT/'provenance/run_manifest_additions.json').read_text(encoding='utf8'))
    old=json.loads((ROOT/'provenance/run_manifest_public.json').read_text(encoding='utf8'))
    if (info['new_runner_sha256']!=run['new_runner_sha256'] or
        info['new_runner_sha256']!=digest(ROOT/'code/run_two_standalone.py') or
        info['original_run_manifest_sha256']!=run['reference_run_manifest_sha256'] or
        info['original_run_manifest_sha256']!=old['publication_metadata']['original_run_manifest_sha256'] or
        run['reference_scientific_source_hashes']!=old['sources']):
        raise RuntimeError('Standalone run does not match the real scientific code and original study')
    for name,source in (
        ('run_manifest_additions.json',ROOT/'provenance/run_manifest_additions.json'),
        ('validation_report_additions.json',ROOT/'provenance/validation_report_additions.json'),
    ):
        if digest(source)!=files[name]['sha256']:
            raise RuntimeError('Published server report differs from original archive: '+name)
    return info,archive

def check_extracted(info,base):
    expected=info['files']
    root=Path(base)/info['run']
    if not root.is_dir():
        raise RuntimeError('Original RAR root folder missing after extraction: '+str(root))
    regular={}
    for p in root.rglob('*'):
        if p.is_symlink():raise RuntimeError('Symlink not allowed in research archive: '+str(p))
        if p.is_file():
            relative=p.relative_to(root).as_posix()
            safe_relative(relative)
            if relative in regular:raise RuntimeError('Duplicate member: '+relative)
            regular[relative]=p
    if set(regular)!=set(expected):
        missing=set(expected)-set(regular);extra=set(regular)-set(expected)
        raise RuntimeError('Result archive inventory differs: missing='+str(len(missing))+' extra='+str(len(extra)))
    for i,(name,p) in enumerate(sorted(regular.items()),1):
        spec=expected[name]
        if p.stat().st_size!=spec['bytes'] or digest(p)!=spec['sha256']:
            raise RuntimeError('Original source-file SHA-256 mismatch: '+name)
        if i%400==0:
            print('FILE HASH VERIFIED',i,'/',len(regular),flush=True)
    print('PASS: 1,910 fold JSON files and 8 original report/analysis files verified byte-for-byte.',flush=True)
    return root

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    sub.add_parser('verify',help='Verify original RAR SHA-256 and matching scientific provenance (no extractor needed)')
    r=sub.add_parser('restore',help='Extract into a fresh workspace and verify all 1,918 individual SHA-256 hashes')
    r.add_argument('--destination',default=str(ROOT/'workspace'))
    args=parser.parse_args()
    info,archive=read_index()
    print('PASS: original 65-MiB RAR SHA-256, source references, and file-hash inventory.',flush=True)
    if args.action=='verify':
        print('NOTE: this is a whole-archive check. Restore verifies each of the 1,918 files.',flush=True)
        return
    destination=Path(args.destination).resolve()/'results'/'additional_two_standalone'
    if destination.exists():
        raise RuntimeError('Output already exists; use a new --destination, do not overwrite records: '+str(destination))
    destination.parent.mkdir(parents=True,exist_ok=True)
    # Share the original repository's Windows WinRAR/UnRAR/7-Zip detection.
    from artifact_archives import find_extractor,extract_rar
    with tempfile.TemporaryDirectory(prefix='.standalone_restore_',dir=destination.parent) as tmp:
        staging=Path(tmp)
        extract_rar(archive,staging,find_extractor())
        extracted=check_extracted(info,staging)
        shutil.move(str(extracted),str(destination))
    print('RESTORED:',destination,flush=True)
    print('Next: run code/validate_and_analyze_two.py with both results directories.',flush=True)

if __name__=='__main__':
    try:main()
    except Exception as e:
        print('FAILED:',e,file=sys.stderr,flush=True)
        sys.exit(2)
