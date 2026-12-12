#!/usr/bin/env python3
"""Publish and restore exact five-seed inputs/outputs as browser-safe ZIP archives.

This tool NEVER retrains a model or edits source datasets/results. Each ZIP
contains normal files at portable paths and is independently extractable.
The manifest carries SHA-256 for every original file and every ZIP archive.
"""
from __future__ import annotations
import argparse
from collections import deque, Counter
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys
import zipfile

REPO = Path(__file__).resolve().parents[1]
EXPECTED_MODELS = (
    'hybrid_corrected','matched_no_type_proxy','generic_stack','no_dependency',
    'no_adaptive','no_mlp','nbem_prop','random_forest')
EXPECTED_SEEDS = (13,21,42,87,123)
FOLD = re.compile(r'^(.+?)__(.+?)__seed(\d+)__fold(\d+)\.json$')
RUN_FILES = ('run_manifest.json','dataset_hashes.json','dataset_audit.json',
             'validation_report.json','ANALYSIS/analysis_status.json',
             'ANALYSIS/overall_equal_dataset_means.csv',
             'ANALYSIS/per_dataset_equal_weight.csv',
             'ANALYSIS/paired_wilcoxon_holm.csv')
CHUNK_TARGET_UNCOMPRESSED = 48 * 1024 * 1024


def digest(path: Path) -> str:
    h=sha256()
    with path.open('rb') as stream:
        for b in iter(lambda:stream.read(2*1024*1024),b''):
            h.update(b)
    return h.hexdigest()


def json_read(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def safe_relative(raw: str) -> Path:
    p=PurePosixPath(raw)
    if p.is_absolute() or not p.parts or any(v in ('.','..') for v in p.parts):
        raise ValueError('Unsafe archive path: '+raw)
    if any(':' in v or '\\' in v for v in p.parts):
        raise ValueError('Unsafe archive path: '+raw)
    return Path(*p.parts)


def check_scientific_sources(run_manifest):
    local=json_read(REPO/'provenance'/'run_manifest_public.json')
    expected=local['sources']
    if run_manifest['sources'] != expected:
        raise RuntimeError('Scientific SHA-256 values differ from the accepted real run')
    for name,original in expected.items():
        source=REPO/'code'/name
        if not source.is_file() or digest(source)!=original:
            raise RuntimeError('Original source hash mismatch: '+name)
    declared=local['publication_metadata']['original_run_manifest_sha256']
    if run_manifest.get('_source_bytes_digest',declared)!=declared:
        raise RuntimeError('Original run manifest changed')
    args=run_manifest['arguments']
    checks=(args['datasets']=='all',args['models']==','.join(EXPECTED_MODELS),
            args['seeds']==','.join(map(str,EXPECTED_SEEDS)),
            int(args['outer_folds'])==10,int(args['inner_folds'])==3,
            int(args['mlp_iter'])==300,int(args['max_outer_folds'])==0)
    if not all(checks):raise RuntimeError('The original run protocol is not the agreed five-seed experiment')


def collect(results_root: Path, data_root: Path|None, include_data: bool):
    p=results_root/'run_manifest.json'
    if not p.is_file():raise FileNotFoundError('Missing run_manifest.json in results directory')
    manifest=json_read(p)
    manifest['_source_bytes_digest']=digest(p)
    check_scientific_sources(manifest)
    if manifest['python']!='3.10.11' or manifest['versions']['sklearn']!='1.7.2':
        raise RuntimeError('Recorded Python/scikit-learn versions not the agreed environment')
    folds=sorted((results_root/'folds').glob('*.json'))
    if len(folds)!=7640:raise RuntimeError('Expected 7,640 JSON folds; found '+str(len(folds)))
    coverage=Counter()
    for path in folds:
        m=FOLD.fullmatch(path.name)
        if not m:raise RuntimeError('Unexpected fold filename '+path.name)
        ds,mod,seed,fd=m.groups()
        if mod not in EXPECTED_MODELS or int(seed) not in EXPECTED_SEEDS or int(fd)<1:
            raise RuntimeError('Unexpected fold key '+path.name)
        coverage[(ds,mod,int(seed))]+=1
    expected_dataset_hashes=json_read(results_root/'dataset_hashes.json')
    if len(expected_dataset_hashes)!=20:raise RuntimeError('Expected 20 recorded dataset digests')
    if {k[0] for k in coverage}!={*expected_dataset_hashes}:
        raise RuntimeError('Fold dataset inventory disagrees with dataset SHA-256 manifest')
    if len(coverage)!=20*len(EXPECTED_MODELS)*len(EXPECTED_SEEDS):
        raise RuntimeError('Incomplete dataset/model/seed coverage')
    if any(n not in (2,9,10) for n in coverage.values()):
        raise RuntimeError('Unexpected number of folds')
    if {n for _,n in coverage.items()}!={2,9,10}:
        raise RuntimeError('Unexpected fold-count distribution')
    actual_validation=json_read(results_root/'validation_report.json')
    if not (actual_validation.get('record_files')==7640 and actual_validation.get('validated_files')==7640
            and actual_validation.get('no_errors') is True and actual_validation.get('coverage_complete') is True):
        raise RuntimeError('Original server validation report is incomplete')
    for name in RUN_FILES:
        if not (results_root/name).is_file():raise FileNotFoundError('Missing '+name)
    rows=[(p,'results/five_seed/'+p.relative_to(results_root).as_posix())
          for p in folds]
    rows.extend((results_root/name,'results/five_seed/'+name) for name in RUN_FILES)
    data_rows=[]
    if include_data:
        if data_root is None:raise RuntimeError('--data-root required for dataset packaging')
        data_files=sorted((data_root/'datasets'/'processed').glob('*/*.csv'))
        if len(data_files)!=20:raise RuntimeError('Exactly 20 processed CSV files required; found '+str(len(data_files)))
        keys={p.stem for p in data_files}
        if keys!=set(expected_dataset_hashes):raise RuntimeError('CSV dataset keys differ from the original run')
        for file in data_files:
            if digest(file)!=expected_dataset_hashes[file.stem]:
                raise RuntimeError('Original dataset SHA-256 mismatch: '+str(file))
        data_rows=[(p,'data/'+p.relative_to(data_root).as_posix()) for p in data_files]
    return rows,data_rows,manifest


def zip_group(target: Path,group):
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=False) as z:
        for src,relative in group:
            safe_relative(relative)
            z.write(src,arcname=relative)
    return target.stat().st_size


def pack_groups(entries,folder,stem,max_bytes):
    folder.mkdir(parents=True,exist_ok=True)
    groups=[];group=[];size=0
    for entry in entries:
        n=entry[0].stat().st_size
        if group and size+n>CHUNK_TARGET_UNCOMPRESSED:
            groups.append(group);group=[];size=0
        group.append(entry);size+=n
    if group:groups.append(group)
    pending=deque(groups)
    archives=[]
    while pending:
        group=pending.popleft()
        dest=folder/(f'{stem}_{len(archives)+1:03d}.zip')
        final_size=zip_group(dest,group)
        if final_size>max_bytes:
            dest.unlink()
            if len(group)<2:
                raise RuntimeError('Single input file exceeds ZIP size limit: '+group[0][1])
            cut=max(1,len(group)//2)
            pending.appendleft(group[cut:]);pending.appendleft(group[:cut])
            continue
        meta={'archive':dest.relative_to(REPO).as_posix(),'sha256':digest(dest),
              'bytes':final_size,'file_count':len(group),
              'members':[x[1] for x in group]}
        archives.append(meta)
        print('ARCHIVE',meta['archive'],'files',len(group),'MiB',round(final_size/1024**2,2),flush=True)
    return archives


def pack(args):
    root=Path(args.results_root).resolve()
    data=Path(args.data_root).resolve() if args.data_root else None
    if args.include_datasets and not args.acknowledge_dataset_rights:
        raise RuntimeError('Dataset redistribution permission must be checked before publication; use --acknowledge-dataset-rights only after that check')
    rows,datarows,manifest=collect(root,data,args.include_datasets)
    archives_root=REPO/'assets'
    preexisting=list((archives_root/'results').glob('folds_*.zip'))+list((archives_root/'data').glob('datasets_*.zip'))
    if preexisting or (archives_root/'archive_manifest.json').exists():
        raise RuntimeError('Existing archives detected; use a fresh repository directory (no silent overwrite).')
    for src,_ in rows+datarows:
        if not src.is_file():raise FileNotFoundError(str(src))
    file_hashes=[]
    total=len(rows)+len(datarows)
    print('HASHING',total,'source files ...',flush=True)
    for i,(src,relative) in enumerate(rows+datarows,1):
        file_hashes.append({'path':relative,'sha256':digest(src),'bytes':src.stat().st_size})
        if i%1000==0:print('HASHED',i,'/',total,flush=True)
    bytes_limit=int(args.max_mib*1024**2)
    ars=pack_groups(rows,archives_root/'results','folds',bytes_limit)
    ars+=pack_groups(datarows,archives_root/'data','datasets',bytes_limit) if datarows else []
    out={'schema':1,'archive_max_mib':args.max_mib,'record_files':7640,
         'dataset_files_included':len(datarows),'data_redistribution_permission_asserted':bool(datarows),
         'original_run_manifest_sha256':manifest['_source_bytes_digest'],
         'scientific_source_sha256':manifest['sources'],
         'archives':ars,'files':file_hashes}
    dest=archives_root/'archive_manifest.json'
    dest.write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    print('READY:',len(ars),'archive files; index',dest,'; original files',len(file_hashes),flush=True)


def verify_archive_index():
    index=REPO/'assets'/'archive_manifest.json'
    if not index.is_file():raise FileNotFoundError('assets/archive_manifest.json not uploaded')
    manifest=json_read(index)
    all_declared={p['path']:p for p in manifest['files']}
    if len(all_declared)!=len(manifest['files']):raise RuntimeError('Repeated file path in archive manifest')
    declared_members=[]
    for archive in manifest['archives']:
        name=archive['archive'];safe_relative(name)
        path=REPO/name
        if not path.is_file():raise FileNotFoundError('Missing archive '+name)
        if path.stat().st_size!=archive['bytes'] or digest(path)!=archive['sha256']:
            raise RuntimeError('Archive SHA/size mismatch: '+name)
        if path.stat().st_size>manifest['archive_max_mib']*1024**2:
            raise RuntimeError('Archive exceeds declared GitHub file cap: '+name)
        with zipfile.ZipFile(path) as z:
            if z.testzip() is not None:raise RuntimeError('Corrupt archive: '+name)
            members=z.namelist()
        if members!=archive['members'] or len(members)!=archive['file_count']:
            raise RuntimeError('Incorrect ZIP membership: '+name)
        for n in members:safe_relative(n)
        declared_members.extend(members)
    if len(declared_members)!=len(set(declared_members)):
        raise RuntimeError('Duplicate file across archives')
    if set(declared_members)!=set(all_declared):
        raise RuntimeError('Missing/extra source files across ZIP archives')
    if sum(m.startswith('results/five_seed/folds/') for m in declared_members)!=7640:
        raise RuntimeError('Expected 7640 original fold files')
    if sum(m.startswith('data/datasets/processed/') for m in declared_members)!=manifest['dataset_files_included']:
        raise RuntimeError('Data file count mismatch')
    print('ARCHIVES VERIFIED',len(manifest['archives']),'SOURCE FILES',len(declared_members),flush=True)
    return manifest,all_declared


def restore(args):
    manifest,files=verify_archive_index()
    destination=Path(args.destination).resolve()
    destination.mkdir(parents=True,exist_ok=True)
    for ai,archive in enumerate(manifest['archives'],1):
        print('RESTORE',ai,'/',len(manifest['archives']),archive['archive'],flush=True)
        with zipfile.ZipFile(REPO/archive['archive']) as z:
            for info in z.infolist():
                rel=safe_relative(info.filename)
                dest=destination/rel
                dest.parent.mkdir(parents=True,exist_ok=True)
                spec=files[info.filename]
                if dest.is_file():
                    if dest.stat().st_size!=spec['bytes'] or digest(dest)!=spec['sha256']:
                        raise RuntimeError('Destination already contains a different file: '+str(dest))
                    continue
                temp=dest.with_name(dest.name+'.partial_restore')
                with z.open(info) as src, temp.open('wb') as dst:
                    import shutil
                    shutil.copyfileobj(src,dst,1024*1024)
                if temp.stat().st_size!=spec['bytes'] or digest(temp)!=spec['sha256']:
                    temp.unlink(missing_ok=True)
                    raise RuntimeError('Restored file SHA-256 mismatch: '+info.filename)
                os.replace(temp,dest)
    print('RESTORED',len(files),'verified original files into',destination,flush=True)
    print('DATA ROOT:',destination/'data',flush=True)
    print('RUN ROOT:',destination/'results'/'five_seed',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    pk=sub.add_parser('pack',help='Create GitHub-browser-safe ZIPs from actual server directories')
    pk.add_argument('--results-root',required=True)
    pk.add_argument('--data-root')
    pk.add_argument('--include-datasets',action='store_true')
    pk.add_argument('--acknowledge-dataset-rights',action='store_true')
    pk.add_argument('--max-mib',type=float,default=18.0)
    rs=sub.add_parser('restore',help='Verify archive content SHA256 and restore original files')
    rs.add_argument('--destination',default=str(REPO/'workspace'))
    sub.add_parser('verify-archives',help='Check all ZIPs and manifest, no extracting')
    a=p.parse_args()
    if a.command=='pack':
        if not 0.5<=a.max_mib<=24.0: p.error('--max-mib must be between 0.5 and 24 for GitHub browser safety')
        pack(a)
    elif a.command=='restore':restore(a)
    else:verify_archive_index()

if __name__=='__main__':
    try:main()
    except Exception as ex:
        print('ERROR:',ex,file=sys.stderr,flush=True)
        sys.exit(2)
