"""Prepare detection annotations against the exact vertex order used by the ETL run."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import sleep
import os, json, csv, io, threading
import numpy as np
import requests

ROOT = Path(__file__).resolve().parent
SRC = ROOT / 'scale_validation' / 'raw'
from density_data import CACHE as DATA, validation_scenes
from prepare_scale_val import prepare, PROCESSED
BASE = os.environ.get('SCANNET_V2_SCANS_URL','').rstrip('/')
SEM = [3,4,5,6,7,8,9,10,11,12,14,16,24,28,33,34,36,39]
local = threading.local()


def fetch(path, url, decode):
    if path.is_file():
        return decode(path.read_bytes())
    if not hasattr(local, 'client'):
        local.client = requests.Session()
    for attempt in range(4):
        try:
            reply = local.client.get(url, timeout=(12,50))
            reply.raise_for_status()
            result = decode(reply.content)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + '.part')
            tmp.write_bytes(reply.content)
            tmp.replace(path)
            return result
        except Exception:
            if attempt == 3:
                raise
            sleep(2**attempt)


def label_map(raw):
    table = csv.DictReader(io.StringIO(raw.decode('utf-8-sig')), delimiter='\t')
    mapping = {r['raw_category']: int(r['nyu40id']) for r in table}
    assert mapping['chair'] == 5 and mapping['picture'] == 11
    return mapping


def annotate(scene):
    target = DATA / f'{scene}_vert.npy'
    if not target.exists():
        source = PROCESSED / target.name
        if not source.exists():
            prepare(scene)
        import shutil
        shutil.copyfile(source, target)
    prefix = f'{BASE}/{scene}/{scene}'
    agg = '.aggregation.json'
    seg = '_vh_clean_2.0.010000.segs.json'
    groups = fetch(SRC/scene/(scene+agg),prefix+agg,json.loads)['segGroups']
    segs = np.asarray(fetch(SRC/scene/(scene+seg),prefix+seg,json.loads)['segIndices'],dtype=np.int64)
    points = np.load(DATA/(scene+'_vert.npy'),mmap_mode='r')
    assert len(segs)==len(points) and segs.min()>=0
    lookup=np.zeros(int(segs.max())+1,dtype=np.uint32)
    cls=np.zeros_like(lookup)
    for g in groups:
        idx=np.asarray(g['segments'],dtype=int)
        lookup[idx]=g['objectId']+1
        cls[idx]=mapping[g['label']]
    ins=lookup[segs]
    sem=cls[segs]
    boxes=[]
    for g in groups:
        label=mapping[g['label']]
        if label not in SEM:continue
        xyz=points[ins==g['objectId']+1,:3]
        if not len(xyz):continue
        lo,hi=xyz.min(0),xyz.max(0)
        boxes.append([*((lo+hi)/2),*(hi-lo),label])
    boxes=np.asarray(boxes,dtype='float64').reshape(-1,7)
    for name,value in [('bbox',boxes),('ins_label',ins),('sem_label',sem)]:
        out=DATA/f'{scene}_{name}.npy'
        if out.exists():
            assert np.array_equal(np.load(out),value),f'Changed data: {out.name}'
        else:
            tmp=out.with_suffix('.part')
            with tmp.open('wb') as h:
                np.save(h,value)
            tmp.replace(out)
    return len(boxes)


if __name__ == '__main__':
    if not BASE.startswith('https://') or not BASE.endswith('/scans'):
        raise SystemExit('Set SCANNET_V2_SCANS_URL to your authorized HTTPS v2/scans directory.')
    DATA.mkdir(parents=True, exist_ok=True)
    name='scannetv2-labels.combined.tsv'
    mapping=fetch(SRC/name,BASE.rsplit('/',1)[0]+'/tasks/'+name,label_map)
    print(f'{len(mapping)} categories',flush=True)
    all_ids=set(validation_scenes())
    missing=[s for s in sorted(all_ids) if not all((DATA/f'{s}_{key}.npy').exists() for key in ('vert','bbox','ins_label','sem_label'))]
    print(f'Preparing annotations: {len(missing)}',flush=True)
    failed=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs={pool.submit(annotate,s):s for s in missing}
        for i,job in enumerate(as_completed(jobs),1):
            try:job.result()
            except Exception as exc:
                print(jobs[job],type(exc).__name__,str(exc)[:140],flush=True)
                failed.append(jobs[job])
            if i%10==0 or i==1:print('Scenes',i,'failed',len(failed),flush=True)
    if failed:raise RuntimeError(failed)
    print('All annotated. Total GT:',sum(len(np.load(DATA/f'{s}_bbox.npy')) for s in all_ids))
