"""Only external measured inputs in SI enter the experiment."""
import json,math,os
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DATA=(Path(os.environ.get("OMNIGIBSON_DATA_PATH", Path(__file__).resolve().parents[2] / "BEHAVIOR-1K/datasets")) / "behavior-1k-assets/objects")
DEFAULT_COM=(Path(__file__).resolve().parents[2] / "dataset/com_full")
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(path,v):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(v,allow_nan=False,ensure_ascii=False,indent=2,default=lambda x:x.tolist()),encoding='utf8')
    tmp.replace(path)

def manifest():
    src=read(HERE/'pure_manifest.json')
    rows={r['id']:r for r in src}
    if len(rows)!=7670 or len(src)!=len(rows):raise ValueError('expected 7670 unique pure rigid models')
    return rows

def extents(r,c,data):
    cat,model=r['id'].rsplit('-',1)
    d=read(data/cat/model/'misc/metadata.json')
    norm=math.sqrt(sum(v*v for v in r['size']))
    radius=.5*norm+math.dist(d['base_link_offset'],c)
    bb=d.get('link_bounding_boxes',{}).get('base_link',{}).get('collision')
    if bb and bb.get('axis_aligned'):
        b=bb['axis_aligned']
        center=[row[3] for row in b['transform'][:3]]
        radius=max(radius,math.dist(center,c)+.5*math.sqrt(sum(x*x for x in b['extent'])))
    if not math.isfinite(radius) or radius<=0:raise ValueError('invalid bound')
    return radius*1.05

def external(src):
    if src.is_file():
        a=read(src)
        if not isinstance(a,list) or len({x['id'] for x in a})!=len(a):raise ValueError('external list requires unique IDs')
        return {v['id']:v for v in a}
    if not src.is_dir():raise FileNotFoundError(src)
    valid_ids=manifest().keys()
    found={}
    for p in [*src.glob('*-*.json'), *src.glob('[0-7]/*-*.json')]:
        if p.stem not in valid_ids:continue
        if p.stem in found:raise ValueError('duplicate COM record '+p.stem)
        found[p.stem]=p
    return found

def resolve(r,records,data=DATA):
    key=r['id']
    if key not in records:return None,'missing'
    try:
        a=records[key]
        if isinstance(a,Path):
            v=read(a)
            if v.get('id')!=key:return None,'wrong_id'
            if v.get('status') not in ('ok','partial','mounted'):return None,'com_'+str(v.get('status','invalid'))
            if v.get('mass_consistent') is False:return None,'mass_warning'
            m=v['mass_g']/1000
            c=[x/1000 for x in v['com_mm']]
            source=dict(file=str(a),status=v['status'],consistent=v.get('mass_consistent'),spread_g=v.get('mass_spread_g'))
        else:
            m=a['mass_kg']
            c=a['com_m']
            source=dict(status='external')
        if len(c)!=3 or not all(math.isfinite(x) for x in [m,*c]) or m<=0:return None,'invalid_input'
        if not r['size'] or len(r['size'])!=3 or not all(math.isfinite(x) and x>0 for x in r['size']):return None,'invalid_geometry'
        if any(abs(x)>1e5 for x in c):return None,'invalid_input'
        radius=extents(r,c,data)
        return dict(id=key,size=r['size'],mass=m,com=c,radius=radius,source=source),'ready'
    except (KeyError,ValueError,TypeError,OSError,OverflowError,IndexError) as e:
        return None,'input_'+type(e).__name__
