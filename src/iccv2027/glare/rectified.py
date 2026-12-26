"""Word-level Total-Text rectification. Uses the identical map for all four views."""
import json
import runpy
import sys
from pathlib import Path
import cv2
import numpy as np
import protocol
from protocol import ROOT,digest,save

def maps(polygon):
    p=np.asarray(polygon,np.float32).reshape(-1,2)
    if len(p)%2==0:
        top,bottom=np.split(p,2)
        bottom=bottom[::-1]
        delta=bottom-top
        direction=np.diff((top+bottom)/2,axis=0)
        side=(direction[:,0]*(delta[:-1,1]+delta[1:,1])-
              direction[:,1]*(delta[:-1,0]+delta[1:,0]))
        usable=np.all(side>0) and np.all(np.linalg.norm(direction,axis=1)>0)
    else:
        usable=False
    if not usable:
        # Irregular topology: deskew the enclosing box and record this fallback.
        corners=cv2.boxPoints(cv2.minAreaRect(p))
        edges=np.roll(corners,-1,axis=0)-corners
        u=edges[np.argmax(np.linalg.norm(edges,axis=1))]
        if u[0]<0 or (abs(u[0])<1e-6 and u[1]<0):
            u=-u
        u=u/max(.001,np.linalg.norm(u))
        v=np.array([-u[1],u[0]])
        a,b=(p@u).min(),(p@u).max()
        c,d=(p@v).min(),(p@v).max()
        top=np.array([a*u+c*v,b*u+c*v])
        bottom=np.array([a*u+d*v,b*u+d*v])
    center=(top+bottom)/2
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(center,axis=0),axis=1))]
    w=max(2,round(float(s[-1]))+1)
    h=max(2,round(float(np.median(np.linalg.norm(bottom-top,axis=1))))+1)
    xs=np.linspace(0,s[-1],w)
    lines=[np.stack([np.interp(xs,s,line[:,dim]) for dim in (0,1)],axis=-1) for line in (top,bottom)]
    xy=lines[0]+np.linspace(0,1,h)[:,None,None]*(lines[1]-lines[0])
    return xy[:,:,0].astype('float32'),xy[:,:,1].astype('float32'),'paired polygon chains' if usable else 'oriented box'

def prepare():
    base=ROOT/'results'
    original=base/'glare.json'
    items=json.loads(original.read_text())['records']
    ann={a['id']:a for a in json.loads(Path('/glare/clean/totaltext_dev.json').read_text())['annotations']}
    src=Path('/glare')
    images={(r['image_id'],r['severity']):r for r in map(json.loads,(src/'manifest.jsonl').read_text().splitlines())}
    directory=ROOT/'assets/glare-rectified'
    directory.mkdir(exist_ok=True)
    rows=[]
    scene=None
    for item in items:
        iid,level,pid=item['scene'],item['severity'],item['pair_id']
        if iid!=scene:
            views=[]
            for j in range(4):
                r=images[iid,j]
                assert digest(src/r['output'])==r['output_sha256']
                views.append(cv2.imread(str(src/r['output'])))
            scene=iid
            cache={}
        if pid not in cache:
            seg=ann[pid]['segmentation']
            assert len(seg)==1
            mx,my,kind=maps(seg[0])
            mask=np.zeros(views[0].shape[:2],np.uint8)
            cv2.fillPoly(mask,[np.array(seg[0],np.int32).reshape(-1,2)],1)
            mask=cv2.remap(mask,mx,my,cv2.INTER_NEAREST)
            maskfile=directory/f'{pid}-polygon.png'
            assert mask.any() and cv2.imwrite(str(maskfile),mask)
            clean=cv2.remap(views[0],mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            cache[pid]=(mx,my,mask.astype(bool),clean,kind,maskfile)
        mx,my,inside,clean,kind,maskfile=cache[pid]
        crop=cv2.remap(views[level],mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        clipped=inside&(crop>=250).all(2)
        new=clipped&~(clean>=250).all(2)
        frac=float(new.sum()/inside.sum())
        dest=directory/(item['id']+'.png')
        assert cv2.imwrite(str(dest),crop)
        rows.append(dict(item,file=str(dest.relative_to(ROOT)),sha256=digest(dest),width=crop.shape[1],
            geometry=kind,polygon_mask=str(maskfile.relative_to(ROOT)),mask_sha256=digest(maskfile),
            sat_total=float(clipped.sum()/inside.sum()),sat_new=frac,sat_cols=np.flatnonzero(new.any(0)).tolist(),
            bucket=0 if frac==0 else 1+int(np.searchsorted([.1,.3,.6],frac))))
    assert len(rows)==len(set(r['id'] for r in rows))==5544
    save(protocol.OUT/'glare.json',dict(records=rows,n=len(rows),source_sha256=digest(original),script_sha256=digest(__file__)))

if __name__=='__main__':
    protocol.OUT=protocol.OUT/'rectified'
    entry=sys.argv.pop(1)
    if entry=='prepare':
        prepare()
    else:
        assert entry in ('infer','parseq_dev','zero_mask','disagreement')
        sys.argv[0]=str(ROOT/(entry+'.py'))
        runpy.run_path(sys.argv[0],run_name='__main__')
