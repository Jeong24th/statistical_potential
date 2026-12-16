"""Recover marker centers from the vector graphics on page 6 of both public PDFs."""
from pathlib import Path
import fitz, numpy as np, hashlib, json
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'analysis'
def extract(path,fig=4):
    with fitz.open(path) as doc:
        paths=doc[5].get_drawings()
    if fig==5:paths=paths[105:]
    frame=paths[0]["rect"]
    assert (frame.x1<320 if fig==4 else frame.x0>320) and 180<frame.width<260 and 175<frame.height<250
    pts={1.5:[],2:[],3:[]} if fig==4 else {1:[]}
    for d in paths:
        r=d["rect"]
        if not d["fill"] or not (2<r.width<8 and 2<r.height<8 and (r.x1<320 if fig==4 else r.x0>320)):
            continue
        fill=np.array(d['fill'])
        if len(fill)!=3 or (fill>.1).sum()!=1:continue
        t=[1.5,2,3][np.argmax(fill)] if fig==4 else 1
        v=np.array([((r.x0+r.x1)/2-frame.x0)/frame.width-.5,.5-((r.y0+r.y1)/2-frame.y0)/frame.height])*.2
        if all(np.linalg.norm(v-w)>1.e-5 for w in pts[t]):pts[t].append(v)
    m=15 if fig==4 else 30
    assert all(len(v)==m for v in pts.values()),{k:len(v) for k,v in pts.items()}
    return (np.vstack([np.c_[np.repeat(t,m),np.arange(1,m+1),xy] for t,xy in pts.items()]),
            dict(file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                 frame_pt=list(frame),width_to_height=frame.width/frame.height))
if __name__=='__main__':
    inputs=[ROOT/'sources'/f for f in ('nsf_10187371.pdf','arxiv_2109.03968.pdf')]
    (a,x),(b,y)=map(extract,inputs)
    for data,f in [(a,'fig4'),(b,'fig4_arxiv')]:
        np.savetxt(OUT/(f+'.csv'),data,delimiter=',',fmt=['%.1f','%d','%.10f','%.10f'],header='t,id,x,y',comments='')
    for i,path in enumerate(inputs):
        data,z=extract(path,5)
        np.savetxt(OUT/(['fig5.csv','fig5_arxiv.csv'][i]),data,delimiter=',',fmt=['%.1f','%d','%.10f','%.10f'],header='t,id,x,y',comments='')
    dif=np.abs(a[:,2:]-b[:,2:]).max()
    print(x,y,dif)
    for t in (1.5,2,3):
        q=a[a[:,0]==t,2:]
        print(t,'center',q.mean(0),'rms',np.sqrt(np.sum(q*q)/15),'radii',np.sort(np.linalg.norm(q,axis=1)))
    (OUT/'extraction.json').write_text(json.dumps({'sources':[x,y],'max_abs_coord_diff':float(dif)},indent=2))
