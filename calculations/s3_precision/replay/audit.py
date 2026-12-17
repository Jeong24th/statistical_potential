"""Reconstruct every Table S3 row and test sign, identity, maxima, crossings, and archives."""
import csv, json, hashlib
from pathlib import Path
import numpy as np
import prepare
def write_csv(path,rows):
    with open(path,'w',encoding='utf-8-sig',newline='') as fo:
        w=csv.DictWriter(fo,list(rows[0]));w.writeheader();w.writerows(rows)
def read(path):
    return json.loads(Path(path).read_text('utf8'))
raw,noisy,T,plan=prepare.metadata()
names=[q[0] for q in plan]
ref=read('reference.json')
assert tuple(ref['shape'])==(27,25,1800)
arch,byrun,flags=prepare.archive_data(raw,noisy,T)
def load_folder(folder):
    result=np.stack([np.fromfile(f'{folder}/{n}.bin',dtype='<f8').reshape(len(T),1800,6) for n in names])
    assert np.isfinite(result).all()
    assert np.all(result[...,3:]>0) and np.all(abs(result[...,2])>0)
    return result
def shot(k,t,j):
    return dict(variant=names[k],temperature=float(T[t]),run='ABC'[j//600],shot=int(j%600),
                seed=20261216+int(k)-11 if k>=11 else '')
def pair(c):return list(divmod(int(c),55))
def crossing(counts,n=1800):
    z=2*counts-n
    assert not ((z[:-1]==0)&(z[1:]==0)).any()
    out=[]
    for i in range(len(z)):
        if z[i]==0: out.append(float(T[i]))
        elif i<len(z)-1 and z[i]*z[i+1]<0:
            out.append(float(T[i]+z[i]*(T[i+1]-T[i])/(z[i]-z[i+1])))
    return out
with np.load('reference.npz') as r:
    assert list(r["names"])==names
    bsign,bpair=r["attractive"],r["pair"]
d=load_folder('quad')
assert np.max(abs(d[...,2]))<=1.
hp=d[...,2]>0
p=d[...,0].astype(np.uint16)
hpcount=hp.sum(axis=-1)
count64=bsign.sum(axis=-1)
np.savez_compressed('high_precision.npz',names=np.array(names),temps=T,attractive=hp,pair=p,
                    second=d[...,1].astype(np.uint16))
summary=dict(total=int(hp.size),conditions=12,temperatures=25,shots_per_temperature=1800,
             independent_perturbations_at_015=16,groups=len(plan),pair_code='55*i+j, zero based, i<j in retained array',
             index='Run A,B,C, zero-based local sample 0..599',reference='binary64 local replay',high_precision='quad',
             source_sha256=ref['input_sha256'],checks={})
for tag in ('dd','chol'):
    other=load_folder(tag)
    res=dict(different_winners=int(np.count_nonzero(p!=other[...,0])),
             different_signs=int(np.count_nonzero(hp!=(other[...,2]>0))),
             different_second_pairs=int(np.count_nonzero(d[...,1]!=other[...,1])),
             max_abs_signed_gap_discrepancy=float(np.max(abs(d[...,2]-other[...,2]))))
    assert not res['different_winners'] and not res['different_signs'] and not res['different_second_pairs']
    summary["checks"][tag]=res;del other
each=[]
for n in names:
    k=names.index(n)
    np.testing.assert_array_equal(hpcount[k],arch[n])
    perrun=hp[k].reshape(25,3,600).sum(axis=-1)
    if n in flags:
        np.testing.assert_array_equal(hp[k].reshape(25,3,600),flags[n])
        np.testing.assert_array_equal(perrun,byrun[n])
    if n in raw['variants']:
        v=raw['variants'][n]
        np.testing.assert_allclose((perrun/600).std(axis=1,ddof=1),v['run_spread'],rtol=0,atol=1e-14)
        if 'identity_retained' in v:
            np.testing.assert_allclose((p[k]==p[0]).mean(axis=-1),v['identity_retained'],rtol=0,atol=1e-14)
    for i,t in enumerate(T):
        each.append(dict(variant=n,temperature=t,seed=20261216+k-11 if k>=11 else '',shots=1800,
             count_archived=int(arch[n][i]),count_binary64=int(count64[k,i]),count_high=int(hpcount[k,i]),
             P_att_high=float(hpcount[k,i]/1800),n_sign_changed=int(sum(bsign[k,i]!=hp[k,i])),
             n_pair_changed=int(sum(bpair[k,i]!=p[k,i])),min_sign_margin=float(abs(d[k,i,:,2]).min()),
             min_pair_margin=float(d[k,i,:,3].min()),runA=int(perrun[i,0]),runB=int(perrun[i,1]),runC=int(perrun[i,2])))
write_csv('cells.csv',each)
summary.update(archived_count_matches=len(each),archived_individual_matches=sum(a.size for a in flags.values()),
               archived_run_counts=sum(a.size for a in byrun.values()),archive_run_sd_matches=11*25,archive_retention_matches=100)
changes=[]
for k,i,j in np.argwhere((hp!=bsign)|(p!=bpair)):
    changes.append(dict(**shot(k,i,j),pair64=pair(bpair[k,i,j]),pair_high=pair(p[k,i,j]),
        attractive64=bool(bsign[k,i,j]),attractive_high=bool(hp[k,i,j]),runner_up=pair(d[k,i,j,1]),
        signed_gap=d[k,i,j,2],pair_margin=d[k,i,j,3],archived_count=int(arch[names[k]][i]),
        binary64_count=int(count64[k,i]),high_count=int(hpcount[k,i])))
summary.update(changes=changes,total_pair_changes=int((p!=bpair).sum()),total_sign_changes=int((hp!=bsign).sum()))
if changes:
    write_csv('changes.csv',changes)
special=read('cases_80.json')
for case in special:
    k=names.index(case['variant']);i=list(T).index(case['temperature']);j='ABC'.index(case['run'])*600+case['shot']
    assert pair(p[k,i,j])==case['winner']['pair'] and pair(d[k,i,j,1])==case['second']['pair']
    assert hp[k,i,j]==case['winner']['attractive']
    assert abs(d[k,i,j,3]-float(case['relative_pair_margin']))<1.e-13
summary['minima']={}
for label,key in [('opposite_sign',2),('any_competitor',3)]:
    k,i,j=np.unravel_index(np.argmin(abs(d[...,key])),p.shape)
    summary['minima'][label]=dict(**shot(k,i,j),relative_gap=float(abs(d[k,i,j,key])),pair=pair(p[k,i,j]))
sets=set()
for fname in ['deep.csv','deep_suspects.csv','deep_80.csv']:
    sample=list(csv.DictReader(open(fname,encoding='utf8')))
    errs=[]
    for x in sample:
        k=names.index(x['variant']);i=int(x['t_index']);j=int(x['shot'])
        sets.add((k,i,j))
        assert p[k,i,j]==int(x['pair']) and hp[k,i,j]==bool(int(x['attractive']))
        errs.append(abs(d[k,i,j,2]-float(x['gap'])))
    summary['checks'][fname]=dict(checked=len(sample),max_signed_gap_deviation=float(max(errs)))
    assert max(errs)<1.e-12
summary['unique_deeper_checks']=len(sets)
assert all(tuple(z) in sets for z in np.argwhere((hp!=bsign)|(p!=bpair)|(d[...,3]<=1e-4)|(d[...,4]>=1e12)))
# Table S3 uses the mean classification of 16 position draws per original
# shot at 0.15. Repeats are not additional independent gas configurations.
rows=[]
tab=[]
expected=['0.639','0.635','0.671','0.642','0.650','0.660','0.731 (0.658)','0.578 (0.636), 0.589 (0.648), 0.606 (0.667)','0.828 (0.662)','0.558 (0.670)','0.637','0.636']
exmax=[0,.012,.027,.055,.059,.123,.086,.084,.181,.157,.027,.028]
for no,key in enumerate([0,1,2,3,-1,4,5,6,7,8,9,10]):
    group=[key] if key!=-1 else list(range(11,27))
    name=names[key] if key!=-1 else 'noise0.15'
    den=1800*len(group)
    w=hpcount[group].sum(axis=0)
    wb=count64[group].sum(axis=0)
    f=plan[key][3] if key!=-1 else 1
    xx=crossing(w,den)
    if key!=-1:
        assert abs(xx[0]-raw['variants'][name]['T_cross'])<1.e-12
    else:
        assert abs(xx[0]-noisy['averaged_curve']['crossing'])<1.e-12
        np.testing.assert_allclose(w/den,noisy['averaged_curve']['p'],atol=1.e-14,rtol=0)
    xx64=crossing(wb,den)
    np.testing.assert_allclose(xx64,xx,atol=1.e-14,rtol=0)
    delta=w-hpcount[0]*len(group)
    db=wb-count64[0]*len(group)
    ma=float(abs(delta).max()/den)
    assert abs(db).max()==abs(delta).max()
    def fmt(x):return f'{x:.3f} ({f*x:.3f})' if f!=1 else f'{x:.3f}'
    display=', '.join(map(fmt,xx))
    assert display==expected[no] and round(ma,3)==exmax[no],(key,display,ma)
    rows.append(dict(variant=name,evaluations=len(group)*45000,
            changed_sign=int((bsign[group]!=hp[group]).sum()),changed_pair=int((bpair[group]!=p[group]).sum()),
            crossings=display,max_abs_change=ma,max_at_tau='' if ma==0 else ', '.join(str(x) for x in T[abs(delta)==abs(delta).max()]),
            true_tau=', '.join(f'{x:.10f}' for x in xx),
            assigned_tau=', '.join(f'{x*f:.10f}' for x in xx) if f!=1 else '',
            min_relative_pair_margin=float(d[group,:,:,3].min()),min_relative_sign_margin=float(abs(d[group,:,:,2]).min())))
    for i,t in enumerate(T):
        tab.append(dict(variant=name,tau=t,denominator=den,count_high=int(w[i]),P_att_high=w[i]/den,
                    P_att_binary64=wb[i]/den,delta_P_vs_unperturbed=delta[i]/den))
summary['table']=rows
summary['total_crossings']=sum(len(x['true_tau'].split(', ')) for x in rows)
assert len(tab)==300 and summary['total_crossings']==14
ev=[crossing(x) for x in hpcount[11:]]
summary['noise015_crossings']=ev
assert len(sum(ev,[]))==22
write_csv('table_s3.csv',rows)
write_csv('curves.csv',tab)
# Individual classification arrays underlying every interval used for S3, including
# all f=1.1 paired contrasts and the unperturbed reference, have been compared.
for n in ['base','Tx1.1']:
    assert n in flags
assert all(f'noise015_{r:02d}' in flags for r in range(16))
Path('summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n',encoding='utf8',newline='\n')
print(summary['total_pair_changes'],summary['total_sign_changes'],summary['unique_deeper_checks'],summary['total_crossings'])
print(summary['checks'])
for row in rows:print(row['variant'],row['crossings'],f"{row['max_abs_change']:.6f}")
