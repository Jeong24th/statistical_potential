"""Compare the three complete methods, deeper checks, archive and local binary64 replay."""
import numpy as np
import csv, json, sys
from layout import WORK as H, CALCULATIONS as C
D=H
T=np.loadtxt(D/'data/temps.txt')
def write_table(file,rows):
    with (H/file).open('w',newline='',encoding='utf8') as fp:
        w=csv.DictWriter(fp,list(rows[0]));w.writeheader();w.writerows(rows)
def table(file):
    with file.open(encoding='utf-8-sig') as fp:return list(csv.DictReader(fp))
def code(n):
    i,j=divmod(int(n),55)
    return f'{i}-{j}'
def verify(group):
    gas=group=='gas'
    variants=['gas'] if gas else ['control','control_noise']
    n=9000 if gas else 20000
    base=np.load(H/('gas_base.npz' if gas else 'baseline.npz'))
    rows=[];diff=[];results={};arr={}
    deep=table(H/(group+'_fixed.csv'))
    for b,k in enumerate(variants):
        def data(q):
            a=np.fromfile(D/group/q/(k+'.bin'),'<f8').reshape(25,n,6)
            assert np.isfinite(a).all() and np.all(a[...,3:]>0) and np.all(abs(a[...,2])>0)
            return a
        z=data('quad')
        pair=z[...,0].astype(np.uint16)
        second=z[...,1].astype(np.uint16)
        att=(z[...,2]>0)
        for codes in [pair,second]:
            i,j=divmod(codes,55)
            assert np.all((i<j)&(j<55))
        assert (pair!=second).all()
        arr[k+'_pair']=pair
        arr[k+'_second']=second
        arr[k+'_attractive']=att
        check={}
        for alt in ['dd','chol']:
            x=data(alt)
            check[alt]=dict(first=int((x[...,0]!=pair).sum()),second=int((x[...,1]!=second).sum()),sign=int(((x[...,2]>0)!=att).sum()),gap_max_abs=float(np.max(abs(x[...,2]-z[...,2]))))
            if any(check[alt][a] for a in ['first','second','sign']):
                raise ArithmeticError((alt,k,check[alt]))
        raw=base['attractive'][b]
        ref=raw if gas else base['corrected'][b]
        mismatch=att!=ref
        if gas:
            np.testing.assert_array_equal(ref,np.load(C/'comparison/fermi_signs.npz')['signs'].reshape(25,-1))
        else:
            src=table(C/('control/'+k+'.csv'))
            np.testing.assert_array_equal(ref.sum(axis=1),[int(r['attractive']) for r in src])
            np.testing.assert_array_equal(base['screen'][b].sum(axis=1),[int(r['n_check']) for r in src])
        pdiff=pair!=base['pair'][b]
        sdiff=att!=raw
        mask=pdiff|sdiff
        deep_mask=np.zeros_like(mask)
        mp_mask=np.zeros_like(mask)
        max_gap_deviation=0.
        for r in deep:
            if r['group']!=k:continue
            t,i=int(r['t_index']),int(r['shot'])
            assert not deep_mask[t,i]
            deep_mask[t,i]=True
            assert float(r['tau'])==T[t]
            assert int(r['pair'])==pair[t,i] and int(r['attractive'])==att[t,i]
            max_gap_deviation=max(max_gap_deviation,abs(float(r['gap'])-z[t,i,2]))
            if r['gap_80']:
                mp_mask[t,i]=True
                assert abs(float(r['gap_80'])-z[t,i,2])<2e-12
        assert max_gap_deviation<2e-12
        assert not ((mask|(z[...,3]<1e-6))&~mp_mask).any()
        assert not ((z[...,3]<=1e-4)&~deep_mask).any()
        if not gas:assert not (base['screen'][b]&~deep_mask).any()
        for t,i in np.argwhere(mask):
            diff.append(dict(ensemble=k,tau=T[t],run='ABC'[i//3000] if gas else '',index=int(i%3000 if gas else i),
              binary64_pair=code(base['pair'][b,t,i]),high_pair=code(pair[t,i]),binary64_attractive=int(raw[t,i]),high_attractive=int(att[t,i]),
              pair_changed=int(pdiff[t,i]),sign_changed=int(sdiff[t,i]),inside_old_screen='' if gas else int(base['screen'][b,t,i]),
              signed_gap=z[t,i,2],pair_margin=z[t,i,3],mp80=int(mp_mask[t,i])))
        for t,tau in enumerate(T):
            rows.append(dict(ensemble=k,tau=tau,shots=n,raw_attractive=raw[t].sum(),archived_attractive=ref[t].sum(),high_attractive=att[t].sum(),P_att=att[t].mean(),raw_to_high_delta=int(att[t].sum())-int(raw[t].sum()),
              pair_diff=pdiff[t].sum(),sign_diff=sdiff[t].sum(),pair_or_sign_diff=mask[t].sum(),vs_reference_sign_diff=mismatch[t].sum(),
              screen_count='' if gas else base['screen'][b,t].sum(),unscreened_pair_diff='' if gas else (pdiff[t]&~base['screen'][b,t]).sum(),
              unscreened_sign_diff='' if gas else (sdiff[t]&~base['screen'][b,t]).sum(),
              min_sign_margin=np.min(abs(z[t,:,2])),min_pair_margin=np.min(z[t,:,3]),n_fixed210=deep_mask[t].sum(),n_mp80=mp_mask[t].sum()))
        rec=dict(evaluations=att.size,agreement_with_quad=check,raw_count=int(raw.sum()),high_count=int(att.sum()),
              pair_changes=int(pdiff.sum()),sign_changes=int(sdiff.sum()),both=int((pdiff&sdiff).sum()),either=int(mask.sum()),
              vs_reference_sign_mismatch=int(mismatch.sum()),min_pair_margin=float(z[...,3].min()),min_sign_margin=float(np.abs(z[...,2]).min()),
              largest_raw_net_change=float(np.max(abs(raw.mean(axis=1)-att.mean(axis=1)))),
              fixed210=int(deep_mask.sum()),mp80=int(mp_mask.sum()),max_gap_deviation=max_gap_deviation)
        if not gas:
            rec.update(old_screen=int(base['screen'][b].sum()),unscreened_pair_changes=int((pdiff&~base['screen'][b]).sum()),unscreened_sign_changes=int((sdiff&~base['screen'][b]).sum()))
        results[k]=rec
        print(k,rec)
    if not gas:
        a=arr['control_attractive'];b=arr['control_noise_attractive']
        codes=2*a+b
        counts=np.array([np.bincount(c,minlength=4) for c in codes])
        orig=table(C/'comparison/control_pairs.csv')
        np.testing.assert_array_equal([float(r['T']) for r in orig],T)
        old=np.array([[int(r[name]) for name in ('n00','n01','n10','n11')] for r in orig])
        np.testing.assert_array_equal(old,counts)
        arr['joint']=counts
        write_table("joint.csv",[dict(tau=t,n00=a,n01=b,n10=c,n11=d) for t,(a,b,c,d) in zip(T,counts)])
        print('all four paired cells verified for every temperature')
    np.savez_compressed(H/(group+'_high.npz'),temps=T,**arr)
    write_table(group+'_temperatures.csv',rows)
    if diff:write_table(group+'_changes.csv',diff)
    (H/(group+'_result.json')).write_text(json.dumps(results,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':verify(sys.argv[1])
