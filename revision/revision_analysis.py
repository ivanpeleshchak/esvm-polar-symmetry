"""Reproduce the revision analyses against the original archived replication IDs."""
from pathlib import Path
import json, sys, platform
from functools import partial
import numpy as np
from scipy import sparse
from scipy.stats import t
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
import sklearn, scipy, clarabel
from joblib import Parallel, delayed
root=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root/'src'))
from esvm import classification as cl, config as cfg, sim, geometry as geo

def qp(x,y,C=None):
    """Primal hinge SVM with b=0, or direct hard-margin SVM with free b."""
    n,d=x.shape
    z=sparse.csc_matrix(-y[:,None]*x)
    if C is None:
        A=sparse.hstack([z,sparse.csc_matrix(-y[:,None])],format='csc')
        penalty=np.r_[np.ones(d),0.]
        q=np.zeros(d+1); bound=-np.ones(n)
    else:
        eye=sparse.eye(n,format='csc')
        A=sparse.vstack([sparse.hstack([z,-eye]),sparse.hstack([sparse.csc_matrix((n,d)),-eye])],format='csc')
        penalty=np.r_[np.ones(d),np.zeros(n)]
        q=np.r_[np.zeros(d),np.full(n,C)]; bound=np.r_[-np.ones(n),np.zeros(n)]
    s=clarabel.DefaultSettings()
    s.verbose=False; s.max_threads=1
    sol=clarabel.DefaultSolver(sparse.diags(penalty,format='csc'),q,A,bound,[clarabel.NonnegativeConeT(len(bound))],s).solve()
    w=np.asarray(sol.x[:d]); b=sol.x[d] if C is None else 0.
    margin=y*(x@w+b)
    alpha=np.maximum(0,np.asarray(sol.z[:n]))
    if C is not None: alpha=np.minimum(C,alpha)
    primal=.5*(w@w)
    if C is not None: primal+=C*np.maximum(0,1-margin).sum()
    else:
        assert margin.min()>0
        primal/=min(1.,margin.min())**2
    dual=alpha.sum()-.5*np.linalg.norm(x.T@(y*alpha))**2
    diag=dict(status=str(sol.status),iterations=sol.iterations,primal_residual=sol.r_prim,dual_residual=sol.r_dual,relative_gap=float(abs(primal-dual)/max(1.,abs(primal))),violation=float(max(0.,1.-margin.min())) if C is None else None)
    assert diag['status']=='Solved' and diag['relative_gap']<1e-5,diag
    assert C is not None or abs(y@alpha)<1e-6
    return w,b,diag

def one(series,N,rep):
    rng=np.random.default_rng(cfg.seed_e12(series,N,rep))
    sample=(lambda n:sim.sample_pair('quad_small','quad_large',n,rng)) if series=='E1' else (lambda n:sim.sample_chiral(n,rng))
    p,s,y=sample(N); pt,st,yt=sample(cfg.N_TEST)
    assert set(y)=={-1,1} and np.bincount((y>0).astype(int)).tolist()==[N//2,N//2]
    assert np.isfinite(np.r_[p,s,pt,st]).all()
    folds=list(StratifiedKFold(5,shuffle=True,random_state=cfg.CV_SEED).split(s,y))
    assert all(not np.intersect1d(a,b).size for a,b in folds)
    result={}
    for name,kind in [('lin_full','full'),('lin_red','D4' if series=='E1' else 'D3odd')]:
        use_qp=kind=='D3odd'
        def design(tr,pa,sa):
            centres=np.quantile(s[tr],np.linspace(cfg.Q_LO,cfg.Q_HI,cl.L1))
            width=(centres[-1]-centres[0])/(cl.L1-1)
            assert width>0
            F=cl.feats(pa,sa,kind,centres,width)
            assert F.shape==(len(sa),cl.L1*len(cl.harm_list(kind))) and np.isfinite(F).all()
            return F
        def learn(F,z,C):
            if use_qp:
                w,b,diag=qp(F,z,C)
                return lambda test: test@w+b,b,diag
            model=SVC(kernel='linear',C=C).fit(F,z)
            assert model.fit_status_==0
            return model.decision_function,float(model.intercept_[0]),dict(status='Solved',iterations=int(model.n_iter_.sum()))
        scores=np.zeros((len(cl.CL),len(folds))); logs=[]
        for i,(tr,va) in enumerate(folds):
            X,V=design(tr,p[tr],s[tr]),design(tr,p[va],s[va])
            for j,C in enumerate(cl.CL):
                predict,_,diag=learn(X,y[tr],C)
                scores[j,i]=np.mean(np.where(predict(V)>0,1,-1)==y[va])
                logs.append(dict(C=C,fold=i+1,**diag))
        C=cl.CL[np.argmax(scores.mean(axis=1))]
        tr=np.arange(N)
        predict,b,diag=learn(design(tr,p,s),y,C)
        decision=predict(design(tr,pt,st))
        reflected=predict(design(tr,-pt%(2*np.pi),st))
        res=dict(C=C,acc=float(np.mean(np.where(decision>0,1,-1)==yt)),b=b,eq=float(np.mean(abs(reflected+decision))/np.mean(abs(decision))),cv=logs,final=diag)
        result[name]=res
    return series,N,rep,result

def prefix_deficit(angles,r,descending):
    order=np.argsort(-r if descending else r)
    def covers(k):
        s=np.sort(angles[order[:k]])
        return np.diff(np.r_[s,s[0]+2*np.pi]).max()<=np.pi
    left,right=1,len(r)
    if not covers(right): return np.inf
    while left<right:
        mid=(left+right)//2
        if covers(mid): right=mid
        else: left=mid+1
    return abs(r[order[0]]-r[order[left-1]])

def e3a(row):
    N,seed=row['N'],row['seed']
    rng=np.random.default_rng(seed)
    th=rng.uniform(0,2*np.pi,N); k=N//2
    r=np.r_[rng.uniform(geo.am,geo.bm,k),rng.uniform(geo.ap,geo.bp,N-k)]
    y=np.r_[-np.ones(k),np.ones(N-k)]
    F=geo.phi_map(r,th,geo.n,geo.lam)
    w,b,diag=qp(F,y)
    u=w/np.linalg.norm(w); h=1./np.linalg.norm(w)
    ang=(geo.n*th)%(2*np.pi)
    dn=max(prefix_deficit(ang[:k],r[:k],True),prefix_deficit(ang[k:],r[k:],False))
    d=r[k:].min()-r[:k].max(); a=np.linalg.norm(u[1:])
    assert dn+1e-12>=row['DN'] and abs(d-row['dh'])<1e-12
    assert d/2-1e-7<=h<=d/2+dn+1e-7
    assert u[0]>=d/(d+2*dn)-1e-7 and a<=2*np.sqrt(dn*(d+dn))/(d+2*dn)+1e-7
    return dict(**{k:row[k] for k in ['N','rep','seed']}, gamma=h,dh=d,DN=dn,DN_grid=row['DN'],wr=u[0],wth=a,diag=diag)

def synthetic_sensitivity():
    """Neutral XOR geometry with the same labelled reflection; no radar parameters."""
    rows=[]
    for beta in (0.,.10,.25):
        for shift in (0.,.25):
            for scale in (.25,1.,4.):
                for rep in range(20):
                    rng=np.random.default_rng(9012+rep)
                    def sample(n):
                        r=rng.uniform(-1,1,n); a=rng.uniform(-np.pi,np.pi,n)
                        y=np.where(r*np.sin(a)>0,1.,-1.)
                        angle=a+beta+shift*(y>0)
                        return np.c_[r,scale*np.cos(angle),scale*np.sin(angle),r*scale*np.sin(angle)],y
                    X,y=sample(100); V,z=sample(4000)
                    m=SVC(C=1,kernel='linear').fit(X[:,:3],y)
                    w,_,diag=qp(X[:,3:],y,1)
                    rows.append(dict(beta=beta,shift=shift,scale=scale,rep=rep,additive=float(m.score(V[:,:3],z)),interaction=float(np.mean(np.where(V[:,3]*w[0]>0,1.,-1.)==z))))
    return rows

def main():
    out=Path(sys.argv[2]); out.mkdir(exist_ok=True)
    def write(name,d):
        (out/name).write_text(json.dumps(d,indent=1),encoding='utf-8')
    if sys.argv[3]=='class':
        for series in ('E1','E2'):
            old=json.loads((root/'results/raw'/f'res_{series}.json').read_text())
            new={}
            intervals=[]
            for n,runs in old.items():
                ns=int(n)
                records=Parallel(n_jobs=4,verbose=5)(delayed(one)(series,ns,rep) for rep in range(len(runs)))
                new[n]=[]
                for _,_,rep,vals in records:
                    baseline=runs[rep].copy()
                    for model,newvals in vals.items():
                        newvals['original_C']=baseline[model]['C']
                        newvals['original_acc']=baseline[model]['acc']
                    baseline.update(vals); new[n].append(baseline)
                for a,b in [('rbf_inv','rbf'),('lin_red','lin_full')]:
                    d=np.array([100*(x[a]['acc']-x[b]['acc']) for x in new[n]])
                    half=t.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
                    intervals.append(dict(N=ns,pair=f'{a}-{b}',mean=d.mean(),lo=d.mean()-half,hi=d.mean()+half))
                print(series,n,{k:round(100*np.mean([r[k]['acc'] for r in new[n]]),3) for k in new[n][0]},flush=True)
                write(f'res_{series}.json',new);write(f'paired_{series}.json',intervals)
    else:
        archive=json.loads((root/'results/raw/res_E34.json').read_text())
        archive['E3a']=Parallel(n_jobs=2,verbose=5)(delayed(e3a)(r) for r in archive['E3a'])
        diag=[]
        def hard(F,y,C=None):
            w,b,d=qp(F,y)
            diag.append(d)
            return 1/np.linalg.norm(w),w,b
        geo.hard=hard
        archive['E3b']=geo.e3b(); archive['E3c']=geo.e3c()
        archive['E4b']=geo.e4b()
        write('res_E34.json',archive);write('geometry_diagnostics.json',diag)
        write('sensitivity.json',synthetic_sensitivity())
    write('revision_environment.json',dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,clarabel=clarabel.__version__))

if __name__=='__main__': main()
