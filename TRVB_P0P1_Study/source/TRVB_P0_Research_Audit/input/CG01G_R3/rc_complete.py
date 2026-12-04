"""RC-TMPC fixed-reference objective-only pilot. Keep original G constraints.
Run from a copy of the G-R3 package. No template search, no constraint relaxation.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,time,traceback,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from itertools import product
import numpy as np
import scipy,casadi as ca
from scipy import sparse,linalg
from scipy.optimize import linprog
import run_r3 as r3
import run_g as g
import run_r2 as r2
ROOT=Path(__file__).resolve().parent
OUT=Path(os.environ.get('RC_OUT',ROOT/'rc_results'))
N=g.N; Q,R,P=g.Q,g.R,g.P; gam=g.GAMMA; TOL=g.TOL; STEPS=60
SEED=2026120319; POLICIES=('ORIGINAL','PROJECTION','RC'); TEMPLATES=('AUTHOR','RR')
# Numerical gap tolerance matching the archived MO objective test.
GAP_TOL=1e-5
read,write,sha=g.read,g.write,g.sha
peak=g.positive_max

def cmat(x):return ca.DM(sparse.csc_matrix(x))

def model(name,rho):return r3.cfor(name,rho)

def rc_matrices(c):
    d=c._moments; K=c.K; H=R+c.ref.B.T@P@c.ref.B
    sx,su=d['sx'],d['su']; Mq=d['MQ']-sx.T@Q@sx; Mr=d['MR']-su.T@R@su; Mt=d['MP']-sx.T@P@sx
    E=np.c_[-K,np.eye(3),su-K@sx];HS=E.T@H@E;HS[13:,13:]+=Mq+Mr
    HH=sparse.block_diag([2*HS]*N,format='lil');HH[-3:,-3:]+=2*gam**2*Mt;HH=HH.tocsc();ll=np.zeros(N*c.k);ll[-3:]=2*gam*(1-gam)*Mt@np.ones(3)
    mat=HH[c.free,:][:,c.free].tocsc(); return (mat+mat.T)*.5,HH[c.free,:][:,c.fixed].toarray(),ll[c.free],float((1-gam)**2*np.ones(3)@Mt@np.ones(3)),(Mq,Mr,Mt),H

def decode(c,x,p):return c.decode(x,p)

def values(c,x,p):
    z,v,a=decode(c,x,p); d=c._moments; sx,su=d['sx'],d['su']; mq=d['MQ']-sx.T@Q@sx;mr=d['MR']-su.T@R@su;mt=d['MP']-sx.T@P@sx
    m=z+a@sx.T; n=v+a@su.T; at=gam*a[-1]+1-gam; mn=gam*z[-1]+sx@at
    Mnext=np.vstack((m[1:],mn));q=m@c.ref.A.T+n@c.ref.B.T;eta=Mnext-q
    H=R+c.ref.B.T@P@c.ref.B;err=n-m@c.K.T;gs=np.einsum('ti,ij,tj->t',err,H,err);om=float(np.einsum('ti,ij,tj->',a,mq+mr,a)+at@mt@at)
    psi=float(2*np.einsum('ti,ij,tj->',q,P,eta)+np.einsum('ti,ij,tj->',eta,P,eta));jc=float(x@P@x+sum(gs)+om);jo=float(np.einsum('ti,ij,tj->',m,Q,m)+np.einsum('ti,ij,tj->',n,R,n)+mn@P@mn+om)
    return jc,jo,om,psi,float(gs[0]),float(np.max(np.linalg.norm(eta,axis=1))),abs(jo-jc-psi)

class Policy:
    def __init__(self,c,policy):
        self.c=c;self.policy=policy;self.solvers={};self.Hric=R+c.ref.B.T@P@c.ref.B
        if policy=='RC':self.H,self.qx,self.ql,self.const,self.cov,_=rc_matrices(c);self.xcost=P+c.K.T@self.Hric@c.K
        elif policy=='ORIGINAL':self.H=c.H;self.qx=c.linear_fixed;self.ql=c.linear_offset;self.const=c.terminal_constant;self.xcost=Q
        else:return
        self.M=c.Gs.tocsr();self.keep=np.asarray(abs(self.M).sum(axis=1)).ravel()>0;self.M=self.M[self.keep].tocsc();self.gs=c.gs[self.keep]
        # From physical box constraints and paired opposite nonzero support: z,v,alpha bounded.
        ref=c.ref;ar=[]
        for b,ids in enumerate(g.BLOCKS):
            bounds=np.r_[2*ref.hx[list(ids)]/(ref.state_support[list(ids)]+ref.state_support[np.asarray(ids)+10]), (ref.hu[b]+ref.hu[b+3])/(ref.input_support[b]+ref.input_support[b+3])]
            ar.append(min(bounds))
        self.box=np.tile(np.r_[ref.hx,np.maximum(ref.hu[:3],ref.hu[3:]),ar],N)[c.free]*1.0000001
        assert (self.box>0).all()
    def solver(self,name):
        if name not in self.solvers:
            opt={'error_on_fail':False,'print_time':False}
            if name=='proxqp':opt.update(warm_start_primal=False,warm_start_dual=False,proxqp={'eps_abs':1e-9,'eps_rel':1e-9,'max_iter':1000,'verbose':False})
            else:opt.update(osqp={'eps_abs':1e-9,'eps_rel':1e-9,'max_iter':12000,'verbose':False,'polish':True})
            self.solvers[name]=ca.conic('rc_'+self.policy.lower()+name,name,{'h':cmat(self.H).sparsity(),'a':cmat(self.M).sparsity()},opt)
        return self.solvers[name]
    def solve(self,x):
        c=self.c;tick=time.perf_counter()
        if self.policy=='PROJECTION':
            o=c.solve(x)
            if o['accepted']:
                full=np.c_[o['z'],o['v'],o['alpha']].ravel();p=full[c.free];o.update(p=p,gap=None,solver=o['status'],objective=float((o['u']-c.K@x)@self.Hric@(o['u']-c.K@x)))
            return o
        b0=c.rhs-c.C@x; b=b0[self.keep]/self.gs;q=self.ql+self.qx@x;attempts=[]
        if np.any(-b0[~self.keep]>TOL):return dict(accepted=False,status='CONSTANT_ROW',attempts=[])
        for name in ('proxqp','osqp'):
            try:
                solver=self.solver(name);res=solver(h=cmat(self.H),g=q,a=cmat(self.M),lba=-np.inf,uba=b,lbx=-np.inf,ubx=np.inf);p=np.asarray(res['x']).ravel();lam=np.maximum(np.asarray(res['lam_a']).ravel(),0.)
                if not(np.isfinite(p).all() and np.isfinite(lam).all()):raise RuntimeError('nonfinite')
                z,v,a=decode(c,x,p);e,nxt=c.check_plan(x,z,v,a);physical=max(max(e.values()),peak(c.G@p-b0));grad=self.H@p+q;slack=b-self.M@p;gap=float(abs(lam@slack)+abs(grad+self.M.T@lam)@(self.box+abs(p)));obj=float(.5*p@(self.H@p)+q@p+x@self.xcost@x+self.const)
                if physical<=TOL and gap>GAP_TOL*(1+abs(obj)):
                    lp=linprog(grad,A_ub=self.M,b_ub=b,bounds=[(-j,j) for j in self.box],method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
                    if lp.success:
                        ld=np.maximum(-np.asarray(lp.ineqlin.marginals),0.);gap2=float(abs(ld@slack)+abs(grad+self.M.T@ld)@(self.box+abs(p)));gap=min(gap,gap2)
                attempts.append({'solver':name,'status':str(solver.stats().get('return_status')),'physical':physical,'gap':gap,'objective':obj})
                if physical<=TOL and gap<=GAP_TOL*(1+abs(obj)):
                    jc,jo,om,psi,gv,eta,err=values(c,x,p);expected=jc if self.policy=='RC' else jo
                    assert abs(expected-obj)<=1e-8*(1+abs(obj)),(expected,obj)
                    return dict(accepted=True,status='ACCEPTED',u=v[0].copy(),p=p,z=z,v=v,alpha=a,next_offset=nxt,numerical_residual=physical,gap=gap,solver=name,objective=obj,attempts=attempts,seconds=time.perf_counter()-tick)
            except Exception as e:attempts.append({'solver':name,'error':repr(e)})
        return dict(accepted=False,status='QP_UNRESOLVED',attempts=attempts,seconds=time.perf_counter()-tick)

def freeze():
    OUT.mkdir(parents=True,exist_ok=False)
    protocol={'scope':'Objective-only comparison, no template fitting, G-R3 frozen references; 60 steps, identical disturbances/initial conditions, no timing claim. New seed fixed before closed-loop outcomes. G-R3 tasks are regression, not independent. AUTHOR and RR only, no BA. Original and RC identical numerical QP chain. LQR projection uses G-R3 LP chain. Disturbance .75 uses RR only, .1 availability only (rho=1).','seed':SEED,'N':N,'gamma':gam,'tol':TOL,'gap_tol':GAP_TOL,'policies':POLICIES,'templates':TEMPLATES,'gate':{'RR_RC_vs_AUTHOR_RC':'per cohort mean cost/RMS <=1.05, every ratio <=1.10; complete and valid','RC_advantage_vs_RR_projection':'descriptive, require >=5% mean cost or RMS improvement in a predeclared cohort without >5% degradation other metric, all paired tasks complete, no single metric >1.10. Not confirmatory statistical superiority.','capacity':'inherited certified lower vs AUTHOR upper >=1.10','high':'all RR at rho=.75 complete','separation':'all directions satisfying gap>=.02 recorded, both wins and losses; descriptive numeric feasibility'},'environment':{'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'casadi':ca.__version__},'script_sha':sha(__file__)}
    write(OUT/'protocol.json',protocol)
    rng=np.random.default_rng(SEED); hx=model('AUTHOR',.3).ref.hx; tasks=[]; profiles={};rad=[]
    dirs=np.r_[rng.normal(size=(2,10)),np.array([[1,0,0,.55,0,0,0,0,0,0],[0,-1,0,0,-.55,0,0,0,0,0]])];dirs=dirs/np.max(abs(dirs),axis=1)[:,None]*hx
    def profile(key,kind,nw):
        if kind=='sin':
            t=np.arange(STEPS)[:,None]*.1; f=rng.uniform(.6,4.5,(1,nw));p=rng.uniform(-np.pi,np.pi,(1,nw));q=rng.uniform(-np.pi,np.pi,(1,nw));profiles[key]=.65*np.sin(t*f+p)+.35*np.cos(t*1.6*f+q)
        else:profiles[key]=np.repeat(rng.choice([-1.,1.],size=(12,nw)),5,axis=0)
    def add(tid,co,rho,x,p):tasks.append(dict(id=tid,cohort=co,rho=rho,x0=x,profile=p))
    cs={n:model(n,.3) for n in TEMPLATES};nw=len(cs['RR'].ref.w)
    for i,d in enumerate(dirs):
        rd={n:r2.radial(c,d) for n,c in cs.items()};rr={n:j['radius'] for n,j in rd.items()};rad.append(dict(rho=.3,direction=d,radii=rr,witnesses={n:j['witness'] for n,j in rd.items()}));mn=min(rr.values());p=f'd{i}';profile(p,'sin' if i%2==0 else 'sign',nw)
        add(f'interior_{i}','interior',.3,.55*mn*d,p);add(f'boundary_{i}','boundary',.3,.98*mn*d,p)
        if abs(rr['RR']-rr['AUTHOR'])>=.02:
            p=f'sep{i}';profile(p,'sign' if i%2==0 else 'sin',nw);add(f'separation_{i}','separation',.3,.5*sum(rr.values())*d,p)
    for rho in (.5,.75):
        names=[n for n in TEMPLATES if r2.rp(n,rho).exists()];cc={n:model(n,rho) for n in names};nw=len(cc[names[0]].ref.w);d=rng.normal(size=10);d=d/np.max(abs(d))*hx;rd={n:r2.radial(c,d) for n,c in cc.items()};rr={n:j['radius'] for n,j in rd.items()};rad.append(dict(rho=rho,direction=d,radii=rr,witnesses={n:j['witness'] for n,j in rd.items()}));mn=min(rr.values())
        for j,kind in enumerate(('sin','sign')):
            p=f'h{rho}_{j}';profile(p,kind,nw);add(f'{rho}_origin_{j}',f'stress_{rho}',rho,np.zeros(10),p);add(f'{rho}_mixed_{j}',f'stress_{rho}',rho,.90*mn*d,p)
    old=read(ROOT/'r3_results/new_tasks.json');old2=read(ROOT/'source_records/new_tasks.json');
    assert all(not any(np.array_equal(v,w) for w in list(old['profiles'].values())+list(old2['profiles'].values())) for v in profiles.values())
    write(OUT/'radials.json',rad);write(OUT/'tasks.json',dict(tasks=tasks,profiles=profiles,protocol_sha=sha(OUT/'protocol.json')))
    print('FROZEN',len(tasks),'tasks',flush=True)

def episode(arg):
    name,policy,t,profile,phase=arg;rho=t['rho'];tid=t['id'];folder=OUT/phase/name/policy/tid;folder.mkdir(parents=True,exist_ok=False)
    row=dict(template=name,policy=policy,task=tid,cohort=t['cohort'],rho=rho,phase=phase,complete=False,steps=0,cost=None,rms=None)
    if not r2.rp(name,rho).exists():row['status']='REFERENCE_UNAVAILABLE';write(folder/'summary.json',row);return row
    try:
        c=model(name,rho);ref=c.ref;pc=Policy(c,policy);x=np.asarray(t['x0'],float);coords=np.asarray(profile); assert coords.shape==(STEPS,len(ref.w)) and np.max(abs(coords))<=1
        initial,att,st=c.initial(x);write(folder/'initial.json',att)
        if initial is None:row['status']=st;write(folder/'summary.json',row);return row
        np.savez_compressed(folder/'initial.npz',free=initial)
        xs=[x.copy()];us=[];ws=[];ps=[];records=[];resids=[];vals=[];gaps=[];fail=None
        for k,co in enumerate(coords):
            o=pc.solve(x);records.append(o.get('attempts',[]));
            if not o['accepted']:fail=o['status'];break
            u=o['u'];w=ref.D@(ref.w*co);xn=ref.A@x+ref.B@u+w;physical=max(peak(abs(xn)-ref.hx),peak(ref.input_normals@u-ref.hu),peak(ref.F@xn-o['next_offset']),o['numerical_residual'])
            if physical>TOL:fail='RESIDUAL';break
            us.append(u.copy());ws.append(w);ps.append(o['p']);xs.append(xn.copy());resids.append(physical);vals.append(values(c,x,o['p']));gaps.append(o['gap'] if o['gap'] is not None else np.nan);x=xn
        X=np.asarray(xs);U=np.asarray(us).reshape(-1,3);W=np.asarray(ws).reshape(-1,10);complete=len(U)==STEPS and fail is None
        cost=float(np.einsum('ti,ij,tj->',X[:-1],Q,X[:-1])+np.einsum('ti,ij,tj->',U,R,U)+X[-1]@P@X[-1]) if complete else None;rms=float(np.sqrt(np.mean(np.sum(X[:,:3]**2,axis=1)))) if complete else None
        np.savez_compressed(folder/'trajectory.npz',x=X,u=U,w=W,plan=np.asarray(ps).reshape(-1,c.variables),residuals=resids,vals=vals,gaps=gaps)
        write(folder/'attempts.json',records);row.update(complete=complete,steps=len(U),cost=cost,rms=rms,status='COMPLETE' if complete else fail,max_residual=max(resids,default=0.),max_identity=max((v[-1] for v in vals),default=0.),ref_sha=sha(r2.rp(name,rho)))
    except Exception as e:row.update(status='TECHNICAL_ERROR',error=repr(e),traceback=traceback.format_exc())
    write(folder/'summary.json',row);return row

def run(phase):
    d=read(OUT/'tasks.json') if phase=='new' else read(ROOT/'r3_results/new_tasks.json')
    args=[]
    # Regression uses predeclared subset, not selected on outcomes: first interior/boundary, first separation, all .75 (includes origins and mixed) and first .50.
    tasks=d['tasks'] if phase=='new' else [t for t in d['tasks'] if t['id'] in ('interior_0','boundary_0','separation_0','stress_0500000_origin_0') or t['rho']==.75]
    for t in tasks:
        for n in TEMPLATES:
            for p in POLICIES:args.append((n,p,t,d['profiles'][t['profile']],phase))
    print('RUN',phase,len(args),'records',flush=True)
    rows=[]
    with ProcessPoolExecutor(max_workers=4) as ex:
        jobs=[ex.submit(episode,a) for a in args]
        for f in as_completed(jobs):
            z=f.result();rows.append(z);print(phase,z['task'],z['template'],z['policy'],z['status'],z.get('cost'),flush=True);write(OUT/f'{phase}_rows.json',rows)
    print('DONE',phase,len(rows),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='test':
        c=model('RR',.75);x=np.zeros(10)
        for p in POLICIES:
            q=Policy(c,p);t=time.perf_counter();o=q.solve(x);print(p,o['accepted'],time.perf_counter()-t,o.get('gap'),o.get('attempts'))
    else:run(sys.argv[1])
