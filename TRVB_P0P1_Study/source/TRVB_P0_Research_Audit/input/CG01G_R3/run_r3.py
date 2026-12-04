"""CG01G-R3: unchanged projection LP with fixed HiGHS IPM fallback.
Original R2 results untouched. No template fitting. Only projection policy tested.
"""
import os,sys,time,json,traceback,hashlib,platform
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','HIGHS_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import numpy as np
import scipy
from scipy import sparse
from scipy.optimize import linprog
import run_r2 as rr
import run_g as g
ROOT=Path(__file__).resolve().parent; OUT=ROOT/'r3_results'; SRC=ROOT/'source_records'; N=rr.N; TOL=rr.TOL; STEPS=60; Q,R,P=g.Q,g.R,g.P
LABELS=rr.LABELS; SEED=2026120311; METHODS=('highs','highs-ipm'); OPT={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9}; DUAL_TOL=1e-7; GAP_TOL=1e-7
read,write,sha=g.read,g.write,g.sha
peak=g.positive_max
class FallbackProjection(g.Projection):
 def __init__(self,ref):
  super().__init__(ref); M=self.M.tocsr();self.ss=np.asarray(abs(M).max(axis=1).toarray()).ravel();self.ss[self.ss==0]=1.;self.Ms=(sparse.diags(1/self.ss)@M).tocsr()
  G=self.G.tocsr();self.gs=np.asarray(abs(G).max(axis=1).toarray()).ravel();self.gs[self.gs==0]=1.;self.Gs=(sparse.diags(1/self.gs)@G).tocsr()
 def decode(self,x,y):
  f=np.zeros(N*self.k);f[self.fixed]=x;f[self.free]=y;stage=f.reshape(N,self.k);return stage[:,:10],stage[:,10:13],stage[:,-3:]
 def initial(self,x):
  b=self.rhs-self.C@x;attempts=[]
  for method in METHODS:
   sol=linprog(np.zeros(self.variables),A_ub=self.Gs,b_ub=b/self.gs,bounds=[(None,None)]*self.variables,method=method,options=OPT)
   rec={'method':method,'status':int(sol.status),'message':str(sol.message),'accepted':False}
   if sol.success and np.isfinite(sol.x).all():
    z,v,a=self.decode(x,sol.x);e,_=self.check_plan(x,z,v,a);res=max(max(e.values()),peak(self.G@sol.x-b));rec['residual']=res;rec['accepted']=bool(res<=TOL)
   attempts.append(rec)
   if rec['accepted']:return sol.x,attempts,'FEASIBLE'
  return None,attempts,'INITIAL_NUMERICALLY_INFEASIBLE' if all(a['status']==2 for a in attempts) else 'INITIAL_FEASIBILITY_TECHNICAL_FAILURE'
 def solve(self,x,*,direct=False):
  tick=time.perf_counter();target=self.K@x;b=self.rhs-self.C@x;rhs=np.r_[b,np.column_stack([target,-target]).ravel()];bs=rhs/self.ss;attempts=[]
  for method in METHODS:
   t=time.perf_counter();sol=linprog(self.obj,A_ub=self.Ms,b_ub=bs,bounds=self.bounds,method=method,options=OPT)
   rec={'method':method,'status':int(sol.status),'message':str(sol.message),'seconds':time.perf_counter()-t,'accepted':False}
   if sol.success and np.isfinite(sol.x).all():
    y=sol.x[:self.variables];z,v,a=self.decode(x,y);e,nxt=self.check_plan(x,z,v,a,direct=direct);e['lp_rows']=peak(self.G@y-b);e['epigraph']=max(peak(self.M@sol.x-rhs),peak(-sol.x[-3:]));res=max(e.values())
    dual=np.asarray(sol.ineqlin.marginals);lo=np.asarray(sol.lower.marginals);up=np.asarray(sol.upper.marginals);stat=float(np.max(abs(self.obj-self.Ms.T@dual-lo-up)));sign=max(peak(dual),peak(-lo[-3:]),float(np.max(abs(lo[:-3]))),float(np.max(abs(up))));fun=float(self.obj@sol.x);gap=abs(fun-float(bs@dual));rec.update(residual=res,stationarity=stat,dual_sign_residual=sign,objective=fun,abs_primal_dual_gap=gap,first_input=v[0].tolist())
    ok=bool(np.isfinite([res,stat,sign,gap,fun]).all() and res<=TOL and stat<=DUAL_TOL and sign<=DUAL_TOL and gap<=GAP_TOL*(1+abs(fun)))
    rec['accepted']=ok
   attempts.append(rec)
   if rec['accepted']:return dict(accepted=True,status='PRIMARY_PROJECTED' if len(attempts)==1 else 'FALLBACK_PROJECTED',seconds=time.perf_counter()-tick,u=v[0].copy(),z=z,v=v,alpha=a,next_offset=nxt,numerical_residual=res,projection_distance=float(np.linalg.norm(v[0]-target)),attempts=attempts)
  return dict(accepted=False,status='PROJECTION_CHAIN_REJECTED',seconds=time.perf_counter()-tick,attempts=attempts,u=None)
def cfor(name,rho):return FallbackProjection(rr.model(name,rho))
def freeze():
 protocol={'name':'CG01G-R3','scope':'Projection policy only; ORIGINAL QP excluded. Frozen R2 product references, weights, horizon, constraints, objective and LQR target unchanged. Old reject-state and complete-episode regression separate from new tasks. No reference fitting.','seed':SEED,'N':N,'steps':STEPS,'gamma':g.GAMMA,'physical_tolerance':TOL,'dual_sign_stationarity_tolerance':DUAL_TOL,'relative_primal_dual_gap_tolerance':GAP_TOL,'lp_options':OPT,'solver_chain':METHODS,'trigger':'Only after primary status/finite-value/physical-plan/epigraph/dual checks reject. Same row-scaled LP, objective, bounds and tolerance. No changed u, backup law, or constraint relaxation. Both reject -> stop episode.','initial_feasibility':'Both methods must report infeasible to label numerical initial infeasibility; accepted witness independently checked at physical tolerance.','cohorts':'4 normal random rays and 2 reversed braking rays (velocity ratios .35/.55), normalized using X; .55 and .98 times minimum of three numerical radial optima at .30. All separation directions with gap >=.02 included, no favorable selection. .50/.75 origin plus .80 min-radius fresh mixed initial state each with two bounded profiles. 1.0 availability only.','gates':{'regression':'3 historical G projection runs relative cost/RMS <=1e-6 and both BA R2 rejected states plus both full failed episodes accepted/completed.','capacity':'BA/RR >=1.10 AUTHOR certified upper.','protection':'Mean cost and RMS <=1.05 and individual <=1.10 separately for all common interior, boundary, .50 tasks; all matched tasks complete/valid.','high':'All BA and RR projected .75 tasks complete/valid.','separation':'Report numerical initial-state and completion differences, not a gate or exact domain inclusion.','overall':'PASS_LOCAL if all gates and independent audit pass; technical errors/incomplete required tasks -> INCONCLUSIVE; verified physical or performance violation -> FAIL. No full Wcal or hard realtime claim.'},'source_manifest_sha':sha(ROOT/'frozen_input_manifest.json'),'runner_sha':sha(__file__),'audit_sha':sha(ROOT/'audit_r3.py'),'environment':{'python':sys.version,'scipy':scipy.__version__,'numpy':np.__version__,'platform':platform.platform(),'workers':4,'cpu_count':len(os.sched_getaffinity(0))},'frozen_unix':time.time()}
 write(OUT/'protocol.json',protocol)
 rng=np.random.default_rng(SEED);hx=rr.model('AUTHOR',.3).hx;dirs=np.r_[rng.normal(size=(4,10)),np.array([[-1,0,0,-.35,0,0,0,0,0,0],[0,1,0,0,.55,0,0,0,0,0]])];dirs=dirs/np.max(abs(dirs),axis=1)[:,None]*hx
 tasks=[];profiles={};rad={};sep=[];cs={n:cfor(n,.3) for n in LABELS}
 def profile(key,kind):
  if kind=='sin':
   t=np.arange(STEPS)[:,None]*.1;f=rng.uniform(.5,4.,(1,10));p=rng.uniform(-np.pi,np.pi,(1,10));q=rng.uniform(-np.pi,np.pi,(1,10));profiles[key]=.7*np.sin(t*f+p)+.3*np.cos(t*1.7*f+q)
  else:profiles[key]=np.repeat(rng.choice([-1.,1.],size=(12,10)),5,axis=0)
 def add(tid,co,rho,x,p,**kw):tasks.append(dict(id=tid,cohort=co,rho=rho,x0=x,profile=p,**kw))
 for i,d in enumerate(dirs):
  a={n:rr.radial(c,d) for n,c in cs.items()};rad[f'03_{i}']={'direction':d,'rho':.3,'values':a};r={n:v['radius'] for n,v in a.items()};mn=min(r.values());p=f'r3_03_{i}';profile(p,'sin' if i%2==0 else 'sign')
  for co,f in [('interior',.55),('boundary',.98)]:add(f'{co}_{i}',co,.3,f*mn*d,p,radii=r,relative_radius=f)
  n=max(('BA','RR'),key=lambda k:abs(r[k]-r['AUTHOR']));gap=abs(r[n]-r['AUTHOR']);s={'ray':i,'radii':r,'candidate':n,'gap':gap,'created':gap>=.02};sep.append(s)
  if s['created']:
   p=f'r3_sep_{i}';profile(p,'sign' if i%2==0 else 'sin');v=.5*(r[n]+r['AUTHOR']);add(f'separation_{i}','separation',.3,v*d,p,radii=r,initial_radius=v,expected_available=[k for k,a in r.items() if v<=a])
 for rho in (.5,.75,1.):
  key=rr.KEYS[rho];names=[n for n in LABELS if rr.rp(n,rho).exists()]
  for j,kind in enumerate(('sin','sign')):
   p=f'r3_{key}_{j}';profile(p,kind);add(f'stress_{key}_origin_{j}',f'stress_{key}',rho,np.zeros(10),p)
  if rho!=1.:
   d=rng.normal(size=10);d=d/np.max(abs(d))*hx;a={n:rr.radial(cfor(n,rho),d) for n in names};rad[f'stress_{key}']={'direction':d,'rho':rho,'values':a};r={n:v['radius'] for n,v in a.items()};mn=min(r.values())
   for j in range(2):add(f'stress_{key}_mixed_{j}',f'stress_{key}',rho,.8*mn*d,f'r3_{key}_{j}',radii=r,relative_radius=.8)
 old=read(SRC/'new_tasks.json');oldp=list(old['profiles'].values())+list(g.MAN['profiles'].values());oldx=[t['x0'] for t in old['tasks']+g.MAN['tasks']]
 for p in profiles.values():assert np.max(abs(p))<=1 and not any(np.array_equal(p,b) for b in oldp)
 for t in tasks:
  x=t['x0'];assert not np.any(x) or not any(np.array_equal(x,b) for b in oldx)
 write(OUT/'radial_preparation.json',{'radials':rad,'separations':sep});write(OUT/'new_tasks.json',{'seed':SEED,'tasks':tasks,'profiles':profiles,'protocol_sha':sha(OUT/'protocol.json'),'frozen_unix':time.time()});return read(OUT/'new_tasks.json')
def episode(arg):
 name,t,profile,phase=arg;tid=t['id'];rho=t['rho'];folder=OUT/phase/name/tid;folder.mkdir(parents=True,exist_ok=False);row=dict(template=name,task_id=tid,cohort=t['cohort'],rho=rho,complete=False,steps=0,cost=None,rms=None,primary_rejections=0,fallback_successes=0)
 if not rr.rp(name,rho).exists():row['status']=read(ROOT/'r2_results/availability.json')[rr.KEYS[rho]][name]['status'];write(folder/'summary.json',row);return row
 try:
  c=cfor(name,rho);ref=c.ref;x=np.asarray(t['x0'],float);coords=np.asarray(profile);assert coords.shape==(STEPS,len(ref.w)) and np.max(abs(coords))<=1
  witness,attempts,status=c.initial(x);write(folder/'initial_attempts.json',attempts)
  if witness is None:row.update(status=status);write(folder/'summary.json',row);return row
  np.savez_compressed(folder/'initial_witness.npz',free=witness);xs=[x.copy()];us=[];ws=[];zs=[];vs=[];alph=[];nxt=[];records=[];times=[];res=[];phys=0.;failure=None
  for i,co in enumerate(coords):
   o=c.solve(x);records.append({'step':i,'status':o['status'],'attempts':o['attempts']});times.append(o['seconds'])
   row['primary_rejections']+=len(o['attempts'])>1;row['fallback_successes']+=o['status']=='FALLBACK_PROJECTED'
   if not o['accepted']:failure='SOLVER_REJECTED';break
   u=o['u'];w=ref.D@(ref.w*co);xn=ref.A@x+ref.B@u+w;ph=max(peak(abs(xn)-ref.hx),peak(ref.input_normals@u-ref.hu),peak(ref.F@xn-o['next_offset']));phys=max(phys,ph);us.append(u);ws.append(w);xs.append(xn);zs.append(o['z']);vs.append(o['v']);alph.append(o['alpha']);nxt.append(o['next_offset']);res.append(o['numerical_residual']);x=xn
   if ph>TOL:failure='PHYSICAL_OR_SUCCESSOR_VIOLATION';break
  k=len(us);complete=failure is None and k==STEPS;xs=np.asarray(xs);us=np.asarray(us).reshape(-1,3);ws=np.asarray(ws).reshape(-1,10);J=float(np.einsum('ti,ij,tj->',xs[:-1],Q,xs[:-1])+np.einsum('ti,ij,tj->',us,R,us)+xs[-1]@P@xs[-1]) if complete else None;E=float(np.sqrt(np.mean(np.sum(xs[:,:3]**2,axis=1)))) if complete else None
  write(folder/'solver_attempts.json',records);np.savez_compressed(folder/'trajectory.npz',x=xs,u=us,w=ws,z=np.asarray(zs).reshape(-1,N,10),v=np.asarray(vs).reshape(-1,N,3),alpha=np.asarray(alph).reshape(-1,N,3),next_offset=np.asarray(nxt).reshape(-1,20),numerical_residual=res,seconds=times)
  row.update(status='COMPLETE' if complete else failure,complete=complete,steps=k,cost=J,rms=E,max_physical_residual=phys,max_numerical_residual=max(res,default=0.),reference_sha256=sha(rr.rp(name,rho)),trajectory_sha256=sha(folder/'trajectory.npz'),attempts_sha256=sha(folder/'solver_attempts.json'))
 except Exception as e:row.update(status='TECHNICAL_ERROR',exception=repr(e),traceback=traceback.format_exc())
 write(folder/'summary.json',row);return row
def batch(args):
 rows=[]
 with ProcessPoolExecutor(max_workers=4) as pool:
  for r in pool.map(episode,args,chunksize=1):rows.append(r);print('EPISODE',r['task_id'],r['template'],r['status'],r['steps'],r['primary_rejections'],r['fallback_successes'],flush=True)
 return rows
def main():
 assert not OUT.exists();manifest=read(ROOT/'frozen_input_manifest.json');assert all(sha(ROOT/f)==h for f,h in manifest.items());OUT.mkdir();new=freeze();print('FROZEN',len(new['tasks']),sha(OUT/'new_tasks.json'),flush=True)
 # Exact recertification before any trajectory, not re-fitting.
 certs=[]
 for rho in (.3,.5,.75):
  for n in LABELS:
   if not rr.rp(n,rho).exists():continue
   for ax in 'XYZ':
    p=rr.rp(n,rho).parent/(ax+'.npz');ref=g.Reference.load_npz(p);r=g.certify_reference(ref,allow_repair=False);assert r['status']=='PASS';certs.append({'rho':rho,'template':n,'axis':ax,'certificate':r})
 write(OUT/'reference_recertification.json',certs)
 old=read(SRC/'new_tasks.json');tidx={t['id']:t for t in old['tasks']};diagn=read(SRC/'rejection_diagnostics.json');replays=[];args=[]
 for a in diagn['records']:
  if a['method']!='LQR_PROJECTION':continue
  tid=a['task_id'];t=tidx[tid];x=np.load(SRC/tid/'trajectory.npz')['x'][-1];c=cfor(a['template'],t['rho']);o=c.solve(x,direct=True);replays.append({'template':a['template'],'task_id':tid,'step':a['step'],'state':x,'accepted':o['accepted'],'status':o['status'],'attempts':o['attempts'],'plan':{k:o[k] for k in ('z','v','alpha','next_offset','u') if k in o}});args.append((a['template'],t,old['profiles'][t['profile']],'regression'))
 write(OUT/'rejected_state_replay.json',replays);print('REJECT REPLAY',[(r['task_id'],r['accepted'],r['status']) for r in replays],flush=True)
 hist=g.TASKS[0].copy();hist['cohort']='historical_preflight';args.extend((n,hist,g.MAN['profiles'][hist['profile']],'regression') for n in LABELS)
 regression=batch(args);oldrows={r['template']:r for r in read(SRC/'preflight.json')['rows'] if r['method']=='LQR_PROJECTION'};err=[]
 for r in regression:
  if r['cohort']!='historical_preflight':continue
  b=oldrows[r['template']];v=max(abs(r[k]/b[k]-1) for k in ('cost','rms')) if r['complete'] else 1e9;err.append(dict(template=r['template'],relative_error=v,passed=v<=1e-6))
 ok=all(r['accepted'] for r in replays) and all(r['complete'] for r in regression) and all(r['passed'] for r in err);write(OUT/'regression.json',dict(pass_gate=ok,rows=regression,baseline_errors=err));print('REGRESSION',ok,flush=True)
 if not ok:write(OUT/'summary.json',{'decision':'INCONCLUSIVE_REGRESSION','regression_pass':False});return 2
 rows=batch([(n,t,new['profiles'][t['profile']],'episodes') for t in new['tasks'] for n in LABELS]);write(OUT/'all_episodes.json',rows)
 idx={(r['task_id'],r['template']):r for r in rows};gates={};hi={};caps={n:read(ROOT/'inputs'/n/'capacity_certificate.json') for n in LABELS};cap={n:float(caps[n]['common_lower']/caps['AUTHOR']['common_upper']-1) for n in ('BA','RR')}
 for co in ('interior','boundary','stress_0500000'):
  ids=[t['id'] for t in new['tasks'] if t['cohort']==co];gates[co]={}
  for n in ('BA','RR'):
   a=[idx[i,n] for i in ids];b=[idx[i,'AUTHOR'] for i in ids];ok=all(r['complete'] for r in a+b)
   if ok:
    v={k:sum(r[k] for r in a)/sum(r[k] for r in b) for k in ('cost','rms')};worst=max(r[k]/s[k] for r,s in zip(a,b) for k in ('cost','rms'));gates[co][n]=dict(mean_ratios=v,max_individual_ratio=worst,passed=max(v.values())<=1.05+1e-10 and worst<=1.10+1e-10)
   else:gates[co][n]=dict(passed=False,reason='INCOMPLETE_MATCHED_TASKS')
 for n in ('BA','RR'):hi[n]=all(r['complete'] for r in rows if r['cohort']=='stress_0750000' and r['template']==n)
 required=[r for r in rows if r['cohort'] in ('interior','boundary','stress_0500000','stress_0750000') and not(r['rho']==.75 and r['template']=='AUTHOR')];incomplete=[r for r in required if not r['complete']];physical=any(r['status']=='PHYSICAL_OR_SUCCESSOR_VIOLATION' for r in rows);technical=any(r['status'] in ('TECHNICAL_ERROR','TECHNICAL_REFERENCE_UNAVAILABLE','INITIAL_FEASIBILITY_TECHNICAL_FAILURE','SOLVER_REJECTED') for r in rows);passed=all(v['passed'] for a in gates.values() for v in a.values()) and all(v>=.1 for v in cap.values()) and all(hi.values());decision='FAIL' if physical else 'INCONCLUSIVE' if incomplete or technical else 'PASS_LOCAL_PENDING_AUDIT' if passed else 'FAIL'
 sep=[dict(task_id=t['id'],radii=t['radii'],expected_available=t['expected_available'],statuses={n:idx[t['id'],n]['status'] for n in LABELS}) for t in new['tasks'] if t['cohort']=='separation'];s=dict(decision=decision,regression_pass=True,planned=len(rows),completed=sum(r['complete'] for r in rows),statuses=dict(Counter(r['status'] for r in rows)),steps=sum(r['steps'] for r in rows),primary_rejections=sum(r['primary_rejections'] for r in rows),fallback_successes=sum(r['fallback_successes'] for r in rows),capacity_gain_lower=cap,protection=gates,high075=hi,separation=sep,required_incomplete=incomplete);write(OUT/'summary.json',s);print('SUMMARY',json.dumps(s),flush=True);return 0
if __name__=='__main__':sys.exit(main())
