import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','HIGHS_THREADS'):os.environ[k]='1'
import sys,json,hashlib,platform,types,traceback
from pathlib import Path
import numpy as np, scipy,casadi as ca
from concurrent.futures import ProcessPoolExecutor,as_completed
S,AB,OUT=map(lambda x:Path(x).resolve(),sys.argv[1:4]);ROOT=S/'source/TRVB_P0_Research_Audit/input/CG01G_R3'
try:import clarabel
except ImportError:
 class DisabledWorkspace:
  def __init__(self,*a,**k):pass
  def solve(self,*a,**k):raise RuntimeError('disabled workspace')
  def update(self,*a,**k):raise RuntimeError('disabled workspace')
 sys.modules['clarabel']=types.SimpleNamespace(DefaultSettings=types.SimpleNamespace,DefaultSolver=DisabledWorkspace,NonnegativeConeT=lambda x:x)
sys.path.insert(0,str(ROOT));import rc_complete as rc
T=40;SEED=2026120401;TOL=rc.TOL;POLICIES=('PROJECTION','RC','ORIGINAL');PROFILES=('zero','switch')
def dump(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False,default=lambda a:a.tolist() if isinstance(a,np.ndarray) else a.item() if isinstance(a,np.generic) else str(a))+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def freeze():
 OUT.mkdir(exist_ok=False,parents=True);(OUT/'pairs').mkdir();(OUT/'episodes').mkdir();rows={r['task']:r for r in json.loads((AB/'rows.json').read_text())};old=json.loads((AB/'protocol.json').read_text());tasks=[];rng=np.random.default_rng(SEED)
 for t in old['tasks']:
  if t['fraction']!=.95:continue
  r=rows[t['id']];assert r['status']=='ACCEPTED';coh='material' if r['RC_proj_lower']>.001 else 'control';coords=np.repeat(rng.choice([-1.,1.],size=(T//5,10)),5,axis=0)*.8
  tasks.append(dict(id=t['id'],rho=t['rho'],x=t['x'],cohort=coh,source=t['cohort'],static_norm=r['RC_proj_norm'],static_lower=r['RC_proj_lower'],static_u={k:r[k] for k in ('uo','uc','up')},switch=coords))
 assert len(tasks)==18 and sum(t['cohort']=='material' for t in tasks)==12
 files=[ROOT/'rc_complete.py',ROOT/'run_g.py',ROOT/'run_r2.py',ROOT/'run_r3.py',ROOT/'vendor/CG01D/code/block_mpc.py',ROOT/'inputs/physical_weights.npz']+[ROOT/f'r2_results/references/{int(round(r*1e6)):07d}/RR/product.npz' for r in (.3,.5,.75)]
 for r in (.3,.5,.75):assert sha(ROOT/f'r2_results/references/{int(round(r*1e6)):07d}/RR/product.npz')==old['refs'][str(r)]
 dump(OUT/'protocol.json',dict(name='TRVB boundary fixed-controller follow-up',seed=SEED,T=T,dt=.1,policies=POLICIES,profiles=PROFILES,primary='12 material boundary states; all 6 subthreshold boundary states as controls; retain failures',disturbance='zero; 0.8 times design generator coordinates, five-step sign blocks per state; same w for every policy',intervention='RC first action then projection for material states; same w',score='realized quadratic cost with terminal P; horizons 1,10,20,40; no forecast score; distinguish g and disturbance cross term',material_effect_rel=.001,material_static_H=.001,physical_tolerance=TOL,gap_tolerance=rc.GAP_TOL,solver='archived rc.Policy: ProxQP then OSQP; projection HiGHS then HiGHS-IPM; no control change; no fallback action',gate='>=5% reduction in mean cost, <=5% mean RMS increase, <=10% individual deterioration, all pairs complete; descriptive only',environment=dict(python=sys.version,scipy=scipy.__version__,casadi=ca.__version__,numpy=np.__version__,platform=platform.platform()),hashes={str(p.relative_to(ROOT)):sha(p) for p in files},AB_hashes={k:sha(AB/k) for k in ('protocol.json','rows.json')},runner_sha=sha(Path(__file__))))
 dump(OUT/'tasks.json',tasks);print('FROZEN',len(tasks),flush=True);return tasks

def rollout(c,policies,t,profile,mode,first):
 ref=c.ref;x=np.array(t['x']);coords=np.zeros((T,10)) if profile=='zero' else np.array(t['switch']);xs=[x.copy()];us=[];ws=[];ps=[];res=[];attempts=[];failure=None
 for k,co in enumerate(coords):
  law='RC' if mode=='HYBRID' and k==0 else 'PROJECTION' if mode=='HYBRID' else mode
  o=first if k==0 else policies[law].solve(x);attempts.append(dict(law=law,accepted=o['accepted'],status=o['status'],attempts=o.get('attempts',[])))
  if not o['accepted']:failure=o['status'];break
  u=o['u'];w=ref.D@(ref.w*co);xn=ref.A@x+ref.B@u+w
  violation=max(0.,float(np.max(abs(xn)-ref.hx)),float(np.max(ref.input_normals@u-ref.hu)),float(np.max(ref.F@xn-o['next_offset'])),o['numerical_residual'])
  if violation>TOL:failure='PHYSICAL_OR_PLAN_VIOLATION';break
  us.append(u.copy());ws.append(w);ps.append(o['p']);xs.append(xn.copy());res.append(violation);x=xn
 X=np.asarray(xs);U=np.asarray(us).reshape(-1,3);W=np.asarray(ws).reshape(-1,10);P,Q,R=rc.P,rc.Q,rc.R;H=R+ref.B.T@P@ref.B;K=c.K;n=len(U)
 stage=np.einsum('ti,ij,tj->t',X[:-1],Q,X[:-1])+np.einsum('ti,ij,tj->t',U,R,U);V=np.einsum('ti,ij,tj->t',X,P,X);inc=stage+np.diff(V);err=U-X[:-1]@K.T;g=np.einsum('ti,ij,tj->t',err,H,err);qn=X[:-1]@ref.A.T+U@ref.B.T;cross=2*np.einsum('ti,ij,tj->t',W,P,qn)+np.einsum('ti,ij,tj->t',W,P,W);identity=inc-g-cross;complete=n==T and failure is None
 base=OUT/'episodes'/t['id']/profile/mode;base.mkdir(parents=True,exist_ok=False);np.savez_compressed(base/'trajectory.npz',x=X,u=U,w=W,plan=np.asarray(ps).reshape(-1,c.variables),residuals=res,stage=stage,V=V,increment=inc,g=g,cross=cross,identity_error=identity)
 dump(base/'attempts.json',attempts);scores={str(h):float(stage[:h].sum()+V[h]) for h in (1,10,20,40) if h<=n}
 row=dict(task=t['id'],rho=t['rho'],cohort=t['cohort'],source=t['source'],profile=profile,policy=mode,complete=complete,status='COMPLETE' if complete else failure,steps=n,cost=scores.get(str(T)),scores=scores,rms=float(np.sqrt(np.mean(np.sum(X[:,:3]**2,axis=1)))) if complete else None,max_residual=max(res,default=0.),max_identity_error=float(np.max(abs(identity))) if n else None,first_g=float(g[0]) if n else None,first_inc=float(inc[0]) if n else None,first_u=U[0] if n else None,first_action_error=float(np.sqrt((U[0]-np.array(t['static_u'][{'RC':'uc','PROJECTION':'up','ORIGINAL':'uo','HYBRID':'uc'}[mode]]))@H@(U[0]-np.array(t['static_u'][{'RC':'uc','PROJECTION':'up','ORIGINAL':'uo','HYBRID':'uc'}[mode]])))) if n else None)
 dump(base/'summary.json',row);return row

def job(t):
 c=rc.model('RR',t['rho']);p={k:rc.Policy(c,k) for k in POLICIES};x=np.asarray(t['x']);first={k:p[k].solve(x) for k in POLICIES};out=[]
 for profile in PROFILES:
  for k in POLICIES+(('HYBRID',) if t['cohort']=='material' else ()):
   try:r=rollout(c,p,t,profile,k,first['RC' if k=='HYBRID' else k]);out.append(r);print(t['id'],profile,k,r['status'],r['cost'],flush=True)
   except Exception as e:
    r=dict(task=t['id'],rho=t['rho'],cohort=t['cohort'],profile=profile,policy=k,complete=False,status='TECHNICAL_ERROR',steps=0,error=repr(e),traceback=traceback.format_exc());out.append(r);print(r,flush=True)
 dump(OUT/'pairs'/f"{t['id']}.json",out);return out
if __name__=='__main__':
 tasks=freeze()
 with ProcessPoolExecutor(max_workers=4) as ex:
  for f in as_completed([ex.submit(job,t) for t in tasks]):f.result()
 print('ALL DONE',flush=True)
