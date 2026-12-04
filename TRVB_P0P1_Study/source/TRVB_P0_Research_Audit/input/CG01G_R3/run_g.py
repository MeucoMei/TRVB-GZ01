"""Fixed-normal mechanism pilot. Reuses verified CG01F source and backend."""
import os,sys,json,hashlib,time,traceback
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','HIGHS_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from backend import install
install()
ROOT=Path(__file__).resolve().parent; I=ROOT/'inputs'; OUT=ROOT/'results'; SRC=ROOT/'vendor/CG01D/upstream/CG01C'
sys.path[:0]=[str(ROOT/'vendor/CG01D/code'),str(SRC)]
from block_mpc import BlockTubeMPC,BLOCKS,STATE_BLOCK,FACET_BLOCK,INPUT_BLOCK,positive_max
from closed_loop.tube_mpc import Reference,assemble_product
from audit.exact_physical import certify_reference
LABELS=('AUTHOR','BA','RR'); VARS=('ORIGINAL','WIDTH_MIN','WIDTH_MAX','FEEDBACK_PEAK','FEEDBACK_PROP','LQR_PROJECTION')
TOL=2e-6;N=20;GAMMA=.95;STEPS=60
read=lambda p:json.loads(Path(p).read_text()); sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist() if isinstance(x,np.ndarray) else str(x))+'\n')
W=dict(np.load(I/'physical_weights.npz',allow_pickle=False));Q,R,P=(W[k] for k in ('Q','R','P'))
MAN=read(I/'tasks.json');TASKS=[t for t in MAN['tasks'] if t['cohort']=='train' and t['rho']==.3 and (t['direction_index'],t['profile']) in ((0,'bounded_sinusoidal'),(1,'five_step_Rademacher'),(2,'bounded_sinusoidal'),(3,'five_step_Rademacher'))];assert len(TASKS)==4

def lp(c,A,b,bounds):
 A=sparse.csr_matrix(A);b=np.asarray(b);s=np.asarray(abs(A).max(axis=1).toarray()).ravel();s[s==0]=1.
 return linprog(c,A_ub=sparse.diags(1/s)@A,b_ub=b/s,bounds=bounds,method='highs',options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9})

def clone(r,y,u,name):return Reference(r.A,r.B,r.F,y,u,r.D,r.w,r.hx,r.hu,name,r.disturbance_scale)
def refstats(r):
 return {'halfwidths':r.y,'peak_input':float(np.max(abs(r.vertex_inputs))),'physical_halfwidth_ratios':r.state_support[:r.n]/r.hx,'sum_normalized_halfwidth':float(np.sum(r.state_support[:r.n]/r.hx)),'mean_prop_ratio':float(np.mean(r.propagation_support/r.y)),'mean_square_input':float(np.mean(r.vertex_inputs**2)),'min_invariance_slack':float(np.min(r.y-r.propagation_support-r.disturbance_support))}

def transform(r,var,p):
 p.mkdir(parents=True,exist_ok=False);n=r.n;v=r.nv;assert n==4 and r.nu==1 and np.array_equal(r.y[n:],r.y[:n]) and np.array_equal(r.vertex_inputs,-r.vertex_inputs[::-1]);r0=r.y[:n];u0=r.vertex_inputs[:,0];F=r.F;d=r.disturbance_support;inv=np.linalg.inv(F[:n]);sgn=1-2*r.bits;a=[];b=[]
 if var.startswith('WIDTH'):
  # Physical vertex maps linear in width ratios, unchanged vertex controls.
  V=np.einsum('ij,vj,j->vij',inv,sgn,r0);Y=np.vstack((np.diag(r0),np.diag(r0)))
  for j in range(v):
   a.extend(np.r_[V[j],-V[j]]);b.extend(np.tile(r.hx,2));a.extend(F@r.A@V[j]-Y);b.extend(-d-F@r.B[:,0]*u0[j])
  c=np.sum(abs(inv)*r0[None,:]/r.hx[:,None],axis=0);c=c if var=='WIDTH_MIN' else -c;bounds=[(.75,1.25)]*n
 else:
  # Fixed vertices, independent paired inputs, propagation support p, peak t.
  h=v//2;M=np.r_[np.eye(h),-np.eye(h)[::-1]];z=h+2*n+1
  def add(au,ip=None,it=0.,rhs=0.):
   row=np.zeros(z);row[:h]=au
   if ip is not None:row[h+ip]=-1.
   row[-1]=it;a.append(row);b.append(rhs)
  for j in range(v):
   add(M[j],it=-1.);add(-M[j],it=-1.)
   for i in range(2*n):add(float(F[i]@r.B[:,0])*M[j],ip=i,rhs=-float(F[i]@r.A@r.vertices[j]))
  c=np.zeros(z)
  if var=='FEEDBACK_PEAK':c[-1]=1/min(r.hu);c[h:h+2*n]=1e-6/(2*n*r.y);cap=min(r.hu)
  else:c[h:h+2*n]=1/(2*n*r.y);c[-1]=1e-6/min(r.hu);cap=min(min(r.hu),max(abs(u0)))
  bounds=[(None,None)]*h+[(0,float(k)) for k in r.y-d]+[(0,float(cap))]
 res=lp(c,a,b,bounds)
 if not res.success:
  rec={'status':'LP_UNAVAILABLE','message':res.message};write(p/'summary.json',rec);return None,rec
 if var.startswith('WIDTH'):yt=np.tile(r0*res.x,2);ut=r.vertex_inputs.copy();y=(r.y+yt)*.5;u=r.vertex_inputs.copy()
 else:yt=r.y.copy();ut=(M@res.x[:h])[:,None];y=r.y.copy();u=(r.vertex_inputs+ut)*.5
 # Interior 50% blend predeclared. No repair that changes held variable.
 ref=clone(r,y,u,r.reference_id+'__'+var);cert=certify_reference(ref,allow_repair=False);write(p/'certificate.json',cert);ref.save_npz(p/'reference.npz');np.savez_compressed(p/'lp_witness.npz',A=a,b=b,c=c,x=res.x,y_target=yt,u_target=ut)
 rec={'status':'AVAILABLE' if cert['status']=='PASS' else 'EXACT_REFERENCE_UNAVAILABLE','fixed_normals':np.array_equal(ref.F,r.F),'fixed_widths':np.array_equal(ref.y,r.y),'fixed_vertex_inputs':np.array_equal(ref.vertex_inputs,r.vertex_inputs),'relative_face_width_max_change':float(np.max(abs(ref.y/r.y-1))),'relative_vertex_input_l2_change':float(np.linalg.norm(ref.vertex_inputs-r.vertex_inputs)/np.linalg.norm(r.vertex_inputs)),'baseline':refstats(r),'intervention':refstats(ref),'lp_objective':float(res.fun)};write(p/'summary.json',rec);return (ref if cert['status']=='PASS' else None),rec

def build():
 OUT.mkdir(exist_ok=False);provenance=read(I/'provenance.json')
 for p,rec in provenance.items():assert sha(ROOT/p)==rec['sha256'],p
 protocol={'kind':'CG01G_FIXED_NORMAL_MECHANISM','time':time.time(),'templates':LABELS,'variants':VARS,'tasks':[t['id'] for t in TASKS],'primary': [t['id'] for t in TASKS[:2]],'historical_regression':[t['id'] for t in TASKS[2:]],'scope':'Four inherited .30 tasks; no new unseen data. Fixed F, A/B/W/X/U,N,Q,R,P,gamma. All interventions applied to all templates.','width':'X/Y, fixed raw vertex inputs; LP min/max sum physical normalized halfwidth with ratios [.75,1.25]; 50% blend with original; exact audit, no repair; Z unchanged.','feedback':'X/Y fixed widths, paired controls, LP min peak or min mean normalized propagation with peak no greater than original; 50% blend; exact audit; no repair. Z unchanged.','online':'Same F/y/U and feasible continuation set; compare original mean-vertex QP vs projection of physical LQR first command onto full feasible set via abs-distance LP. Since independent scalar input blocks, coordinatewise absolute projection also minimizes any diagonal positive quadratic distance. No clipping outside feasible continuation.','probe':'Use steps 0,10,20,30,40,50 of the same ORIGINAL AUTHOR trajectories; numerical min/max LPs per input and each original template. LP endpoints not exact-certified outer bounds.','activation':'Meaningful isolated change >=1% max relative halfwidth or input vector relative L2 in at least one horizontal block; unavailable not interpreted as no effect.','protection':'Report matched AUTHOR same-intervention mean cost and RMS <=1.05, every individual ratio <=1.10, all complete and feasible. Report own original effects and gap changes. No post-hoc threshold or task change.','backend':'F CasADi ProxQP adapter and SciPy HiGHS; exact Fraction reference checks; no hard-real-time conclusion','script_sha256':sha(__file__),'provenance_sha256':sha(I/'provenance.json')};write(OUT/'protocol.json',protocol)
 av={}
 for name in LABELS:
  src=[Reference.load_npz(I/name/(a+'.npz')) for a in 'XYZ'];old=Reference.load_npz(I/name/'product.npz');p=assemble_product(src,BLOCKS,reference_id=name+'_ORIGINAL')
  for k in ('A','B','F','y','vertex_inputs','D','w','hx','hu'):assert np.array_equal(getattr(p,k),getattr(old,k)),(name,k)
  for a,r in zip('XYZ',src):
   cert=certify_reference(r,allow_repair=False);assert cert['status']=='PASS';write(OUT/'references'/name/'ORIGINAL'/a/'certificate.json',cert)
  p.save_npz(OUT/'references'/name/'ORIGINAL'/'product.npz');av[name]={'ORIGINAL':{'status':'AVAILABLE'},'LQR_PROJECTION':{'status':'AVAILABLE'}}
  for var in VARS[1:-1]:
   refs=[];rec={}
   for a,r in zip('XY',src[:2]):
    rr,rec[a]=transform(r,var,OUT/'references'/name/var/a);refs.append(rr)
   rec['status']='AVAILABLE' if all(r is not None for r in refs) else 'REFERENCE_UNAVAILABLE';av[name][var]=rec
   if rec['status']=='AVAILABLE':
    prod=assemble_product(refs+[src[2]],BLOCKS,reference_id=name+'_'+var);assert prod.audit()['accepted']
    for k in ('A','B','F','D','w','hx','hu'):assert np.array_equal(getattr(prod,k),getattr(old,k)),(name,var,k)
    assert np.array_equal(prod.vertex_inputs,old.vertex_inputs) if var.startswith('WIDTH') else np.array_equal(prod.y,old.y)
    prod.save_npz(OUT/'references'/name/var/'product.npz')
 write(OUT/'availability.json',av);return av

class Projection(BlockTubeMPC):
 def __init__(self,ref):
  super().__init__(ref,N,Q,R,P,gamma=GAMMA,tolerance=TOL);H=R+ref.B.T@P@ref.B;self.K=-np.linalg.solve(H,ref.B.T@P@ref.A)
  groups=np.tile(np.r_[STATE_BLOCK,[0,1,2],[0,1,2]],N)[self.free];G=self.G.tocsr();G.eliminate_zeros()
  for j in range(G.shape[0]):assert len(set(groups[G.getrow(j).indices]))<=1
  M=sparse.hstack([self.G,sparse.csr_matrix((self.G.shape[0],3))],format='csr');A=np.zeros((6,self.variables+3))
  for i in range(3):A[2*i,i]=1;A[2*i+1,i]=-1;A[2*i:2*i+2,self.variables+i]=-1
  self.M=sparse.vstack([M,sparse.csr_matrix(A)],format='csr');self.obj=np.r_[np.zeros(self.variables),np.ones(3)];self.bounds=[(None,None)]*self.variables+[(0,None)]*3
 def solve(self,x,*,direct=False):
  tick=time.perf_counter();target=self.K@x;b=self.rhs-self.C@x;rhs=np.r_[b,np.column_stack([target,-target]).ravel()];sol=lp(self.obj,self.M,rhs,self.bounds)
  if not sol.success:return dict(accepted=False,status=str(sol.message),seconds=time.perf_counter()-tick,u=None)
  y=sol.x[:self.variables];f=np.zeros(N*self.k);f[self.fixed]=x;f[self.free]=y;stage=f.reshape(N,self.k);z=stage[:,:10];v=stage[:,10:13];a=stage[:,-3:];e,nxt=self.check_plan(x,z,v,a,direct=direct);e['lp_rows']=positive_max(self.G@y-b);e['epigraph']=positive_max(self.M@sol.x-rhs);res=max(e.values());ok=bool(res<=TOL)
  return dict(accepted=ok,status='LP_PROJECTED' if ok else 'LP_NUMERICAL_REJECTION',seconds=time.perf_counter()-tick,u=v[0].copy() if ok else None,z=z,v=v,alpha=a,next_offset=nxt,numerical_residual=res,projection_distance=float(np.linalg.norm(v[0]-target)))

def episode(arg):
 name,var,ti=arg;task=TASKS[ti];p=OUT/'episodes'/name/var/task['id'];p.mkdir(parents=True,exist_ok=False);rp=OUT/'references'/name/('ORIGINAL' if var=='LQR_PROJECTION' else var)/'product.npz';row={'template':name,'variant':var,'task_id':task['id'],'task_index':ti,'complete':False,'steps':0,'cost':None,'rms':None}
 if not rp.exists():row['status']='REFERENCE_UNAVAILABLE';write(p/'summary.json',row);return row
 try:
  m=Reference.load_npz(rp);c=Projection(m) if var=='LQR_PROJECTION' else BlockTubeMPC(m,N,Q,R,P,gamma=GAMMA,tolerance=TOL)
  x=np.asarray(task['x0'],float);noise=np.asarray(MAN['profiles'][task['profile']]);assert noise.shape==(60,len(m.w)) and np.max(abs(noise))<=1;xs=[x.copy()];us=[];ws=[];zs=[];vs=[];alphas=[];nexts=[];res=[];times=[];dist=[];statuses=[];maxphys=0.;failure=None
  for co in noise:
   o=c.solve(x);statuses.append(o['status']);times.append(o['seconds'])
   if not o['accepted']:failure='SOLVER_REJECTED';break
   u=o['u'];w=m.D@(m.w*co);xn=m.A@x+m.B@u+w;physical=max(positive_max(abs(xn)-m.hx),positive_max(m.input_normals@u-m.hu),positive_max(m.F@xn-o['next_offset']));maxphys=max(maxphys,physical)
   us.append(u.copy());ws.append(w);xs.append(xn.copy());zs.append(o['z']);vs.append(o['v']);alphas.append(o['alpha']);nexts.append(o['next_offset']);res.append(o['numerical_residual']);dist.append(o.get('projection_distance',0.));x=xn
   if physical>TOL:failure='PHYSICAL_OR_SUCCESSOR_VIOLATION';break
  n=len(us);complete=failure is None and n==STEPS;xs=np.asarray(xs);us=np.asarray(us).reshape(-1,3);ws=np.asarray(ws).reshape(-1,10);J=float(np.einsum('ti,ij,tj->',xs[:-1],Q,xs[:-1])+np.einsum('ti,ij,tj->',us,R,us)+xs[-1]@P@xs[-1]) if complete else None;E=float(np.sqrt(np.mean(np.sum(xs[:,:3]**2,axis=1)))) if complete else None
  np.savez_compressed(p/'trajectory.npz',x=xs,u=us,w=ws,z=np.asarray(zs).reshape(-1,N,10),v=np.asarray(vs).reshape(-1,N,3),alpha=np.asarray(alphas).reshape(-1,N,3),next_offset=np.asarray(nexts).reshape(-1,20),numerical_residual=res,seconds=times,solver_status=np.asarray(statuses),projection_distance=dist)
  row.update(status='COMPLETE' if complete else failure,complete=complete,steps=n,cost=J,rms=E,max_physical_residual=maxphys,max_numerical_residual=max(res,default=0.),max_projection_distance=max(dist,default=0.),reference_sha256=sha(rp),trajectory_sha256=sha(p/'trajectory.npz'))
 except Exception as e:row.update(status='TECHNICAL_ERROR',exception=repr(e),traceback=traceback.format_exc())
 write(p/'summary.json',row);return row

def batch(args):
 rows=[]
 with ProcessPoolExecutor(max_workers=4) as ex:
  for a,r in zip(args,ex.map(episode,args,chunksize=1)):
   rows.append(r);print(a,r['status'],r['cost'],r['rms'],flush=True)
 return rows

def probe(name):
 m=Reference.load_npz(OUT/'references'/name/'ORIGINAL'/'product.npz');c=BlockTubeMPC(m,N,Q,R,P,gamma=GAMMA,tolerance=TOL);K=-np.linalg.solve(R+m.B.T@P@m.B,m.B.T@P@m.A);rows=[];wits=[]
 for t in TASKS:
  d=np.load(OUT/'episodes'/'AUTHOR'/'ORIGINAL'/t['id']/'trajectory.npz',allow_pickle=False)
  for k in (0,10,20,30,40,50):
   x=d['x'][k];b=c.rhs-c.C@x;lo=[];hi=[];wit=[];failed=[]
   for i in range(3):
    for s in (1,-1):
     obj=np.zeros(c.variables);obj[i]=s;sol=lp(obj,c.G,b,[(None,None)]*c.variables)
     if not sol.success or positive_max(c.G@sol.x-b)>TOL:failed.append({'axis':i,'sign':s,'status':str(sol.message)});continue
     (lo if s==1 else hi).append(float(sol.x[i]));wit.append(sol.x)
   target=K@x;r={'template':name,'task_id':t['id'],'step':k,'x':x,'target':target,'failed':failed}
   if not failed:
    lo=np.asarray(lo);hi=np.asarray(hi);assert np.all(lo<=hi+TOL);proj=np.minimum(np.maximum(target,lo),hi);r.update(lower=lo,upper=hi,interval_width=hi-lo,target_distance=float(np.linalg.norm(target-proj)),target_in_interval=bool(np.max(abs(target-proj))<=TOL),witness_index=len(wits));wits.append(np.asarray(wit))
   rows.append(r)
 p=OUT/'authority'/name;p.mkdir(parents=True);write(p/'probes.json',rows);np.savez_compressed(p/'witnesses.npz',witnesses=np.asarray(wits));return rows

def aggregate(rows,probes):
 from collections import defaultdict
 groups=defaultdict(list)
 for r in rows:groups[r['template'],r['variant']].append(r)
 a={}
 for (name,var),rs in groups.items():
  ok=len(rs)==4 and all(r['complete'] for r in rs);a[name+'__'+var]={'complete':sum(r['complete'] for r in rs),'planned':len(rs),'cost':float(np.mean([r['cost'] for r in rs])) if ok else None,'rms':float(np.mean([r['rms'] for r in rs])) if ok else None,'max_physical_residual':max(r.get('max_physical_residual',0.) for r in rs),'max_projection_distance':max(r.get('max_projection_distance',0.) for r in rs)}
 for name in LABELS:
  for var in VARS:
   z=a[name+'__'+var];b=a[name+'__ORIGINAL'];h=a['AUTHOR__'+var];orig=a['AUTHOR__ORIGINAL']
   if z['complete']==b['complete']==h['complete']==4:
    z['vs_own_original_pct']={k:100*(z[k]/b[k]-1) for k in ('cost','rms')};z['vs_matched_author_pct']={k:100*(z[k]/h[k]-1) for k in ('cost','rms')};rr=sorted(groups[name,var],key=lambda x:x['task_index']);ar=sorted(groups['AUTHOR',var],key=lambda x:x['task_index']);z['max_task_ratio']=max(r[k]/s[k] for r,s in zip(rr,ar) for k in ('cost','rms'));z['matched_protection']=bool(max(z['vs_matched_author_pct'].values())<=5.0000001 and z['max_task_ratio']<=1.10000001);z['matched_gap_change_pp']={k:100*(b[k]/orig[k]-z[k]/h[k]) for k in ('cost','rms')}
 pa={}
 for name,pp in zip(LABELS,probes):
  good=[p for p in pp if not p['failed']];pa[name]={'complete_probes':len(good),'planned_probes':len(pp),'target_in_interval':sum(p['target_in_interval'] for p in good),'max_target_distance':max((p['target_distance'] for p in good),default=None),'mean_width_by_axis':np.mean([p['interval_width'] for p in good],axis=0).tolist() if good else None}
 out={'scope':'Fixed-normal pilot, four historical .30 tasks; not independent generalization or realtime proof','planned_episodes':len(rows),'completed_episodes':sum(r['complete'] for r in rows),'statuses':{s:sum(r['status']==s for r in rows) for s in sorted(set(r['status'] for r in rows))},'applied_steps':sum(r['steps'] for r in rows),'groups':a,'authority':pa,'capacity_intervals':{n:{k:read(I/n/'capacity_certificate.json')[k] for k in ('common_lower','common_upper')} for n in LABELS}};write(OUT/'summary.json',out);write(OUT/'all_episodes.json',rows);print(json.dumps(out,indent=2),flush=True)

if __name__=='__main__':
 av=build();print('BUILD',[(n,v,av[n][v]['status']) for n in LABELS for v in VARS],flush=True)
 base=batch(list(product(LABELS,['ORIGINAL'],range(4))));replay=[]
 for r in base:
  old={q['task_id']:q for q in read(I/r['template']/'F_sentinels.json')['episode_rows']}
  if r['task_id'] in old:
   s=old[r['task_id']];err=max(abs(r['cost']/s['actual_quadratic_cost']-1),abs(r['rms']/s['position_rms']-1)) if r['complete'] and s['completed'] else 1e9;replay.append({'template':r['template'],'task_id':r['task_id'],'relative_error':err,'pass':err<1e-6})
 ok=len(replay)==6 and all(r['pass'] for r in replay) and all(r['complete'] for r in base);write(OUT/'preflight.json',{'pass':ok,'F_sentinel_replay':replay,'baseline_complete':sum(r['complete'] for r in base)})
 if not ok:print('PREFLIGHT FAILED',flush=True);sys.exit(2)
 print('PREFLIGHT PASS',flush=True)
 rows=base+batch(list(product(LABELS,VARS[1:],range(4))))
 with ProcessPoolExecutor(max_workers=3) as ex:probes=list(ex.map(probe,LABELS))
 aggregate(rows,probes)
