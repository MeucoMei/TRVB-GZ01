"""Independent arithmetic verification, plus numerical LP endpoint optimality checks."""
import os,sys,json
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','HIGHS_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
from itertools import product
from collections import Counter
import numpy as np
from scipy.optimize import linprog
import run_r3 as r
import run_r2 as rr
ROOT=r.ROOT;OUT=r.OUT;TOL=r.TOL;N=r.N;Q,R,P=r.Q,r.R,r.P;read,write,sha=r.read,r.write,r.sha
peak=lambda a:max(0.,float(np.max(a))) if np.size(a) else 0.
err=lambda a,b:float(np.max(abs(np.asarray(a)-np.asarray(b)))) if np.size(a) else 0.
sb=np.array([0,1,2,0,1,2,0,1,0,1]);fb=np.tile(np.repeat(np.arange(3),[4,4,2]),2);ib=np.tile(np.arange(3),2);bits=np.array(list(product((0,1),repeat=10)));gamma=.95
p=read(OUT/'protocol.json');assert p['runner_sha']==sha(ROOT/'run_r3.py') and p['audit_sha']==sha(__file__) and p['source_manifest_sha']==sha(ROOT/'frozen_input_manifest.json');manifest=read(ROOT/'frozen_input_manifest.json');assert all(sha(ROOT/f)==h for f,h in manifest.items());data=read(OUT/'new_tasks.json');assert data['protocol_sha']==sha(OUT/'protocol.json') and data['frozen_unix']>=p['frozen_unix'];old=read(ROOT/'source_records/new_tasks.json');old_profiles=list(old['profiles'].values())+list(r.g.MAN['profiles'].values());old_x=[t['x0'] for t in old['tasks']+r.g.MAN['tasks']];assert all(np.asarray(v).shape==(60,10) and np.max(abs(np.asarray(v)))<=1 and not any(np.array_equal(v,b) for b in old_profiles) for v in data['profiles'].values());assert all(not np.any(t['x0']) or not any(np.array_equal(t['x0'],b) for b in old_x) for t in data['tasks'])
certs=0;refs={};cache={}
for rho in (.3,.5,.75):
 for name in r.LABELS:
  f=rr.rp(name,rho)
  if not f.exists():continue
  orig=dict(np.load(ROOT/'inputs'/name/'product.npz'));d=dict(np.load(f));assert all(np.array_equal(d[k],orig[k]) for k in ('F','A','B','D','hx','hu'))
  for ax in 'XYZ':
   ref=r.g.Reference.load_npz(f.parent/(ax+'.npz'));c=r.g.certify_reference(ref,allow_repair=False);assert c['status']=='PASS';certs+=1
  V=np.linalg.solve(d['F'][:10],np.where(bits==0,d['y'][:10],-d['y'][10:]).T).T;U=d['vertex_inputs'];d.update(V=V,sv=np.max(np.c_[V,-V],axis=0),uv=np.max(np.c_[U,-U],axis=0),pv=np.max((V@d['A'].T+U@d['B'].T)@d['F'].T,axis=0),ds=np.abs(d['F']@d['D'])@d['w']);refs[name,rho]=d

def check(d,z,v,a):
 F,y,hx,hu,A,B,sv,uv,pv,ds=[d[k] for k in ('F','y','hx','hu','A','B','sv','uv','pv','ds')];off=z@F.T+a[:,:,fb]*y;after=np.concatenate([off[:,1:],(gamma*off[:,-1]+(1-gamma)*y)[:,None,:]],axis=1)
 res=max(peak(-a),peak(np.concatenate([z,-z],axis=2)+a[:,:,np.tile(sb,2)]*sv-np.tile(hx,2)),peak(np.concatenate([v,-v],axis=2)+a[:,:,ib]*uv-hu),peak((z@A.T+v@B.T)@F.T+a[:,:,fb]*pv+ds-after));return res,after
max_plan=max_phys=max_dyn=max_metric=max_endpoint=max_direct=max_initial=max_radial=0.;plans=steps=directs=endpoint_checks=initw=radw=0;newsteps=regsteps=0;fallback=primaryreject=0;max_fallback_res=0.;statuses=Counter();fallback_events=[]
for ph in ('regression','episodes'):
 if ph=='regression':
  rows=read(OUT/'regression.json')['rows'];hist=r.g.TASKS[0];tasks={t['id']:t for t in old['tasks']};tasks[hist['id']]=hist;profiles={**old['profiles'],**r.g.MAN['profiles']}
 else:
  rows=read(OUT/'all_episodes.json');tasks={t['id']:t for t in data['tasks']};profiles=data['profiles'];assert {(a['task_id'],a['template']) for a in rows}==set(product(tasks,r.LABELS));assert len(rows)==3*len(tasks)
 for row in rows:
  tid,name,rho=row['task_id'],row['template'],row['rho'];folder=OUT/ph/name/tid;t=tasks[tid];assert read(folder/'summary.json')==row
  if ph=='episodes':statuses[row['status']]+=1
  if row['status']=='CAPACITY_UPPER_BELOW_RHO':assert (name,rho) not in refs and read(ROOT/'inputs'/name/'capacity_certificate.json')['common_upper']<rho;continue
  if row['status']=='INITIAL_NUMERICALLY_INFEASIBLE':assert len(read(folder/'initial_attempts.json'))==2 and all(v['status']==2 for v in read(folder/'initial_attempts.json'));continue
  if row['status']=='INITIAL_FEASIBILITY_TECHNICAL_FAILURE':assert not row['complete'];continue
  assert row['status'] in ('COMPLETE','SOLVER_REJECTED','PHYSICAL_OR_SUCCESSOR_VIOLATION'),row
  assert row['reference_sha256']==sha(rr.rp(name,rho)) and row['trajectory_sha256']==sha(folder/'trajectory.npz') and row['attempts_sha256']==sha(folder/'solver_attempts.json');d=refs[name,rho];A,B,F,y,hx,hu,U,D,ww,V=[d[k] for k in ('A','B','F','y','hx','hu','vertex_inputs','D','w','V')];a=dict(np.load(folder/'trajectory.npz'));x,u,w,z,v,alpha=[a[k] for k in ('x','u','w','z','v','alpha')];n=len(u);assert n==row['steps'] and n<=60 and (n==60)==row['complete'];assert err(x[0],t['x0'])<1e-10
  free=np.load(folder/'initial_witness.npz')['free'];stage=np.r_[x[0],free[:3],np.zeros(3),free[3:]].reshape(1,N,16);pr,_=check(d,stage[:,:,:10],stage[:,:,10:13],stage[:,:,13:]);assert pr<=TOL;max_initial=max(max_initial,pr);initw+=1
  logs=read(folder/'solver_attempts.json');assert len(logs)==n+(row['status']=='SOLVER_REJECTED');fr=rej=0
  for j,log in enumerate(logs):
   ats=log['attempts'];assert 1<=len(ats)<=2 and ats[0]['method']=='highs';assert log['step']==j
   if len(ats)==2:assert not ats[0]['accepted'] and ats[1]['method']=='highs-ipm';rej+=1
   if j<n:
    last=ats[-1];assert last['accepted'] and last['status']==0 and last['residual']<=TOL and last['stationarity']<=r.DUAL_TOL and last['dual_sign_residual']<=r.DUAL_TOL and last['abs_primal_dual_gap']<=r.GAP_TOL*(1+abs(last['objective']));assert err(u[j],last['first_input'])<1e-10
    if len(ats)==2:assert log['status']=='FALLBACK_PROJECTED';fr+=1;max_fallback_res=max(max_fallback_res,last['residual']);fallback_events.append({'phase':ph,'template':name,'task_id':tid,'step':j,'attempts':ats})
   else:assert not ats[-1]['accepted']
  assert rej==row['primary_rejections'] and fr==row['fallback_successes'];primaryreject+=rej;fallback+=fr
  if not n:continue
  coords=np.asarray(profiles[t['profile']])[:n];assert err(w,(coords*ww)@D.T)<1e-10;dy=err(x[1:],x[:-1]@A.T+u@B.T+w);assert dy<1e-9;max_dyn=max(max_dyn,dy)
  pl,after=check(d,z,v,alpha);pl=max(pl,err(z[:,0],x[:-1]),err(v[:,0],u),peak(abs(alpha[:,0])));assert pl<=TOL,(tid,name,pl);assert err(after[:,0],a['next_offset'])<1e-9;max_plan=max(max_plan,pl);plans+=n
  phys=max(peak(abs(x)-hx),peak(u-hu[:3]),peak(-u-hu[3:]),peak(x[1:]@F.T-after[:,0]));assert phys<=TOL;max_phys=max(max_phys,phys)
  for j in sorted(set((0,n-1))):
   X=z[j,:,None,:]+alpha[j][:,sb][:,None,:]*V[None,:,:];C=v[j,:,None,:]+alpha[j][:,None,:]*U[None,:,:];dr=max(peak(abs(X)-hx),peak(C-hu[:3]),peak(-C-hu[3:]),peak((X@A.T+C@B.T)@F.T+d['ds']-after[j,:,None,:]));assert dr<=TOL;max_direct=max(max_direct,dr);directs+=1
  if row['complete']:
   J=float(np.einsum('ti,ij,tj->',x[:-1],Q,x[:-1])+np.einsum('ti,ij,tj->',u,R,u)+x[-1]@P@x[-1]);E=float(np.sqrt(np.mean(np.sum(x[:,:3]**2,axis=1))));me=max(abs(J-row['cost']),abs(E-row['rms']));assert me<1e-9;max_metric=max(max_metric,me)
  K=-np.linalg.solve(R+B.T@P@B,B.T@P@A);target=x[:-1]@K.T;clip=np.clip(target,-hu[3:],hu[:3]);jj=np.where(np.max(abs(u-clip),axis=1)>TOL)[0]
  if len(jj):
   if (name,rho) not in cache:cache[name,rho]=r.cfor(name,rho)
   c=cache[name,rho]
   for j in jj:
    b=(c.rhs-c.C@x[j])/c.gs
    for i in np.where(abs(u[j]-clip[j])>TOL)[0]:
     obj=np.zeros(c.variables);obj[i]=-1. if clip[j,i]>u[j,i] else 1.
     so=linprog(obj,A_ub=c.Gs,b_ub=b,bounds=[(None,None)]*c.variables,method='highs-ipm',options=r.OPT);assert so.success,so.message;de=abs(so.x[i]-u[j,i]);assert de<=TOL,(tid,name,j,i,de);max_endpoint=max(max_endpoint,de);endpoint_checks+=1
  steps+=n;newsteps+=n if ph=='episodes' else 0;regsteps+=n if ph=='regression' else 0
for a in read(OUT/'radial_preparation.json')['radials'].values():
 for name,v in a['values'].items():
  free=np.asarray(v['witness']);x=free[-1]*np.asarray(a['direction']);assert abs(free[-1]-v['radius'])<1e-12;stage=np.r_[x,free[:3],np.zeros(3),free[3:-1]].reshape(1,N,16);pr,_=check(refs[name,a['rho']],stage[:,:,:10],stage[:,:,10:13],stage[:,:,13:]);assert pr<=TOL;radw+=1;max_radial=max(max_radial,pr)
replays=read(OUT/'rejected_state_replay.json');assert len(replays)==2
for z in replays:
 assert z['accepted'] and z['status'] in ('PRIMARY_PROJECTED','FALLBACK_PROJECTED');x=np.array(z['state']);d=refs[z['template'],.75];plan=z['plan'];a=np.array(plan['alpha'])[None];v=np.array(plan['v'])[None];zz=np.array(plan['z'])[None];pr,after=check(d,zz,v,a);assert max(pr,err(zz[0,0],x),err(v[0,0],plan['u']),err(after[0,0],plan['next_offset']))<=TOL
s=read(OUT/'summary.json');rows=read(OUT/'all_episodes.json');idx={(a['task_id'],a['template']):a for a in rows};assert dict(statuses)==s['statuses'] and newsteps==s['steps'] and sum(a['complete'] for a in rows)==s['completed'];assert sum(a['primary_rejections'] for a in rows)==s['primary_rejections'];assert sum(a['fallback_successes'] for a in rows)==s['fallback_successes']
for co in ('interior','boundary','stress_0500000'):
 ids=[t['id'] for t in data['tasks'] if t['cohort']==co]
 for name in ('BA','RR'):
  aa=[idx[i,name] for i in ids];bb=[idx[i,'AUTHOR'] for i in ids];ok=all(v['complete'] for v in aa+bb)
  if ok:
   ratios={k:sum(a[k] for a in aa)/sum(b[k] for b in bb) for k in ('cost','rms')};worst=max(a[k]/b[k] for a,b in zip(aa,bb) for k in ('cost','rms'));assert s['protection'][co][name]['mean_ratios']==ratios;assert abs(s['protection'][co][name]['max_individual_ratio']-worst)<1e-12;ok=max(ratios.values())<=1.05+1e-10 and worst<=1.10+1e-10
  assert s['protection'][co][name]['passed']==ok
for name in ('BA','RR'):assert s['high075'][name]==all(a['complete'] for a in rows if a['template']==name and a['cohort']=='stress_0750000')
report=dict(status='PASS',decision='PASS_LOCAL_INDEPENDENT' if s['decision']=='PASS_LOCAL_PENDING_AUDIT' else s['decision'],scope='Independent arithmetic checks of physical plans/trajectories and finite numerical projection endpoint checks, not exact online optimality or hard realtime. R2 archive unchanged.',source_files=len(manifest),exact_reference_blocks=certs,all_saved_plans=plans,new_steps=newsteps,regression_steps=regsteps,full_vertex_first_last=directs,projection_endpoint_checks=endpoint_checks,initial_witnesses=initw,radial_witnesses=radw,primary_rejections_all_episodes=primaryreject,fallback_successes_all_episodes=fallback,max_fallback_residual=max_fallback_res,max_plan_residual=max_plan,max_direct_vertex_residual=max_direct,max_physical_residual=max_phys,max_dynamics_error=max_dyn,max_metric_error=max_metric,max_endpoint_error=max_endpoint,max_initial_witness_residual=max_initial,max_radial_witness_residual=max_radial,fallback_events=fallback_events)
write(OUT/'audit.json',report);print(json.dumps({k:v for k,v in report.items() if k!='fallback_events'},indent=2),flush=True)
