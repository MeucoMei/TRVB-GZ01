"""Frozen template and first-action policy confirmation. No fitting or design search."""
import os,sys,time,json,hashlib,platform,traceback
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','HIGHS_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import numpy as np
from scipy import sparse
from scipy.optimize import linear_sum_assignment
import run_g as g
from run_g import Reference,BlockTubeMPC,Projection,certify_reference,assemble_product,BLOCKS,Q,R,P,N,GAMMA,TOL,positive_max,lp,write,read,sha
ROOT=Path(__file__).resolve().parent; OUT=ROOT/'r2_results'; I=ROOT/'inputs'; LABELS=('AUTHOR','BA','RR'); METHODS=('ORIGINAL','LQR_PROJECTION'); SEED=2026120307; STEPS=60
KEYS={.3:'0300000',.5:'0500000',.75:'0750000',1.:'1000000'}
def rp(n,rho):return OUT/'references'/KEYS[rho]/n/'product.npz'
def model(n,rho):return Reference.load_npz(rp(n,rho))
def controller(n,rho,m):
 r=model(n,rho);return Projection(r) if m=='LQR_PROJECTION' else BlockTubeMPC(r,N,Q,R,P,gamma=GAMMA,tolerance=TOL)
def protocol():
 return {'name':'CG01G-R2','scope':'Frozen original G references at rho=.30; archived C high-rho references reindexed and audited with literal G normals. No fitting/search. Same G projection and original QP. Finite linear-model tasks, not flight/hard realtime.','seed':SEED,'steps':STEPS,'N':N,'gamma':GAMMA,'tolerance':TOL,'methods':METHODS,'labels':LABELS,'common':'6 rays: 4 normal draws in normalized coordinates and 2 outward braking rays. Initial radii .55 and .98 times smallest numerical feasible radius of 3 templates at .30. Alternating fresh disturbance profiles.','separation':'On same rays, if absolute AUTHOR vs most distant candidate radius difference >=.02, test their midpoint; record all other rays. Include losses as well as gains. Radius and exclusion numerical, not exact.','pressure':'rho=.50,.75: origin and .80 times minimum radius of all available templates on a fresh mixed ray, each with two profiles. rho=1: two origin profiles, availability only if capacity upper <1.','profiles':'PCG64 seed. Random-phase two-term sine/cosine weights .7/.3, or random signs held 5 steps; coefficients in [-1,1]; common physical disturbances per task.','preflight':'Replay first historical G task for all six configurations; relative cost and RMS error <=1e-6.','gates':{'capacity':'BA and RR inherited capacity lower >=1.10*AUTHOR upper.','common':'Separately for interior, boundary and .50: every matched projected task complete/valid; both mean ratios <=1.05 and each individual ratio <=1.10 vs projected AUTHOR. No deletion of failures.','high':'.75: all four tasks complete/valid for BA and RR projected; no AUTHOR comparison if capacity upper below .75. .1 full scale is not required for local PASS; report absence at 1.0.','boundary_access':'Descriptive numerical radius and task completion; record lost tasks; no inference of exact domain inclusion.','overall':'PASS_LOCAL_INDEPENDENT iff preflight, capacity, all three common cohorts, high .75 and audit pass. Technical blockers -> INCONCLUSIVE; performance/physical failure -> FAIL. Not full disturbance-scale qualification.'},'runner_sha':sha(__file__),'source_manifest_sha':sha(ROOT/'input_manifest.json'),'G_runner_sha':sha(ROOT/'run_g.py'),'environment':{'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'backend':'Inherited G CasADi ProxQP/HiGHS; no timing comparison','workers':4},'frozen_unix':time.time()}
def reindex(old,base):
 n=base.n; f=base.F[:n]; h=old.F[:n]; fn=f/np.linalg.norm(f,axis=1)[:,None];hn=h/np.linalg.norm(h,axis=1)[:,None]; ii,j=linear_sum_assignment(-abs(fn@hn.T));assert np.array_equal(ii,np.arange(n));s=np.sign(np.sum(f*h[j],axis=1)).astype(int);err=float(np.max(abs(f-s[:,None]*h[j])));assert err<=1e-14
 for k in ('A','B','D','hx','hu'):assert np.array_equal(getattr(old,k),getattr(base,k)),k
 y=np.r_[old.y[j+np.where(s==1,0,n)],old.y[j+np.where(s==1,n,0)]];mapping=[]
 for bits in base.bits:
  ob=np.zeros(n,dtype=int);ob[j]=np.where(s==1,bits,1-bits);mapping.append(int(ob@2**np.arange(n-1,-1,-1)))
 r=Reference(old.A,old.B,base.F,y,old.vertex_inputs[np.asarray(mapping)],old.D,old.w,old.hx,old.hu,base.reference_id+'__rho_'+str(old.disturbance_scale),old.disturbance_scale)
 assert np.max(abs(r.vertices-old.vertices[mapping]))<1e-12
 return r,{'permutation':j,'signs':s,'normal_roundoff_max':err,'exact_G_F_used':True,'vertex_mapping':mapping}
def build_refs():
 av={};caps={n:read(I/n/'capacity_certificate.json') for n in LABELS}
 for rho,key in KEYS.items():
  av[key]={}
  for n in LABELS:
   d=OUT/'references'/key/n;d.mkdir(parents=True,exist_ok=False);base=[Reference.load_npz(I/n/(ax+'.npz')) for ax in 'XYZ'];cap=caps[n]
   if cap['common_upper']<rho:
    rec={'status':'CAPACITY_UPPER_BELOW_RHO','rho':rho,'capacity_upper':cap['common_upper']}
   else:
    refs=[];rs=[]
    for ax,b in zip('XYZ',base):
     if rho==.3:r=b;info={'exact_original':True}
     else:
      p=ROOT/'high_archive'/key/n/(ax+'.npz')
      if not p.exists():rs.append({'axis':ax,'status':'ARCHIVED_REFERENCE_MISSING'});continue
      r,info=reindex(Reference.load_npz(p),b);info['archive_sha']=sha(p)
     c=certify_reference(r,allow_repair=False);r.save_npz(d/(ax+'.npz'));write(d/(ax+'_certificate.json'),c);rs.append({'axis':ax,'status':c['status'],**info});refs.append(r)
    ok=len(refs)==3 and all(a['status']=='PASS' for a in rs)
    if ok:
     p=assemble_product(refs,BLOCKS,reference_id=n+'__rho_'+key);old=Reference.load_npz(I/n/'product.npz')
     for k in ('A','B','F','D','hx','hu'):assert np.array_equal(getattr(p,k),getattr(old,k)),(n,rho,k)
     if rho==.3:
      for k in ('y','w','vertex_inputs'):assert np.array_equal(getattr(p,k),getattr(old,k)),(n,k)
     assert p.audit()['accepted'];p.save_npz(rp(n,rho))
    rec={'status':'AVAILABLE' if ok else 'TECHNICAL_REFERENCE_UNAVAILABLE','rho':rho,'blocks':rs}
   write(d/'availability.json',rec);av[key][n]=rec
  available=[model(n,rho) for n in LABELS if rp(n,rho).exists()]
  for p in available[1:]:assert np.array_equal(p.w,available[0].w),(rho,'disturbance mismatch')
 write(OUT/'availability.json',av);return av
def radial(c,d):
 G=sparse.hstack([c.G,sparse.csr_matrix((c.C@d)[:,None])],format='csr');sol=lp(np.r_[np.zeros(c.variables),-1.],G,c.rhs,[(None,None)]*c.variables+[(0,1.)]);assert sol.success,sol.message
 res=positive_max(G@sol.x-c.rhs);assert res<=TOL
 return {'radius':float(sol.x[-1]),'residual':res,'witness':sol.x}
def prepare():
 rng=np.random.default_rng(SEED);hx=model('AUTHOR',.3).hx;ds=np.r_[rng.normal(size=(4,10)),np.array([[1,0,0,.4,0,0,0,0,0,0],[0,-1,0,0,-.4,0,0,0,0,0]])];ds=ds/np.max(abs(ds),axis=1)[:,None]*hx
 profiles={};tasks=[];radials={};seps=[]
 def prof(k,s):
  if s=='sin':
   t=np.arange(STEPS)[:,None]*.1;f=rng.uniform(.5,4.,(1,10));p=rng.uniform(-np.pi,np.pi,(1,10));q=rng.uniform(-np.pi,np.pi,(1,10));profiles[k]=.7*np.sin(t*f+p)+.3*np.cos(t*1.7*f+q)
  else:profiles[k]=np.repeat(rng.choice([-1.,1.],size=(12,10)),5,axis=0)
 def add(tid,c,rho,x,p,**kw):tasks.append({'id':tid,'cohort':c,'rho':rho,'x0':x,'profile':p,**kw})
 cs={n:controller(n,.3,'LQR_PROJECTION') for n in LABELS}
 for i,d in enumerate(ds):
  rad={n:radial(c,d) for n,c in cs.items()};radials['03_'+str(i)]=rad;v={n:a['radius'] for n,a in rad.items()};mn=min(v.values());p='new03_'+str(i);prof(p,'sin' if i%2==0 else 'sign')
  add('interior_'+str(i),'interior',.3,.55*mn*d,p,ray_index=i,radii=v,relative_radius=.55);add('boundary_'+str(i),'boundary',.3,.98*mn*d,p,ray_index=i,radii=v,relative_radius=.98)
  n=max(('BA','RR'),key=lambda n:abs(v[n]-v['AUTHOR']));gap=abs(v[n]-v['AUTHOR']);z={'ray':i,'radii':v,'most_distant_candidate':n,'gap':gap}
  if gap>=.02:
   p='sep_'+str(i);prof(p,'sign' if i%2==0 else 'sin');r=.5*(v[n]+v['AUTHOR']);add('separation_'+str(i),'separation',.3,r*d,p,ray_index=i,radii=v,initial_radius=r,expected_available=[k for k,a in v.items() if r<=a]);z['status']='TASK_CREATED'
  else:z['status']='NO_SEPARATION_GE_0.02'
  seps.append(z)
 for rho in (.5,.75,1.):
  key=KEYS[rho];avail=[n for n in LABELS if rp(n,rho).exists()];pks=[]
  for j,s in enumerate(('sin','sign')):
   p='new_'+key+'_'+str(j);prof(p,s);pks.append(p);add('stress_'+key+'_origin_'+str(j),'stress_'+key,rho,np.zeros(10),p)
  if rho!=1.:
   d=rng.normal(size=10);d=d/np.max(abs(d))*hx;rad={n:radial(controller(n,rho,'LQR_PROJECTION'),d) for n in avail};assert rad;radials['stress_'+key]=rad;mn=min(a['radius'] for a in rad.values())
   for j,p in enumerate(pks):add('stress_'+key+'_mixed_'+str(j),'stress_'+key,rho,.8*mn*d,p,radii={n:a['radius'] for n,a in rad.items()},relative_radius=.8)
 write(OUT/'radial_preparation.json',{'rays':ds,'radii':radials,'separations':seps});write(OUT/'new_tasks.json',{'kind':'FROZEN_NEW_LINEAR_TASKS','seed':SEED,'tasks':tasks,'profiles':profiles,'frozen_unix':time.time(),'protocol_sha':sha(OUT/'protocol.json'),'availability_sha':sha(OUT/'availability.json')});return tasks
def episode(arg):
 n,m,t,profile,phase=arg;tid=t['id'];rho=t['rho'];p=OUT/phase/n/m/tid;p.mkdir(parents=True,exist_ok=False);row={'template':n,'method':m,'task_id':tid,'rho':rho,'cohort':t['cohort'],'complete':False,'steps':0,'cost':None,'rms':None,'initial_feasible':None};refp=rp(n,rho)
 if not refp.exists():row['status']=read(OUT/'availability.json')[KEYS[rho]][n]['status'];write(p/'summary.json',row);return row
 try:
  ref=model(n,rho);c=controller(n,rho,m);x=np.asarray(t['x0'],float);coords=np.asarray(profile);assert coords.shape==(STEPS,len(ref.w)) and np.max(abs(coords))<=1.;xs=[x.copy()];us=[];ws=[];zs=[];vs=[];alphas=[];nexts=[];times=[];res=[];dist=[];statuses=[];maxphys=0.;failure=None
  feas=lp(np.zeros(c.variables),c.G,c.rhs-c.C@x,[(None,None)]*c.variables);row['initial_feasibility_lp_status']=int(feas.status)
  if not feas.success:row.update(status='INITIAL_NUMERICALLY_INFEASIBLE' if feas.status==2 else 'INITIAL_FEASIBILITY_TECHNICAL_FAILURE',initial_feasible=False,initial_lp_message=feas.message);write(p/'summary.json',row);return row
  row['initial_feasible']=True;np.savez_compressed(p/'initial_witness.npz',free=feas.x)
  for co in coords:
   o=c.solve(x);statuses.append(o['status']);times.append(o['seconds'])
   if not o['accepted']:failure='SOLVER_REJECTED';break
   u=o['u'];w=ref.D@(ref.w*co);xn=ref.A@x+ref.B@u+w;physical=max(positive_max(abs(xn)-ref.hx),positive_max(ref.input_normals@u-ref.hu),positive_max(ref.F@xn-o['next_offset']));maxphys=max(maxphys,physical)
   us.append(u.copy());ws.append(w);xs.append(xn.copy());zs.append(o['z']);vs.append(o['v']);alphas.append(o['alpha']);nexts.append(o['next_offset']);res.append(o['numerical_residual']);dist.append(o.get('projection_distance',0.));x=xn
   if physical>TOL:failure='PHYSICAL_OR_SUCCESSOR_VIOLATION';break
  k=len(us);complete=failure is None and k==STEPS;xs=np.asarray(xs);us=np.asarray(us).reshape(-1,3);ws=np.asarray(ws).reshape(-1,10);J=float(np.einsum('ti,ij,tj->',xs[:-1],Q,xs[:-1])+np.einsum('ti,ij,tj->',us,R,us)+xs[-1]@P@xs[-1]) if complete else None;E=float(np.sqrt(np.mean(np.sum(xs[:,:3]**2,axis=1)))) if complete else None
  np.savez_compressed(p/'trajectory.npz',x=xs,u=us,w=ws,z=np.asarray(zs).reshape(-1,N,10),v=np.asarray(vs).reshape(-1,N,3),alpha=np.asarray(alphas).reshape(-1,N,3),next_offset=np.asarray(nexts).reshape(-1,20),numerical_residual=res,seconds=times,solver_status=np.asarray(statuses),projection_distance=dist)
  row.update(status='COMPLETE' if complete else failure,complete=complete,steps=k,cost=J,rms=E,max_physical_residual=maxphys,max_numerical_residual=max(res,default=0.),max_projection_distance=max(dist,default=0.),reference_sha256=sha(refp),trajectory_sha256=sha(p/'trajectory.npz'))
 except Exception as e:row.update(status='TECHNICAL_ERROR',exception=repr(e),traceback=traceback.format_exc())
 write(p/'summary.json',row);return row
def batch(tasks,profiles,phase):
 args=[(n,m,t,profiles[t['profile']],phase) for t in tasks for n in LABELS for m in METHODS];rows=[]
 with ProcessPoolExecutor(max_workers=4) as ex:
  for r in ex.map(episode,args,chunksize=1):rows.append(r);print(phase,r['task_id'],r['template'],r['method'],r['status'],r['cost'],r['rms'],flush=True)
 return rows
def summarize(rows,tasks):
 idx={(r['task_id'],r['template'],r['method']):r for r in rows};assert len(idx)==len(rows)==len(tasks)*6;groups={};caps={n:{k:read(I/n/'capacity_certificate.json')[k] for k in ('common_lower','common_upper')} for n in LABELS};protect={}
 for co in sorted(set(t['cohort'] for t in tasks)):
  ids=[t['id'] for t in tasks if t['cohort']==co];groups[co]={}
  for n in LABELS:
   for m in METHODS:
    a=[idx[i,n,m] for i in ids];ok=all(r['complete'] for r in a);groups[co][n+'__'+m]={'planned':len(a),'complete':sum(r['complete'] for r in a),'statuses':dict(Counter(r['status'] for r in a)),'mean_cost':float(np.mean([r['cost'] for r in a])) if ok else None,'mean_rms':float(np.mean([r['rms'] for r in a])) if ok else None}
  if co in ('interior','boundary','stress_0500000'):
   protect[co]={}
   for n in ('BA','RR'):
    a=[idx[i,n,'LQR_PROJECTION'] for i in ids];b=[idx[i,'AUTHOR','LQR_PROJECTION'] for i in ids];ok=all(r['complete'] for r in a+b)
    if ok:
     ratios={k:float(sum(r[k] for r in a)/sum(r[k] for r in b)) for k in ('cost','rms')};worst=max(r[k]/s[k] for r,s in zip(a,b) for k in ('cost','rms'));z={'mean_ratios':ratios,'max_individual_ratio':worst,'pass':bool(max(ratios.values())<=1.05+1e-10 and worst<=1.10+1e-10)}
    else:z={'pass':False,'reason':'INCOMPLETE_MATCHED_TASKS','statuses':dict(Counter(r['status'] for r in a+b))}
    protect[co][n]=z
 sep=[{'task_id':t['id'],'radii':t['radii'],'expected_available':t['expected_available'],'statuses':{n+'__'+m:idx[t['id'],n,m]['status'] for n in LABELS for m in METHODS}} for t in tasks if t['cohort']=='separation'];capgate={n:{'gain_lower_pct':100*(caps[n]['common_lower']/caps['AUTHOR']['common_upper']-1),'pass':caps[n]['common_lower']>=1.1*caps['AUTHOR']['common_upper']} for n in ('BA','RR')};hi={n:all(r['complete'] for r in rows if r['cohort']=='stress_0750000' and r['template']==n and r['method']=='LQR_PROJECTION') for n in ('BA','RR')}
 s={'scope':'New fixed linear-model tasks; no timing qualification/full-W robustness','planned':len(rows),'complete':sum(r['complete'] for r in rows),'applied_steps':sum(r['steps'] for r in rows),'statuses':dict(Counter(r['status'] for r in rows)),'groups':groups,'protection':protect,'capacity_intervals':caps,'capacity_gate':capgate,'high075_gate':hi,'separation':sep,'scientific_gate_before_audit':all(z['pass'] for q in protect.values() for z in q.values()) and all(v['pass'] for v in capgate.values()) and all(hi.values())};write(OUT/'summary.json',s);return s
def main():
 for f,h in read(ROOT/'input_manifest.json').items():assert sha(ROOT/f)==h,f
 assert not OUT.exists();OUT.mkdir();write(OUT/'protocol.json',protocol());av=build_refs();print('AVAILABILITY',[(k,n,a['status']) for k,p in av.items() for n,a in p.items()],flush=True);tasks=prepare();print('FROZEN',len(tasks),sha(OUT/'new_tasks.json'),flush=True)
 hist=g.TASKS[0].copy();hist['cohort']='historical_preflight';pre=batch([hist],g.MAN['profiles'],'preflight');old={(r['template'],r['variant']):r for r in read(ROOT/'upstream_G/all_episodes.json') if r['task_id']==hist['id']};err=[]
 for r in pre:
  b=old[r['template'],r['method']];e=max(abs(r[k]/b[k]-1) for k in ('cost','rms')) if r['complete'] and b['complete'] else 1e9;err.append({'template':r['template'],'method':r['method'],'relative_error':e,'pass':e<=1e-6})
 ok=all(e['pass'] for e in err);write(OUT/'preflight.json',{'pass':ok,'rows':pre,'comparisons':err});print('PREFLIGHT',ok,flush=True)
 if not ok:sys.exit(2)
 d=read(OUT/'new_tasks.json');rows=batch(d['tasks'],d['profiles'],'episodes');write(OUT/'all_episodes.json',rows);print('SUMMARY',json.dumps(summarize(rows,d['tasks'])),flush=True)
if __name__=='__main__':main()
