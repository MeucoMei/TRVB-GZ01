"""Common finite-horizon homothetic Tube MPC for CG01C closed-loop validation.

This module does not optimize templates or choose experimental cases. Every
method must supply a certified reference for the SAME operating disturbance
D[-w,w], state/input bounds, horizon, physical Q/R/P, and terminal gamma.

The terminal continuation supplies a recursive-feasibility argument under the
linear model and exact arithmetic. The mean-vertex physical quadratic cost and
DARE terminal P DO NOT by themselves prove asymptotic or Lyapunov stability.
Runtime residual checks below are numerical checks, not exact certificates.
"""
from __future__ import annotations
import os
for _name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_name]='1'
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy import sparse
from scipy.linalg import solve_discrete_are
import clarabel


def positive_max(x):
    a=np.asarray(x)
    return float(max(0.,np.max(a))) if a.size else 0.


@dataclass
class Reference:
    """Fixed paired-normal parallelotope and vertex controls.

    F=[L;-L] with nonsingular square L. Vertex inputs follow bits in
    itertools.product((0,1),repeat=n): bit 0 selects the positive face and
    bit 1 the negative face. The first vertex selects every positive face.
    hu concatenates positive and negative input magnitudes. D,w describe the
    operating disturbance directly, never a method-specific fraction of lambda.
    """
    A: np.ndarray
    B: np.ndarray
    F: np.ndarray
    y: np.ndarray
    vertex_inputs: np.ndarray
    D: np.ndarray
    w: np.ndarray
    hx: np.ndarray
    hu: np.ndarray
    reference_id: str='unspecified'
    disturbance_scale: float | None=None

    def __post_init__(self):
        for name in ('A','B','F','y','vertex_inputs','D','w','hx','hu'):
            setattr(self,name,np.asarray(getattr(self,name),dtype=float).copy())
        self.n=self.A.shape[0];self.nu=self.B.shape[1];self.nf=2*self.n
        self.y=self.y.ravel();self.hx=self.hx.ravel();self.hu=self.hu.ravel();self.w=self.w.ravel()
        self.nv=2**self.n
        assert self.A.shape==(self.n,self.n)
        assert self.B.shape==(self.n,self.nu)
        assert self.F.shape==(self.nf,self.n) and np.array_equal(self.F[self.n:],-self.F[:self.n])
        assert self.y.shape==(self.nf,) and self.hx.shape==(self.n,)
        assert self.hu.shape==(2*self.nu,) and self.D.shape==(self.n,len(self.w))
        assert self.vertex_inputs.shape==(self.nv,self.nu)
        assert np.min(self.w)>0 and np.min(self.hx)>0 and np.min(self.hu)>0
        assert all(np.isfinite(getattr(self,k)).all() for k in ('A','B','F','y','vertex_inputs','D','w','hx','hu'))
        self.bits=np.asarray(list(product((0,1),repeat=self.n)),dtype=int)
        coordinates=np.where(self.bits==0,self.y[:self.n],-self.y[self.n:])
        self.vertices=np.linalg.solve(self.F[:self.n],coordinates.T).T
        self.state_normals=np.vstack((np.eye(self.n),-np.eye(self.n)))
        self.input_normals=np.vstack((np.eye(self.nu),-np.eye(self.nu)))
        self.disturbance_support=np.abs(self.F@self.D)@self.w
        self.state_support=np.max(self.vertices@self.state_normals.T,axis=0)
        self.input_support=np.max(self.vertex_inputs@self.input_normals.T,axis=0)
        self.propagation_support=np.max((self.vertices@self.A.T+self.vertex_inputs@self.B.T)@self.F.T,axis=0)

    def audit(self,tolerance=1e-7,require_origin=True):
        geometry_error=float(np.max(np.abs(np.max(self.vertices@self.F.T,axis=0)-self.y)))
        errors={
          'facet_vertex_consistency':geometry_error,
          'configuration':positive_max(self.vertices@self.F.T-self.y),
          'state':positive_max(np.abs(self.vertices)-self.hx),
          'input':positive_max(self.vertex_inputs@self.input_normals.T-self.hu),
          'invariance':positive_max(self.propagation_support+self.disturbance_support-self.y)}
        widths=self.y[:self.n]+self.y[self.n:]
        origin=bool(np.min(self.y)>0.)
        return dict(accepted=max(errors.values())<=tolerance and bool(np.min(widths)>0.) and (origin or not require_origin),
                    tolerance=tolerance,errors=errors,full_dimension=bool(np.min(widths)>0.),
                    origin_strictly_inside=origin,reference_id=self.reference_id,
                    statement='Numerical offline check; exact reference certificate must be archived separately.')

    def save_npz(self,path):
        data={k:getattr(self,k) for k in ('A','B','F','y','vertex_inputs','D','w','hx','hu')}
        data['reference_id']=np.array(self.reference_id)
        if self.disturbance_scale is not None:data['disturbance_scale']=np.array(self.disturbance_scale)
        np.savez_compressed(path,**data)

    @classmethod
    def load_npz(cls,path):
        with np.load(path,allow_pickle=False) as z:
            values={k:z[k] for k in ('A','B','F','y','vertex_inputs','D','w','hx','hu')}
            if 'reference_id' in z:values['reference_id']=str(z['reference_id'].item())
            if 'disturbance_scale' in z:values['disturbance_scale']=float(z['disturbance_scale'])
        return cls(**values)


def assemble_product(blocks,indices,reference_id='product'):
    """Assemble 4+4+2 references into original 10D physical coordinate order.

    This exposes ONE shared online scale alpha for the complete product tube.
    Running three controllers separately would use three independent scales and
    is a different parameterization, which must be shared across all methods.
    All blocks must describe rows of the same generator matrix and width vector.
    """
    indices=[np.asarray(ids,dtype=int) for ids in indices]
    n=sum(b.n for b in blocks);nu=sum(b.nu for b in blocks)
    assert sorted(j for ids in indices for j in ids)==list(range(n))
    assert all(np.array_equal(b.w,blocks[0].w) for b in blocks)
    assert all(b.disturbance_scale==blocks[0].disturbance_scale for b in blocks)
    A=np.zeros((n,n));B=np.zeros((n,nu));D=np.zeros((n,len(blocks[0].w)))
    hx=np.empty(n);L=np.zeros((n,n));ys=[];yn=[];hp=[];hn=[]
    rows=0;cols=0
    for b,ids in zip(blocks,indices):
        assert len(ids)==b.n
        A[np.ix_(ids,ids)]=b.A;B[np.ix_(ids,range(cols,cols+b.nu))]=b.B
        D[ids]=b.D;hx[ids]=b.hx;L[np.ix_(range(rows,rows+b.n),ids)]=b.F[:b.n]
        ys.extend(b.y[:b.n]);yn.extend(b.y[b.n:]);hp.extend(b.hu[:b.nu]);hn.extend(b.hu[b.nu:])
        rows+=b.n;cols+=b.nu
    u=[];expected=[]
    for vertex_indices in product(*(range(b.nv) for b in blocks)):
        u.append(np.concatenate([b.vertex_inputs[i] for b,i in zip(blocks,vertex_indices)]))
        point=np.empty(n)
        for b,i,ids in zip(blocks,vertex_indices,indices):point[ids]=b.vertices[i]
        expected.append(point)
    result=Reference(A,B,np.vstack((L,-L)),np.r_[ys,yn],np.array(u),D,blocks[0].w,hx,np.r_[hp,hn],reference_id,blocks[0].disturbance_scale)
    assert np.max(np.abs(result.vertices-np.array(expected)))<1e-8
    return result


def physical_weights(reference,position_indices=(0,1,2)):
    """Original benchmark physical weights, independent of template normals."""
    scale=reference.hx.copy();scale[list(position_indices)]=1.
    Q=np.diag(1/scale**2)
    R=np.diag(1/np.minimum(reference.hu[:reference.nu],reference.hu[reference.nu:])**2)
    P=solve_discrete_are(reference.A,reference.B,Q,R)
    return Q,R,P


class HomotheticTubeMPC:
    def __init__(self,reference,N,Q,R,P,gamma=.95,tolerance=2e-7):
        self.ref=reference;self.N=int(N);self.gamma=float(gamma);self.tolerance=float(tolerance)
        # The shifted-plan argument retains a successor section before applying
        # terminal continuation. N=1 with singleton reset is a different case.
        assert self.N>=2 and 0<self.gamma<1
        self.Q=np.asarray(Q,float);self.R=np.asarray(R,float);self.P=np.asarray(P,float)
        m=reference;n=m.n;nu=m.nu;k=n+nu+1
        assert self.Q.shape==self.P.shape==(n,n) and self.R.shape==(nu,nu)
        for a in (self.Q,self.R,self.P):
            assert np.max(abs(a-a.T))<1e-8 and np.min(np.linalg.eigvalsh(a))>0
        self.reference_audit=m.audit(tolerance=min(tolerance,1e-7),require_origin=True)
        if not self.reference_audit['accepted']:
            raise ValueError('DESIGN_UNAVAILABLE: reference fails operating-W RCI or origin condition: '+str(self.reference_audit))
        self.k=k;self._build()

    def _build(self):
        m=self.ref;n=m.n;nu=m.nu;k=self.k;N=self.N;gamma=self.gamma
        rows=[];rhs=[];labels=[]
        FA=m.F@m.A;FB=m.F@m.B
        for t in range(N):
            s=t*k
            for i,f in enumerate(m.state_normals):
                r=np.zeros(N*k);r[s:s+n]=f;r[s+k-1]=m.state_support[i]
                rows.append(r);rhs.append(m.hx[i%n]);labels.append(('state',t,i))
            for i,f in enumerate(m.input_normals):
                r=np.zeros(N*k);r[s+n:s+n+nu]=f;r[s+k-1]=m.input_support[i]
                rows.append(r);rhs.append(m.hu[i]);labels.append(('input',t,i))
            r=np.zeros(N*k);r[s+k-1]=-1;rows.append(r);rhs.append(0.);labels.append(('scale_nonnegative',t,0))
            for i in range(m.nf):
                r=np.zeros(N*k);r[s:s+n]=FA[i];r[s+n:s+n+nu]=FB[i];r[s+k-1]=m.propagation_support[i]
                bound=-m.disturbance_support[i]
                if t<N-1:
                    r[s+k:s+k+n]-=m.F[i];r[s+2*k-1]-=m.y[i]
                else:
                    r[s:s+n]-=gamma*m.F[i];r[s+k-1]-=gamma*m.y[i]
                    bound+=(1-gamma)*m.y[i]
                rows.append(r);rhs.append(bound);labels.append(('propagation',t,i))
        full=np.asarray(rows);self.rhs=np.asarray(rhs);self.labels=labels
        self.fixed=np.arange(n);self.free=np.r_[np.arange(n,n+nu),np.arange(k,N*k)]
        # alpha0=0, z0=x; the first applied action is exactly v0.
        self.G=sparse.csc_matrix(full[:,self.free]);self.C=full[:,self.fixed]
        self.full_G=full
        sx=m.vertices.mean(axis=0);su=m.vertex_inputs.mean(axis=0)
        sxQ=float(np.einsum('vi,ij,vj->v',m.vertices,self.Q,m.vertices).mean())
        suR=float(np.einsum('vi,ij,vj->v',m.vertex_inputs,self.R,m.vertex_inputs).mean())
        Hstage=np.zeros((k,k));Hstage[:n,:n]=self.Q;Hstage[n:n+nu,n:n+nu]=self.R
        Hstage[:n,-1]=self.Q@sx;Hstage[-1,:n]=sx@self.Q
        Hstage[n:n+nu,-1]=self.R@su;Hstage[-1,n:n+nu]=su@self.R;Hstage[-1,-1]=sxQ+suR
        H=sparse.block_diag([2*Hstage]*N,format='lil');linear=np.zeros(N*k)
        # Terminal physical set: gamma*z_last+(gamma*alpha_last+1-gamma)*S.
        HT=np.zeros((k,k));HT[:n,:n]=self.P;HT[:n,-1]=self.P@sx;HT[-1,:n]=sx@self.P
        second=float(np.einsum('vi,ij,vj->v',m.vertices,self.P,m.vertices).mean());HT[-1,-1]=second
        last=(N-1)*k;H[last:last+k,last:last+k]+=2*gamma**2*HT
        linear[last:last+n]+=2*gamma*(1-gamma)*(self.P@sx)
        linear[last+k-1]+=2*gamma*(1-gamma)*second
        H=H.tocsc();self.H=H[self.free,:][:,self.free].tocsc();self.H=(self.H+self.H.T)*.5
        self.linear_fixed=H[self.free,:][:,self.fixed].toarray();self.linear_offset=linear[self.free]
        self.row_scale=np.max(np.abs(self.G.toarray()),axis=1);self.row_scale[self.row_scale==0]=1.
        settings=clarabel.DefaultSettings();settings.verbose=False;settings.max_threads=1
        settings.presolve_enable=False;settings.chordal_decomposition_enable=False
        settings.tol_gap_abs=settings.tol_gap_rel=settings.tol_feas=1e-9;settings.max_iter=200
        self.workspace=clarabel.DefaultSolver(sparse.triu(self.H,format='csc'),self.linear_offset,
            (sparse.diags(1/self.row_scale)@self.G).tocsc(),self.rhs/self.row_scale,
            [clarabel.NonnegativeConeT(len(self.rhs))],settings)
        self.variables=len(self.free);self.inequalities=len(self.rhs)

    def check_plan(self,state,z,v,alpha,direct=False):
        m=self.ref;gamma=self.gamma
        offsets=z@m.F.T+alpha[:,None]*m.y
        after=np.vstack((offsets[1:],gamma*offsets[-1]+(1-gamma)*m.y))
        errors={
          'singleton_center':float(np.max(abs(z[0]-state))),
          'singleton_scale':float(abs(alpha[0])),
          'scale_nonnegative':positive_max(-alpha),
          'state':positive_max(z@m.state_normals.T+alpha[:,None]*m.state_support-np.tile(m.hx,2)),
          'input':positive_max(v@m.input_normals.T+alpha[:,None]*m.input_support-m.hu),
          'propagation':positive_max((z@m.A.T+v@m.B.T)@m.F.T+alpha[:,None]*m.propagation_support+m.disturbance_support-after)}
        # Independently check the actual first command against the planned successor.
        errors['applied_first_input']=positive_max(m.input_normals@v[0]-m.hu)
        errors['applied_successor']=positive_max(m.F@(m.A@state+m.B@v[0])+m.disturbance_support-after[0])
        if direct:
            X=z[:,None,:]+alpha[:,None,None]*m.vertices
            U=v[:,None,:]+alpha[:,None,None]*m.vertex_inputs
            errors['direct_vertices']=max(positive_max(abs(X)-m.hx),positive_max(U@m.input_normals.T-m.hu),
                positive_max((X@m.A.T+U@m.B.T)@m.F.T+m.disturbance_support-after[:,None,:]))
        return errors,after[0].copy()

    def solve(self,state,*,direct=False):
        tick=perf_counter();x=np.asarray(state,float).copy();m=self.ref
        if x.shape!=(m.n,) or not np.isfinite(x).all():raise ValueError('Invalid state')
        b=self.rhs-self.C@x;linear=self.linear_offset+self.linear_fixed@x
        self.workspace.update(b=b/self.row_scale,q=linear)
        sol=self.workspace.solve();status=str(sol.status)
        result=dict(accepted=False,status=status,u=None,reference_id=m.reference_id)
        if status not in ('Solved','AlmostSolved'):
            result['seconds']=perf_counter()-tick;return result
        candidate=np.asarray(sol.x)
        if candidate.shape!=(self.variables,) or not np.isfinite(candidate).all():
            result.update(status='REJECTED_NONFINITE_SOLUTION',seconds=perf_counter()-tick)
            return result
        full=np.zeros(self.N*self.k);full[self.fixed]=x;full[self.free]=candidate
        stages=full.reshape(self.N,self.k);z=stages[:,:m.n];v=stages[:,m.n:m.n+m.nu];a=stages[:,-1]
        errors,next_offset=self.check_plan(x,z,v,a,direct=direct)
        errors['qp_rows']=positive_max(self.G@candidate-b)
        residual=max(errors.values());accepted=np.isfinite(residual) and residual<=self.tolerance
        result.update(accepted=bool(accepted),status=status if accepted else 'REJECTED_NUMERICAL_AUDIT',
          u=v[0].copy() if accepted else None,numerical_residual=residual,residuals=errors,
          next_offset=next_offset,z=z.copy(),v=v.copy(),alpha=a.copy(),
          seconds=perf_counter()-tick,iterations=int(sol.iterations))
        return result

    def radial(self,direction):
        """Numerical design diagnostic only; not an exact radial certificate."""
        from scipy.optimize import linprog
        ray=np.asarray(direction,float);M=sparse.hstack((self.G,(self.C@ray)[:,None]),format='csc')
        c=np.r_[np.zeros(self.variables),-1.]
        out=linprog(c,A_ub=M,b_ub=self.rhs,bounds=[(None,None)]*self.variables+[(0,None)],method='highs',
          options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        if not out.success:return dict(success=False,status=out.message,radius=None)
        residual=positive_max(M@out.x-self.rhs)
        return dict(success=residual<=self.tolerance,status=out.message,radius=float(out.x[-1]),numerical_residual=residual)


def run_linear_episode(controller,x0,generator_coordinates,*,direct_every=0):
    """Run one already-registered paired disturbance sequence, with no backup.

    generator_coordinates has shape (steps,nw) and each entry belongs to [-1,1].
    The actual disturbance is D @ (w * coordinate). A failed solve stops the
    episode and is reported; design-unavailable references never reach this API.
    Timing is descriptive; it is not injected into the fixed-period plant.
    """
    m=controller.ref;noise=np.asarray(generator_coordinates,float)
    assert noise.ndim==2 and noise.shape[1]==len(m.w) and np.max(abs(noise))<=1.
    state=np.asarray(x0,float).copy();records=[];cost=0.;failure=None
    for k,coordinate in enumerate(noise):
        out=controller.solve(state,direct=bool(direct_every and k%direct_every==0))
        record=dict(k=k,state=state.copy(),generator_coordinate=coordinate.copy(),solver=out)
        records.append(record)
        if not out['accepted']:failure='controller_rejected';break
        u=out['u'];disturbance=m.D@(m.w*coordinate)
        after=m.A@state+m.B@u+disturbance
        cost+=float(state@controller.Q@state+u@controller.R@u)
        state_error=positive_max(abs(after)-m.hx);input_error=positive_max(m.input_normals@u-m.hu)
        tube_error=positive_max(m.F@after-out['next_offset'])
        record.update(u=u.copy(),disturbance=disturbance,after=after.copy(),state_excess=state_error,
                      input_excess=input_error,successor_tube_excess=tube_error)
        state=after
        if max(state_error,input_error,tube_error)>controller.tolerance:
            failure='applied_physical_constraint_violation';break
    completed=failure is None and len(records)==len(noise)
    return dict(completed=completed,failure=failure,records=records,final_state=state,
                actual_quadratic_cost=cost+float(state@controller.P@state) if completed else None,
                cost_scope='Realized state/input physical Q/R cost plus final state P, common across templates.',
                guarantee_scope='Finite numerical closed-loop validation of a linear model; no asymptotic, nonlinear or flight guarantee.')


def audit_fair_comparison(controllers):
    """Fail before running a paired comparison if its physical design differs."""
    import hashlib
    items=list(controllers.items()) if isinstance(controllers,dict) else list(enumerate(controllers))
    if len(items)<2:raise ValueError('At least two controllers are required')
    first=items[0][1];hashes={}
    for key in ('A','B','D','w','hx','hu'):
        base=getattr(first.ref,key)
        if not all(np.array_equal(getattr(c.ref,key),base) for _,c in items):
            raise ValueError('Unfair comparison: physical '+key+' differs')
        hashes[key]=hashlib.sha256(np.ascontiguousarray(base).tobytes()).hexdigest()
    for key in ('Q','R','P'):
        base=getattr(first,key)
        if not all(np.array_equal(getattr(c,key),base) for _,c in items):
            raise ValueError('Unfair comparison: physical cost '+key+' differs')
        hashes[key]=hashlib.sha256(np.ascontiguousarray(base).tobytes()).hexdigest()
    for key in ('N','gamma','tolerance','variables','inequalities'):
        if not all(getattr(c,key)==getattr(first,key) for _,c in items):
            raise ValueError('Unfair comparison: '+key+' differs')
    for key in ('n','nu','nf','nv'):
        if not all(getattr(c.ref,key)==getattr(first.ref,key) for _,c in items):
            raise ValueError('Unfair comparison: tube dimension '+key+' differs')
    return dict(pass_same_physical_problem_and_cost=True,methods=[str(name) for name,_ in items],
        horizon=first.N,gamma=first.gamma,variables=first.variables,inequalities=first.inequalities,
        online_scales_per_stage=1,physical_array_sha256=hashes,
        scope='Input fairness audit only; equal template optimization opportunity and paired task/noise identity remain protocol obligations.')
