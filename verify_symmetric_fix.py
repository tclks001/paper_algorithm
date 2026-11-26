"""
干净、自洽的对称性验证：每个变体用自己的定义拟合，并用两种独立方法测对称性。
变体（mask 显式定义，避免 improve_legfix 的"多锁了两条中线"bug）：
  leg1  : 仅短边 a==b 且 a∈[n/3,n/2] 锁径向（用户原始提案）
  hypp  : 短边(a==b band) + 斜边(b==c) 锁径向（用户本轮提案）
  edge  : 原棱 c==0 或 b==0 锁径向
  prev  : 原始（内部径向↔近棱切向）
对称性双检：
  (A) KDTree 最大最近邻距离（max_sym_dev）
  (B) 严格多重集：对 60 个旋转，排序后坐标 multiset 是否完全一致
"""
import numpy as np, math, json, time
from scipy.spatial import ConvexHull, cKDTree
from scipy.optimize import minimize

phi=(1+5**0.5)/2
dots=np.array([[0,1,phi],[0,1,-phi],[0,-1,phi],[0,-1,-phi],
               [1,phi,0],[1,-phi,0],[-1,phi,0],[-1,-phi,0],
               [phi,0,1],[-phi,0,1],[phi,0,-1],[-phi,0,-1]],float)
V=dots/math.sqrt(1+phi*phi)
faces=[[0,4,8],[1,4,10],[2,5,8],[3,5,10],
       [0,6,9],[1,6,11],[2,7,9],[3,7,11],
       [0,2,8],[0,2,9],[1,3,10],[1,3,11],
       [4,6,0],[4,6,1],[5,7,2],[5,7,3],
       [8,10,4],[8,10,5],[9,11,6],[9,11,7]]
def normalize(v):
    v=np.asarray(v,float); n=np.linalg.norm(v); return v/n if n>0 else v
def angle(a,b): return float(np.arccos(np.clip(np.dot(normalize(a),normalize(b)),-1,1)))
def slerp(a,b,t):
    a,b=normalize(a),normalize(b); th=angle(a,b)
    if th<1e-12: return a.copy()
    s=math.sin(th); return normalize(math.sin((1-t)*th)/s*a+math.sin(t*th)/s*b)
def gen_meta(n):
    pts=[]; fid=[]; Ii=[]; Jj=[]; isedge=[]
    for fi,f in enumerate(faces):
        a,b,c=V[f[0]],V[f[1]],V[f[2]]
        ab=[slerp(a,b,i/n) for i in range(n+1)]; bc=[slerp(b,c,i/n) for i in range(n+1)]; ca=[slerp(c,a,i/n) for i in range(n+1)]
        for i in range(n+1):
            for j in range(i+1):
                s1=slerp(ab[i],ca[n-i],0 if i==0 else j/i); s2=slerp(ca[n-j],bc[j],0 if n-j==0 else (i-j)/(n-j)); s3=slerp(bc[n-i+j],ab[i-j],0 if n-i+j==0 else (n-i)/(n-i+j))
                pts.append(normalize(s1+s2+s3)); fid.append(fi); Ii.append(i); Jj.append(j)
                isedge.append((i==0) or (j==0) or (j==i))
    seen={}; keep=[]
    for k,p in enumerate(pts):
        key=tuple(np.round(p,10))
        if key not in seen: seen[key]=k; keep.append(k)
    return (np.array([pts[k] for k in keep]), np.array(fid)[keep],
            np.array(Ii)[keep], np.array(Jj)[keep], np.array(isedge)[keep])
def sph_circumradius(a,b,c):
    aa,bb,cc=angle(a,b),angle(b,c),angle(c,a); s=(aa+bb+cc)/2
    val=math.sin(s-aa)*math.sin(s-bb)*math.sin(s-cc)/math.sin(s)
    return 0.0 if val<=0 else 2*math.atan(math.sqrt(val))
def rho(P):
    h=ConvexHull(P); mx=0.0
    for t in h.simplices:
        r=sph_circumradius(P[t[0]],P[t[1]],P[t[2]]); mx=max(mx,r)
    return math.degrees(mx)
def exp_map(p, ang_deg, u):
    th=math.radians(ang_deg); return normalize(math.cos(th)*p + math.sin(th)*u)
def build_fields(P0, fi):
    Cs=np.array([normalize(V[faces[k][0]]+V[faces[k][1]]+V[faces[k][2]]) for k in range(20)])
    N=len(P0); C=np.array([Cs[fi[k]] for k in range(N)])
    dev=np.array([math.degrees(angle(P0[k],C[k])) for k in range(N)])
    is_vertex=np.zeros(N,bool)
    for v in V:
        d=np.array([angle(P0[k],v) for k in range(N)]); is_vertex|=(d<1e-6)
    u_edge=np.zeros((N,3))
    for k in range(N):
        f=faces[fi[k]]; A,B,Cc=V[f[0]],V[f[1]],V[f[2]]
        edges=[(A,B),(B,Cc),(Cc,A)]; best=None; best_err=1e9
        for (X,Y) in edges:
            err=abs(angle(P0[k],X)+angle(P0[k],Y)-angle(X,Y))
            if err<best_err: best_err=err; best=(X,Y)
        X,Y=best; n_e=normalize(np.cross(X,Y)); u_edge[k]=normalize(np.cross(P0[k],n_e))
    min_bary=np.zeros(N)
    for k in range(N):
        f=faces[fi[k]]; A,B,Cc=V[f[0]],V[f[1]],V[f[2]]
        n_plane=normalize(np.cross(B-A,Cc-A)); pp=P0[k]-np.dot(P0[k],n_plane)*n_plane
        v0=B-A; v1=Cc-A; v2=pp-A
        d00=np.dot(v0,v0); d01=np.dot(v0,v1); d11=np.dot(v1,v1); d20=np.dot(v2,v0); d21=np.dot(v2,v1)
        denom=d00*d11-d01*d01
        if abs(denom)>1e-20:
            al=(d11*d20-d01*d21)/denom; be=(d00*d21-d01*d20)/denom; ga=1-al-be
            min_bary[k]=max(0.0,min(al,be,ga))
    return C,dev,is_vertex,u_edge,min_bary,Cs

def rot_axis(k, theta):
    k=normalize(k); c=math.cos(theta); s=math.sin(theta)
    K=np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]])
    return np.eye(3)*c + s*K + (1-c)*np.outer(k,k)
axis_v=normalize(V[1]); axis_f=normalize(V[0]+V[4]+V[8])
gens=[rot_axis(axis_v,2*math.pi/5),rot_axis(axis_v,-2*math.pi/5),
      rot_axis(axis_f,2*math.pi/3),rot_axis(axis_f,-2*math.pi/3)]
G=set(); Mlist=[]
def keyof(M): return tuple(np.round(M.ravel(),8))
todo=[np.eye(3)]
while todo:
    M=todo.pop(); kk=keyof(M)
    if kk in G: continue
    G.add(kk); Mlist.append(M)
    for g in gens: todo.append(g@M)
assert len(Mlist)==60, len(Mlist)
def max_sym_dev(P):
    tree=cKDTree(P); worst=0.0
    for M in Mlist:
        d,_=tree.query((M@P.T).T); worst=max(worst,d.max())
    return math.degrees(worst)
def sym_strict(P, tol=1e-9):
    # 对 60 个旋转，检查排序后的坐标 multiset 是否与原点集一致
    base=np.sort(np.round(P,9),axis=0)
    for M in Mlist:
        if not np.allclose(np.sort(np.round((M@P.T).T,9),axis=0), base, atol=tol):
            return False
    return True

def make_corrector(P0,fi,I,J,isedge,lockmask):
    C,dev,is_vertex,u_edge,min_bary,Cs=build_fields(P0,fi)
    n=27; a=I.astype(int); b=J.astype(int); c=n-a-b
    N=len(P0)
    u_rad=np.array([normalize(C[k]-np.dot(C[k],P0[k])*P0[k]) for k in range(N)])
    class Corr:
        def __init__(self):
            self.N=N; self.dev=dev; self.is_vertex=is_vertex
            self.u_rad=u_rad; self.u_edge=u_edge; self.min_bary=min_bary
            self.lock=lockmask; self.P0=P0
        def dir_of(self,k):
            if self.is_vertex[k]: return self.u_rad[k]
            if self.lock[k]: return self.u_rad[k]
            wb=min(1.0,max(0.0,(0.08-self.min_bary[k])/0.08))
            if wb<=1e-6: return self.u_rad[k]
            if wb>=1-1e-6: return self.u_edge[k]
            return normalize((1-wb)*self.u_rad[k]+wb*self.u_edge[k])
        def apply(self,raw):
            m0,a=raw; m=m0+a*self.dev
            P=np.empty_like(self.P0)
            for k in range(self.N):
                if self.is_vertex[k] or abs(m[k])<1e-9: P[k]=self.P0[k]; continue
                P[k]=exp_map(self.P0[k],m[k],self.dir_of(k))
            return P
        def objective(self,raw): return rho(self.apply(raw))
    return Corr()
def fit_and_check(name,lockmask,P0,fi,I,J,isedge,x0):
    corr=make_corrector(P0,fi,I,J,isedge,lockmask)
    t0=time.time()
    res=minimize(corr.objective,x0,method='Nelder-Mead',
                 options={'maxiter':600,'initial_simplex':np.array([x0,[x0[0]+2e-4,x0[1]],[x0[0],x0[1]+2e-4]]),
                          'xatol':1e-9,'fatol':1e-10})
    raw=list(res.x); Popt=corr.apply(raw); r=rho(Popt); sd=max_sym_dev(Popt); st=sym_strict(Popt)
    print(f"[{name:6s}] rho={r:.6f}°  sym_KDTree={sd:.3e}°  sym_strict={st}  m0={raw[0]:.5f} a={raw[1]:.5f}  ({time.time()-t0:.0f}s)")
    return dict(name=name,rho=r,sym_dev=sd,sym_strict=st,raw=raw)

n=27; M=10*n*n+2
P0,fi,I,J,isedge=gen_meta(n)
print(f"=== n={n} M={M}  基线 rho={rho(P0):.6f}°  基线本身对称? {sym_strict(P0)} ===")
a=I.astype(int); b=J.astype(int); c=n-a-b; n3,nh=n//3,n//2
mask_leg1=((a==b)&(a>=n3)&(a<=nh))
mask_hyp =((a==b)&(a>=n3)&(a<=nh))|(b==c)
mask_edge=((c==0)|(b==0))
mask_prev=np.zeros(len(a),bool)
x0=[0.0011,0.00413]
results={}
results['leg1']=fit_and_check('leg1',mask_leg1,P0,fi,I,J,isedge,x0)
results['hypp']=fit_and_check('hypp',mask_hyp ,P0,fi,I,J,isedge,x0)
results['edge']=fit_and_check('edge',mask_edge,P0,fi,I,J,isedge,x0)
results['prev']=fit_and_check('prev',mask_prev,P0,fi,I,J,isedge,x0)
print("\n================ 汇总（自洽定义+双重对称校验）================")
for k in ['leg1','hypp','edge','prev']:
    r=results[k]
    print(f"{k:6s}: rho={r['rho']:.6f}°  sym_KDTree={r['sym_dev']:.3e}°  sym_strict={r['sym_strict']}  <=1.5:{'YES' if r['rho']<=1.5 else 'NO'}")
json.dump({k:{'rho':results[k]['rho'],'sym_dev':results[k]['sym_dev'],'sym_strict':results[k]['sym_strict'],
             'm0':results[k]['raw'][0],'a':results[k]['raw'][1]} for k in results},
          open("E:/毕业论文/算法/verify_symmetric_fix.json","w"),indent=2,default=str)
print("\n[保存] verify_symmetric_fix.json")
