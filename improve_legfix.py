"""
在"边界感知修正"基础上，按用户要求新增一条规则：
  【短边上的点只保留"朝面心的径向分量"，去掉沿棱的切向分量】
并实测 (1) 对称性是否恢复 (2) rho_max 变成多少。

同时对比三种方向场：
  prev   : 原版（内部径向↔近棱切向，平滑过渡）            —— 已知不对称
  leg    : 仅"短边"(中线 FG 段, a==b 且 a∈[n/3,n/2]) 锁径向 —— 用户提案
  median : 所有中线(a==b|b==c|c==a)锁径向
  radial : 全部点纯径向（朝各自面心）                      —— 理论可证对称

所有变体幅度仍用 m(dev)=m0 + a*dev（线性规律，与原版一致），重新 Nelder-Mead 拟合。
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

# ---------- 旋转二十面体群（60）----------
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
treeV=cKDTree(V)
for M in Mlist:
    d,_=treeV.query((M@V.T).T); assert d.max()<1e-6
def max_sym_dev(P):
    tree=cKDTree(P); worst=0.0
    for M in Mlist:
        d,_=tree.query((M@P.T).T); worst=max(worst,d.max())
    return math.degrees(worst)

# ---------- 构造 Corrector ----------
def make_corrector(P0,fi,I,J,isedge,mode,band=0.08):
    C,dev,is_vertex,u_edge,min_bary,Cs=build_fields(P0,fi)
    n=27; a=I.astype(int); b=J.astype(int); c=n-a-b
    n3,nh=n//3,n//2
    is_leg=((a==b)&(a>=n3)&(a<=nh))|((b==c)&(b>=n3)&(b<=nh))|((c==a)&(c>=n3)&(c<=nh))
    is_med=(a==b)|(b==c)|(c==a)
    N=len(P0)
    u_rad=np.array([normalize(C[k]-np.dot(C[k],P0[k])*P0[k]) for k in range(N)])
    class Corr:
        def __init__(self):
            self.N=N; self.dev=dev; self.is_vertex=is_vertex
            self.u_rad=u_rad; self.u_edge=u_edge; self.min_bary=min_bary
            self.mode=mode; self.is_leg=is_leg; self.is_med=is_med; self.band=band
            self.P0=P0
        def dir_of(self,k):
            if self.is_vertex[k]: return self.u_rad[k]
            if self.mode=='radial': return self.u_rad[k]
            if self.mode=='median' and self.is_med[k]: return self.u_rad[k]
            if self.mode=='leg' and self.is_leg[k]: return self.u_rad[k]
            wb=min(1.0,max(0.0,(self.band-self.min_bary[k])/self.band))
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
    return Corr(), dict(n_leg=int(is_leg.sum()),n_med=int(is_med.sum()),
                        n_vertex=int(is_vertex.sum()),n_edge=int(isedge.sum()))

def run(mode, P0,fi,I,J,isedge, x0):
    corr,info=make_corrector(P0,fi,I,J,isedge,mode)
    t0=time.time()
    res=minimize(corr.objective,x0,method='Nelder-Mead',
                 options={'maxiter':600,'initial_simplex':np.array([x0,[x0[0]+2e-4,x0[1]],[x0[0],x0[1]+2e-4]]),
                          'xatol':1e-9,'fatol':1e-10})
    raw=list(res.x); Popt=corr.apply(raw); r=rho(Popt); sd=max_sym_dev(Popt)
    print(f"[{mode:7s}] rho_max={r:.6f}°  sym_dev={sd:.6e}°  <=1.5:{'YES' if r<=1.5 else 'NO'}  "
          f"m0={raw[0]:.6f} a={raw[1]:.6f}  ({time.time()-t0:.0f}s)")
    return dict(mode=mode,rho=r,sym_dev=sd,raw=raw,info=info)

if __name__=='__main__':
    n=27; M=10*n*n+2
    P0,fi,I,J,isedge=gen_meta(n)
    print(f"=== n={n} M={M}  基线 rho_max={rho(P0):.6f}° ===")
    x0=[0.0011,0.00413]   # 原版线性近似作为 warm start
    results={}
    for mode in ['prev','leg','median','radial']:
        results[mode]=run(mode,P0,fi,I,J,isedge,x0)
        print(f"         leg点={results[mode]['info']['n_leg']} 中线点={results[mode]['info']['n_med']} "
              f"顶点={results[mode]['info']['n_vertex']} 原isedge={results[mode]['info']['n_edge']}")
    print("\n================ 汇总 ================")
    for mode in ['prev','leg','median','radial']:
        r=results[mode]
        print(f"{mode:7s}: rho_max={r['rho']:.6f}°  sym_dev={r['sym_dev']:.6e}°  "
              f"{'对称✓' if r['sym_dev']<1e-4 else '不对称✗'}")
    json.dump({m:{'rho':results[m]['rho'],'sym_dev':results[m]['sym_dev'],
                 'm0':results[m]['raw'][0],'a':results[m]['raw'][1]} for m in results},
              open("E:/毕业论文/算法/legfix_result.json","w"),indent=2)
    print("\n[保存] legfix_result.json")
