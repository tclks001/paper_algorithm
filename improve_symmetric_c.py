"""
真正可证对称的修正：用"协变面分配"取代 gen_meta 的去重顺序面分配。
每个点取 20 个面心中"角距最近"的那个作为参照面中心（该分配对二十面体群协变：
若 p 最近面 i，则 g·p 最近面 g(i)）。
位移 = 纯径向朝参照面中心，幅度 m(dev)=m0+a*dev；12 顶点固定。
理论：D(g·p)=g·D(p) ⇒ 点集精确 120 阶对称。
实测 ρ_max 与对称偏差。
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
# 群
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
def max_sym_dev(P):
    tree=cKDTree(P); worst=0.0
    for M in Mlist:
        d,_=tree.query((M@P.T).T); worst=max(worst,d.max())
    return math.degrees(worst)

if __name__=='__main__':
    n=27; M=10*n*n+2
    P0,fi,I,J,isedge=gen_meta(n)
    Cs=np.array([normalize(V[faces[k][0]]+V[faces[k][1]]+V[faces[k][2]]) for k in range(20)])
    N=len(P0)
    # 协变面分配：最近面心
    distC=np.array([[angle(P0[k],Cs[c]) for c in range(20)] for k in range(N)])
    assigned=distC.argmin(axis=1); dev=distC[np.arange(N),assigned]
    is_vertex=np.zeros(N,bool)
    for v in V:
        d=np.array([angle(P0[k],v) for k in range(N)]); is_vertex|=(d<1e-6)
    u_rad=np.array([normalize(Cs[assigned[k]]-np.dot(Cs[assigned[k]],P0[k])*P0[k]) for k in range(N)])
    print(f"=== n={n} M={M}  基线 rho={rho(P0):.6f}°  协变分配: 顶点={is_vertex.sum()} ===")
    def apply(m0,a):
        m=m0+a*dev; P=np.empty_like(P0)
        for k in range(N):
            if is_vertex[k] or abs(m[k])<1e-12: P[k]=P0[k]; continue
            P[k]=exp_map(P0[k],m[k],u_rad[k])
        return P
    def obj(c): return rho(apply(c[0],c[1]))
    t0=time.time()
    res=minimize(obj,[0.0011,0.00413],method='Nelder-Mead',
                 options={'maxiter':600,'initial_simplex':np.array([[0.0011,0.00413],[0.0013,0.00413],[0.0011,0.00613]]),
                          'xatol':1e-9,'fatol':1e-10})
    m0,a=res.x; Popt=apply(m0,a); r=rho(Popt); sd=max_sym_dev(Popt)
    print(f"[协变+纯径向] rho_max={r:.6f}°  sym_dev={sd:.6e}°  <=1.5:{'YES' if r<=1.5 else 'NO'}  "
          f"m0={m0:.6f} a={a:.6f}  ({time.time()-t0:.0f}s)")
    print(f"结论: {'对称✓ (120阶)' if sd<1e-4 else '不对称✗'}")
    json.dump({'rho':r,'sym_dev':sd,'m0':float(m0),'a':float(a)},
              open("E:/毕业论文/算法/symmetric_c_result.json","w"),indent=2)
    print("[保存] symmetric_c_result.json")
