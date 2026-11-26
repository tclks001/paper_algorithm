"""
径向修正全局优化：把"沿面心径向移动量"参数化为 dev 的多项式 g(dev; θ)，
对称地施加到全部 20 面，用 scipy 优化 θ 使全局 ρ_max 最小。
直接检验：n=27 经径向修正能否压到 ≤1.5°。
同时给出最优 g(dev) 即"幅度函数 m(dev)"（纯径向 ⇒ ψ=0）。
"""
import numpy as np, math, time
from scipy.spatial import ConvexHull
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
def normalize(v): v=np.asarray(v,float); n=np.linalg.norm(v); return v/n if n>0 else v
def angle(a,b): return float(np.arccos(np.clip(np.dot(normalize(a),normalize(b)),-1,1)))
def slerp(a,b,t):
    a,b=normalize(a),normalize(b); th=angle(a,b)
    if th<1e-12: return a.copy()
    s=math.sin(th); return normalize(math.sin((1-t)*th)/s*a+math.sin(t*th)/s*b)
def gen_meta(n):
    pts=[]; fid=[]; Ii=[]; Jj=[]
    for fi,f in enumerate(faces):
        a,b,c=V[f[0]],V[f[1]],V[f[2]]
        ab=[slerp(a,b,i/n) for i in range(n+1)]; bc=[slerp(b,c,i/n) for i in range(n+1)]; ca=[slerp(c,a,i/n) for i in range(n+1)]
        for i in range(n+1):
            for j in range(i+1):
                s1=slerp(ab[i],ca[n-i],0 if i==0 else j/i); s2=slerp(ca[n-j],bc[j],0 if n-j==0 else (i-j)/(n-j)); s3=slerp(bc[n-i+j],ab[i-j],0 if n-i+j==0 else (n-i)/(n-i+j))
                pts.append(normalize(s1+s2+s3)); fid.append(fi); Ii.append(i); Jj.append(j)
    seen={}; keep=[]
    for k,p in enumerate(pts):
        key=tuple(np.round(p,10))
        if key not in seen: seen[key]=k; keep.append(k)
    return np.array([pts[k] for k in keep]), np.array(fid)[keep], np.array(Ii)[keep], np.array(Jj)[keep]
def sph_circumradius(a,b,c):
    aa,bb,cc=angle(a,b),angle(b,c),angle(c,a); s=(aa+bb+cc)/2
    val=math.sin(s-aa)*math.sin(s-bb)*math.sin(s-cc)/math.sin(s)
    return 0.0 if val<=0 else 2*math.atan(math.sqrt(val))
def rho(P):
    h=ConvexHull(P); mx=0.0
    for t in h.simplices:
        r=sph_circumradius(P[t[0]],P[t[1]],P[t[2]]); mx=max(mx,r)
    return math.degrees(mx)

class RadialCorrector:
    def __init__(self, P0, face_idx, Cs):
        self.P0=P0; self.fid=face_idx; self.Cs=Cs; self.N=len(P0)
        self.dev=np.array([math.degrees(angle(P0[k], Cs[face_idx[k]])) for k in range(self.N)])
        self.urad=np.array([normalize(Cs[face_idx[k]] - np.dot(Cs[face_idx[k]], P0[k])*P0[k]) for k in range(self.N)])
        self.dmax=self.dev.max()
    def apply(self, coef):
        g = np.polyval(coef, self.dev)            # 修正量(度)，可正可负
        P=np.empty_like(self.P0)
        # 沿 urad 方向指数映射(测地移动 g 度)
        for k in range(self.N):
            ang=g[k]
            if abs(ang)<1e-9: P[k]=self.P0[k]; continue
            u=self.urad[k]; p=self.P0[k]
            th=math.radians(ang)
            P[k]=normalize(math.cos(th)*p + math.sin(th)*u)
        return P
    def rho_of(self, coef):
        return rho(self.apply(coef))

if __name__=='__main__':
    n=27; M=10*n*n+2
    P0,fi,I,J=gen_meta(n)
    Cs=np.array([normalize(V[faces[k][0]]+V[faces[k][1]]+V[faces[k][2]]) for k in range(20)])
    rc=RadialCorrector(P0,fi,Cs)
    base=rho(P0)
    lb=(lambda M: math.degrees(math.acos((1/math.sqrt(3))*math.cos(M*math.pi/(6*M-12))/math.sin(M*math.pi/(6*M-12)))))(M)
    print(f"基线 ρ_max={base:.6f}°  下界={lb:.6f}°")
    # 初始：零修正
    print(f"[零修正] ρ_max={rc.rho_of([0,0,0,0,0]):.6f}°")
    # 全局优化（Nelder-Mead / Powell），多项式系数(度→度)
    t0=time.time()
    res=minimize(lambda c: rc.rho_of(c), x0=[0,0,0,0,0],
                 method='Nelder-Mead', options={'maxiter':400,'xatol':1e-5,'fatol':1e-6})
    best=res.fun
    print(f"[径向修正优化] 最优 ρ_max={best:.6f}°  用时{time.time()-t0:.1f}s  改善 {base-best:.6f}°")
    print(f"  系数(高→低次, 单位 度/度^k): {np.round(res.x,6)}")
    # 报告 g(dev) 的几个采样点
    dd=np.linspace(0,rc.dmax,7)
    gg=np.polyval(res.x, dd)
    print("  g(dev) 采样: " + ", ".join(f"{d:.2f}°→{g:+.4f}°" for d,g in zip(dd,gg)))
    print(f"  ≤1.5°? {'YES' if best<=1.5 else 'NO'}")
