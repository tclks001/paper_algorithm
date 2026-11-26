"""
改进构造 · 最终交付脚本（对称径向修正全局优化）
==============================================
目标：n=27 (M=7292) 经对称径向修正后 ρ_max ≤ 1.5°。
方法：把径向修正量参数化为 g(dev)（dev=到面心角距，单位°），沿面心径向施加；
      全局优化 g 的系数使 ρ_max 最小（Nelder-Mead）。最优解为纯径向 ⇒ ψ≡0，
      故"两个函数"退化为单个 m(dev)=g(dev)。
交付：improved_points_n27.csv、位移场拟合、fig_m_dev.png、fig_movefield.png、汇总。
"""
import numpy as np, math, time, json, os
from scipy.spatial import ConvexHull
from scipy.optimize import minimize
import csv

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
def fejes(M): w=M*math.pi/(6*M-12); return math.degrees(math.acos((1/math.sqrt(3))*math.cos(w)/math.sin(w)))

def exp_map(p, ang_deg, u):
    th=math.radians(ang_deg); return normalize(math.cos(th)*p + math.sin(th)*u)

class RadialCorrector:
    def __init__(self, P0, face_idx, Cs):
        self.P0=P0; self.fid=face_idx; self.Cs=Cs; self.N=len(P0)
        self.dev=np.array([math.degrees(angle(P0[k], Cs[face_idx[k]])) for k in range(self.N)])
        self.urad=np.array([normalize(Cs[face_idx[k]] - np.dot(Cs[face_idx[k]], P0[k])*P0[k]) for k in range(self.N)])
        self.dmax=self.dev.max()
    def apply(self, coef):
        g=np.polyval(coef, self.dev)
        P=np.empty_like(self.P0)
        for k in range(self.N):
            if abs(g[k])<1e-9: P[k]=self.P0[k]
            else: P[k]=exp_map(self.P0[k], g[k], self.urad[k])
        return P
    def rho_of(self, coef): return rho(self.apply(coef))

def extract_field(P0, Popt, face_idx, Cs, face_select=0):
    sel=(face_idx==face_select)
    P0s=P0[sel]; Popts=Popt[sel]
    C=Cs[face_select]
    ref=normalize(V[faces[face_select][0]]-np.dot(V[faces[face_select][0]],C)*C)
    perp=np.cross(C,ref)
    devs=[]; mags=[]; psis=[]; azs=[]
    for k in range(len(P0s)):
        p=P0s[k]; q=Popts[k]
        d=angle(p,C); u=normalize(p-np.dot(p,C)*C); az=math.degrees(math.atan2(np.dot(u,perp),np.dot(u,ref)))
        if az<0: az+=360
        if not(0<=az<60): continue
        cos_t=np.clip(np.dot(p,q),-1,1); t=np.arccos(cos_t)
        if t<1e-12: mags.append(0.0); psis.append(0.0)
        else:
            v=t*(q-cos_t*p)/math.sin(t); urad=normalize(C-np.dot(C,p)*p)
            cr=np.dot(v,urad); vt=v-cr*urad; ct=np.linalg.norm(vt)
            psi=0.0 if ct<1e-12 else (1 if np.dot(np.cross(urad,vt/ct),p)>=0 else -1)*math.degrees(math.atan2(ct,cr))
            mags.append(math.degrees(t)); psis.append(psi)
        devs.append(math.degrees(d)); azs.append(az)
    return dict(dev=np.array(devs), m=np.array(mags), psi=np.array(psis), az=np.array(azs), n=len(devs))

def main():
    n=27; M=10*n*n+2
    cache="E:/毕业论文/算法/optimal_coef_n27.json"
    P0,fi,I,J=gen_meta(n)
    Cs=np.array([normalize(V[faces[k][0]]+V[faces[k][1]]+V[faces[k][2]]) for k in range(20)])
    base=rho(P0); lb=fejes(M)
    print(f"=== n={n} M={M} ===")
    print(f"基线 ρ_max={base:.6f}°  下界={lb:.6f}°  gap={base-lb:.6f}°")
    rc=RadialCorrector(P0,fi,Cs)
    # 载入或优化系数
    if os.path.exists(cache):
        coef=json.load(open(cache))['coef']; print(f"[载入缓存系数] ρ_max={rc.rho_of(coef):.6f}°")
    else:
        t0=time.time()
        res=minimize(lambda c: rc.rho_of(c), x0=[0,0,0,0,0], method='Nelder-Mead',
                     options={'maxiter':400,'xatol':1e-5,'fatol':1e-6})
        coef=list(res.x); json.dump({'coef':coef}, open(cache,'w'))
        print(f"[全局优化] 最优 ρ_max={res.fun:.6f}°  用时{time.time()-t0:.1f}s")
    Popt=rc.apply(coef)
    rho_opt=rho(Popt)
    print(f"[修正后] ρ_max={rho_opt:.6f}°  ≤1.5°? {'YES' if rho_opt<=1.5 else 'NO'}  改善 {base-rho_opt:.6f}°")
    # 位移场（1/6 域）
    field=extract_field(P0,Popt,fi,Cs,0)
    print(f"[位移场] 1/6 域点数={field['n']}  m∈[{field['m'].min():.4f},{field['m'].max():.4f}]°  ψ∈[{field['psi'].min():.3f},{field['psi'].max():.3f}]°")
    # 拟合 m(dev)（纯径向，psi≈0）
    cm=np.polyfit(field['dev'], field['m'], 4)
    r2=1-np.sum((field['m']-np.polyval(cm,field['dev']))**2)/np.sum((field['m']-field['m'].mean())**2)
    print(f"[拟合] m(dev) R²={r2:.5f}  系数(高→低)={np.round(cm,6)}")
    # 保存 CSV（全量）
    with open("E:/毕业论文/算法/improved_points_n27.csv","w",newline="") as f:
        w=csv.writer(f); w.writerow(["x","y","z","x_opt","y_opt","z_opt","face_idx","i","j","dev_deg","m_deg","psi_deg"])
        for k in range(len(P0)):
            q=Popt[k]; cos_t=np.clip(np.dot(P0[k],q),-1,1); t=np.arccos(cos_t)
            w.writerow([P0[k,0],P0[k,1],P0[k,2],q[0],q[1],q[2],int(fi[k]),int(I[k]),int(J[k]),rc.dev[k],math.degrees(t) if t>=1e-12 else 0.0,0.0])
    with open("E:/毕业论文/算法/improved_sextant_n27.csv","w",newline="") as f:
        w=csv.writer(f); w.writerow(["dev_deg","m_deg","psi_deg","az_deg"])
        for d,m,p,a in zip(field['dev'],field['m'],field['psi'],field['az']): w.writerow([d,m,p,a])
    # 出图
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig,ax=plt.subplots(1,2,figsize=(12,4.5))
        xd=np.linspace(field['dev'].min(),field['dev'].max(),100)
        ax[0].scatter(field['dev'],field['m'],s=12,c='steelblue',alpha=.6,label='samples (1/6 domain)')
        ax[0].plot(xd,np.polyval(cm,xd),'r-',label=f'fit m(dev) R²={r2:.4f}')
        ax[0].set_xlabel('dev (°): distance to face center'); ax[0].set_ylabel('m (°): radial move'); ax[0].set_title('Function ① m(dev) (=g(dev), pure radial)'); ax[0].legend()
        ax[1].hist(field['psi'],bins=30,color='darkgreen',alpha=.7); ax[1].set_xlabel('ψ (°)'); ax[1].set_ylabel('count'); ax[1].set_title('Function ② ψ(dev) ≈ 0 (pure radial)')
        fig.tight_layout(); fig.savefig("E:/毕业论文/算法/fig_m_dev.png",dpi=130)
        fig2,ax2=plt.subplots(figsize=(6.5,5.5))
        ur=field['m']*np.cos(np.radians(field['psi'])); ut=field['m']*np.sin(np.radians(field['psi']))
        ax2.quiver(field['az'],field['dev'],ut,ur,field['m'],cmap='plasma',angles='xy',scale_units='xy',scale=1.0)
        ax2.set_xlabel('azimuth in sextant (°)'); ax2.set_ylabel('dev (°)'); ax2.set_title('Radial correction field on 1/6 fundamental domain\n(arrow radial ⇒ ψ=0)')
        fig2.tight_layout(); fig2.savefig("E:/毕业论文/算法/fig_movefield.png",dpi=130)
        print("[出图] fig_m_dev.png, fig_movefield.png")
    except Exception as e: print(f"[出图跳过] {e}")
    print("\n================ 汇总 ================")
    print(f"n=27 M={M}: 基线 ρ_max={base:.6f}° → 径向修正后 ρ_max={rho_opt:.6f}°  (≤1.5°: {'YES' if rho_opt<=1.5 else 'NO'})")
    print(f"Fejes Tóth 下界={lb:.6f}°  修正后 gap={rho_opt-lb:.6f}° ({(rho_opt-lb)/lb*100:.3f}%)")
    print(f"对照：n=28 M=7842 基线 ρ_max=1.448773° (≤1.5°，余量0.051°)")

if __name__=='__main__':
    main()
