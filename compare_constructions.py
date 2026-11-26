"""
对比两种构造在 n=27 (及 26/28) 的真实覆盖半径 ρ_max：
  A) 现状：3点 slerp 平均  normalize(s1+s2+s3)
  B) 标准测地线：平面细分 + 径向投影 normalize(αA'+βB'+γC')
并测量 B 相对 A 的位移场（m, psi），作为"改进构造"的候选目标。
"""
import numpy as np, math
from scipy.spatial import ConvexHull
phi=(1+5**0.5)/2
dots=np.array([[0,1,phi],[0,1,-phi],[0,-1,phi],[0,-1,-phi],
               [1,phi,0],[1,-phi,0],[-1,phi,0],[-1,-phi,0],
               [phi,0,1],[-phi,0,1],[phi,0,-1],[-phi,0,-1]],float)
V=dots/math.sqrt(1+phi*phi)            # 单位球面顶点（用于 slerp 平均）
Ap=dots.copy()                          # 未归一化 3D 顶点（用于径向投影）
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
def rho(P):
    h=ConvexHull(P); mx=0.0
    for t in h.simplices:
        aa,bb,cc=angle(P[t[0]],P[t[1]]),angle(P[t[1]],P[t[2]]),angle(P[t[2]],P[t[0]])
        s=(aa+bb+cc)/2; val=math.sin(s-aa)*math.sin(s-bb)*math.sin(s-cc)/math.sin(s)
        r=0.0 if val<=0 else 2*math.atan(math.sqrt(val)); mx=max(mx,r)
    return math.degrees(mx)
def fejes(M):
    w=M*math.pi/(6*M-12); return math.degrees(math.acos((1/math.sqrt(3))*math.cos(w)/math.sin(w)))

def gen_slerp(n):
    pts=[]
    for f in faces:
        a,b,c=V[f[0]],V[f[1]],V[f[2]]
        ab=[slerp(a,b,i/n) for i in range(n+1)]; bc=[slerp(b,c,i/n) for i in range(n+1)]; ca=[slerp(c,a,i/n) for i in range(n+1)]
        for i in range(n+1):
            for j in range(i+1):
                s1=slerp(ab[i],ca[n-i],0 if i==0 else j/i); s2=slerp(ca[n-j],bc[j],0 if n-j==0 else (i-j)/(n-j)); s3=slerp(bc[n-i+j],ab[i-j],0 if n-i+j==0 else (n-i)/(n-i+j))
                pts.append(normalize(s1+s2+s3))
    seen={}
    for p in pts: seen.setdefault(tuple(np.round(p,10)),p)
    return np.array(list(seen.values()))

def gen_radial(n):
    pts=[]
    for f in faces:
        a,b,c=Ap[f[0]],Ap[f[1]],Ap[f[2]]   # 未归一化 3D 顶点
        for i in range(n+1):
            for j in range(n-i+1):          # 正确 barycentric: gamma=(n-i-j)/n ≥ 0
                alpha=i/n; beta=j/n; gamma=(n-i-j)/n
                p=alpha*a+beta*b+gamma*c      # 平面细分点（3D内点，落在三角形所在平面）
                pts.append(normalize(p))       # 径向投影到球面
    seen={}
    for p in pts: seen.setdefault(tuple(np.round(p,10)),p)
    return np.array(list(seen.values()))

if __name__=='__main__':
    for n in (26,27,28):
        M=10*n*n+2
        Ps=gen_slerp(n); Pr=gen_radial(n)
        print(f"n={n} M={M}  下界={fejes(M):.6f}°")
        print(f"  slerp平均: 点数={len(Ps)}  ρ_max={rho(Ps):.6f}°  ≤1.5? {'YES' if rho(Ps)<=1.5 else 'NO'}")
        print(f"  径向投影: 点数={len(Pr)}  ρ_max={rho(Pr):.6f}°  ≤1.5? {'YES' if rho(Pr)<=1.5 else 'NO'}")
        # 位移场（以 slerp 为原位置，径向投影为目标），取 face0 1/6 域
        # 用最近邻配对（两构造点数相同，按生成顺序一一对应近似；这里用全局最近邻映射更稳）
        from scipy.spatial import cKDTree
        tree=cKDTree(Pr); _,idx=tree.query(Ps,k=1)
        # 取 face0 的点：face0 对应前 (n+1)(n+2)/2 个生成点（去重后近似），简单用全量统计 dev 分布
        devs=[]; mags=[]; psis=[]
        # 面心方向（face0）
        C=normalize(V[faces[0][0]]+V[faces[0][1]]+V[faces[0][2]])
        ref=normalize(V[faces[0][0]]-np.dot(V[faces[0][0]],C)*C)
        perp=np.cross(C,ref)
        for k in range(len(Ps)):
            p=Ps[k]; q=Pr[idx[k]]
            d=angle(p,C); u=normalize(p-np.dot(p,C)*C); az=math.degrees(math.atan2(np.dot(u,perp),np.dot(u,ref))); 
            if az<0: az+=360
            if not(0<=az<60): continue
            cos_t=np.clip(np.dot(p,q),-1,1); t=np.arccos(cos_t)
            if t<1e-12: continue
            v=t*(q-cos_t*p)/math.sin(t)
            urad=normalize(C-np.dot(C,p)*p); cr=np.dot(v,urad); vt=v-cr*urad; ct=np.linalg.norm(vt)
            psi=0.0 if ct<1e-12 else (1 if np.dot(np.cross(urad,vt/ct),p)>=0 else -1)*math.degrees(math.atan2(ct,cr))
            devs.append(math.degrees(d)); mags.append(math.degrees(t)); psis.append(psi)
        devs=np.array(devs); mags=np.array(mags); psis=np.array(psis)
        if len(devs)>0:
            cm=np.polyfit(devs,mags,5); cp=np.polyfit(devs,psis,5)
            rm=1-np.sum((mags-np.polyval(cm,devs))**2)/np.sum((mags-mags.mean())**2)
            rp=1-np.sum((psis-np.polyval(cp,devs))**2)/np.sum((psis-psis.mean())**2)
            print(f"  位移场(face0,1/6域): n={len(devs)}  m∈[{mags.min():.4f},{mags.max():.4f}]°  ψ∈[{psis.min():.4f},{psis.max():.4f}]°  拟合 R²: m={rm:.3f} ψ={rp:.3f}")
