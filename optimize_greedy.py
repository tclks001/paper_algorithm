"""
单调贪心最大空圆内推：每步找全局最差三角形，将其三个顶点(含20面对称复制)朝该三角形外心小步移动，
仅当 ρ_max 下降才接受；否则回退并缩小步长。目标是单调不增地最小化覆盖半径。
"""
import numpy as np, math, time
from scipy.spatial import ConvexHull
phi=(1+5**0.5)/2
dots=np.array([[0,1,phi],[0,1,-phi],[0,-1,phi],[0,-1,-phi],
               [1,phi,0],[1,-phi,0],[-1,phi,0],[-1,-phi,0],
               [phi,0,1],[-phi,0,1],[phi,0,-1],[-phi,0,-1]],float)
Rc=math.sqrt(1+phi*phi); V=dots/Rc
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
def sph_circumcenter(a,b,c):
    n1=np.cross(a-b,a-c); nn=np.linalg.norm(n1)
    if nn<1e-12: return normalize(a+b+c)
    p=n1/nn; return p if np.dot(p,a+b+c)>=0 else -p
def rho(P):
    h=ConvexHull(P); mx=0
    for t in h.simplices:
        r=sph_circumradius(P[t[0]],P[t[1]],P[t[2]]); mx=max(mx,r)
    return math.degrees(mx)
def optimize(P0, face_idx,I,J, iters=400, beta=0.02):
    P=P0.copy(); b=beta; best=rho(P); hist=[best]
    for it in range(iters):
        h=ConvexHull(P); worst=None; wr=0
        for t in h.simplices:
            r=sph_circumradius(P[t[0]],P[t[1]],P[t[2]])
            if r>wr: wr=r; worst=t
        cc=sph_circumcenter(P[worst[0]],P[worst[1]],P[worst[2]])
        targets=set((int(face_idx[e]),int(I[e]),int(J[e])) for e in worst)
        # 记录旧位置
        oldpos={}
        for (fi,ii,jj) in targets:
            sel=(face_idx==fi)&(I==ii)&(J==jj)
            for k in np.where(sel)[0]:
                oldpos[k]=P[k].copy(); P[k]=slerp(P[k],cc,b)
        r1=rho(P)
        if r1 < best-1e-9:
            best=r1; b=min(b*1.15,0.1); hist.append(best)
        else:
            for k,v in oldpos.items(): P[k]=v   # 回退
            b*=0.5
            if b<1e-4: 
                print(f"  收敛(步长过小) @iter {it}, best={best:.6f}°"); break
        if it%40==0: print(f"  iter {it}: ρ_max={best:.6f}°  β={b:.4f}")
    return P, best, hist

if __name__=='__main__':
    n=27; P0,fi,I,J=gen_meta(n)
    print(f"基线 ρ_max = {rho(P0):.6f}°  下界 1.475692°")
    t0=time.time()
    Popt,best,hist=optimize(P0,fi,I,J,iters=400,beta=0.02)
    print(f"贪心内推后 ρ_max = {best:.6f}°  (用时 {time.time()-t0:.1f}s)  | 改善 {rho(P0)-best:.6f}°")
    print(f"是否 ≤1.5°? {'YES' if best<=1.5 else 'NO'}")
