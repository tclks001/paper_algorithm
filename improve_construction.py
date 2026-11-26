"""
改进构造实验：对称化简 + 径向修正拟合
=====================================
目标：在不打破二十面体对称性的前提下，改进 n=27(M=7292) 的扇区中心构造，
使真实覆盖半径 ρ_max ≤ 1.5°。并把修正规律提炼为
  函数① 幅度 m(dev) = 测地移动距离
  函数② 方向 ψ(dev) = 位移相对"朝面心径向"的带符号夹角
（dev = 该点到所属二十面体三角面面心的角距，以面心为极点的极坐标）

流程：
  Step1 基线复现与度量（复用 verify_covering_radius 的 gen_points + ConvexHull 度量）
  Step2 对称 Lloyd 松弛 + 最坏单元定点下降（保持对称）
  Step3 取一个面、按 azimuth 折叠到 1/6 基本域，提取位移场 (dev, m, psi)
  Step4 拟合 m(dev)、psi(dev)
  Step5 用拟合幅度 + 实测方向重建，验证 ρ_max
  Step6 出图 + CSV + 报告
"""
import numpy as np
import math
from scipy.spatial import ConvexHull

# --------------------------- 正二十面体常数 ---------------------------
phi = (1 + 5**0.5) / 2
dots = np.array([[0,1,phi],[0,1,-phi],[0,-1,phi],[0,-1,-phi],
                 [1,phi,0],[1,-phi,0],[-1,phi,0],[-1,-phi,0],
                 [phi,0,1],[-phi,0,1],[phi,0,-1],[-phi,0,-1]], dtype=float)
Rc = math.sqrt(1 + phi*phi)
V = dots / Rc
faces = [[0,4,8],[1,4,10],[2,5,8],[3,5,10],
         [0,6,9],[1,6,11],[2,7,9],[3,7,11],
         [0,2,8],[0,2,9],[1,3,10],[1,3,11],
         [4,6,0],[4,6,1],[5,7,2],[5,7,3],
         [8,10,4],[8,10,5],[9,11,6],[9,11,7]]

def normalize(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v
def angle(a, b):
    return float(np.arccos(np.clip(np.dot(normalize(a), normalize(b)), -1.0, 1.0)))
def slerp(a, b, t):
    a, b = normalize(a), normalize(b); th = angle(a, b)
    if th < 1e-12: return a.copy()
    s = math.sin(th)
    return normalize(math.sin((1-t)*th)/s*a + math.sin(t*th)/s*b)

# --------------------------- Step1 生成（带元数据） ---------------------------
def gen_points_meta(n):
    """返回 (P, face_idx, I, J, C) —— 每点所属面、面内(i,j)、面心方向"""
    pts=[]; fid=[]; Ii=[]; Jj=[]
    Cs=[]
    for fi, f in enumerate(faces):
        a,b,c = V[f[0]], V[f[1]], V[f[2]]
        C = normalize(a+b+c)
        Cs.append(C)
        ab=[slerp(a,b,i/n) for i in range(n+1)]
        bc=[slerp(b,c,i/n) for i in range(n+1)]
        ca=[slerp(c,a,i/n) for i in range(n+1)]
        for i in range(0,n+1):
            for j in range(0,i+1):
                s1=slerp(ab[i],ca[n-i],0 if i==0 else j/i)
                s2=slerp(ca[n-j],bc[j],0 if n-j==0 else (i-j)/(n-j))
                s3=slerp(bc[n-i+j],ab[i-j],0 if n-i+j==0 else (n-i)/(n-i+j))
                p=normalize(s1+s2+s3)
                pts.append(p); fid.append(fi); Ii.append(i); Jj.append(j)
    # 高精度去重，保留元数据对齐
    seen={}; keep=[]
    for k,p in enumerate(pts):
        key=tuple(np.round(p,10))
        if key not in seen:
            seen[key]=k; keep.append(k)
    P=np.array([pts[k] for k in keep])
    return P, np.array(fid)[keep], np.array(Ii)[keep], np.array(Jj)[keep], np.array(Cs)

# --------------------------- 球面度量 ---------------------------
def sph_circumradius(a,b,c):
    aa,bb,cc=angle(a,b),angle(b,c),angle(c,a)
    s=(aa+bb+cc)/2.0
    val=math.sin(s-aa)*math.sin(s-bb)*math.sin(s-cc)/math.sin(s)
    if val<=0: return 0.0
    return 2.0*math.atan(math.sqrt(val))
def sph_circumcenter(a,b,c):
    n1=np.cross(a-b, a-c)
    nn=np.linalg.norm(n1)
    if nn<1e-12: return normalize(a+b+c)
    p=n1/nn
    if np.dot(p, a+b+c)<0: p=-p
    return p
def max_circumradius(P):
    hull=ConvexHull(P)
    mr=0.0
    for tri in hull.simplices:
        r=sph_circumradius(P[tri[0]],P[tri[1]],P[tri[2]])
        if r>mr: mr=r
    return math.degrees(mr), hull
def fejes_lower_bound(M):
    omega=M*math.pi/(6*M-12)
    rho=math.acos((1.0/math.sqrt(3.0))*math.cos(omega)/math.sin(omega))
    return math.degrees(rho)

# --------------------------- Step2 对称优化 ---------------------------
def lloyd_step(P):
    hull=ConvexHull(P)
    N=len(P); acc=np.zeros((N,3)); cnt=np.zeros(N)
    for tri in hull.simplices:
        cc=sph_circumcenter(P[tri[0]],P[tri[1]],P[tri[2]])
        for idx in tri:
            acc[idx]+=cc; cnt[idx]+=1
    newP=np.array([normalize(acc[k]) if cnt[k]>0 else P[k] for k in range(N)])
    return newP

def worst_cell_descent(P, iters=20, beta=0.1):
    for _ in range(iters):
        hull=ConvexHull(P)
        rs=[sph_circumradius(P[t[0]],P[t[1]],P[t[2]]) for t in hull.simplices]
        maxr=max(rs); thr=maxr*(1-1e-3)
        target={}
        for tri,r in zip(hull.simplices, rs):
            if r>=thr:
                cc=sph_circumcenter(P[tri[0]],P[tri[1]],P[tri[2]])
                for idx in tri:
                    target.setdefault(idx,[]).append(cc)
        if not target: break
        for idx,ccs in target.items():
            tgt=normalize(np.sum(ccs,axis=0))
            P[idx]=slerp(P[idx], tgt, beta)
    return P

# --------------------------- Step3 位移场（1/6 基本域） ---------------------------
def exp_map(p, v):
    """在 p 处沿切向量 v 指数映射回球面（|v| 为测地距离）"""
    v=np.asarray(v,float); nv=np.linalg.norm(v)
    if nv<1e-12: return normalize(p)
    # v = t * u, u 单位切向量
    u=v/nv; t=nv
    return normalize(math.cos(t)*p + math.sin(t)*u)

def extract_move_field(P0, Popt, face_idx, I, J, Cs, face_select=0):
    sel = (face_idx==face_select)
    P0s=P0[sel]; Popts=Popt[sel]; Cs_f=Cs[face_select]
    devs=[]; mags=[]; psis=[]; azs=[]; p0list=[]; vlist=[]
    ref = normalize(V[faces[face_select][0]] - np.dot(V[faces[face_select][0]], Cs_f)*Cs_f)  # 朝顶点 a 的切向
    perp = np.cross(Cs_f, ref)  # 切平面内与 ref 正交
    for k in range(len(P0s)):
        p=P0s[k]; q=Popts[k]
        C=Cs_f
        dev=angle(p, C); devs.append(math.degrees(dev))
        # 对数映射位移
        cos_t=np.clip(np.dot(p,q),-1,1); t=np.arccos(cos_t)
        if t<1e-12:
            mags.append(0.0); psis.append(0.0); azs.append(0.0); p0list.append(p); vlist.append(np.zeros(3)); continue
        v = t*(q - cos_t*p)/math.sin(t)   # 切空间位移，模长=t
        mags.append(math.degrees(t))
        # 朝面心径向单位向量（切平面）
        u_rad = normalize(C - np.dot(C,p)*p)
        comp_rad = np.dot(v, u_rad)
        v_tan = v - comp_rad*u_rad
        comp_tan = np.linalg.norm(v_tan)
        if comp_tan>1e-12:
            u_tan = v_tan/comp_tan
            cross = np.cross(u_rad, u_tan)
            sign = 1.0 if np.dot(cross, p)>=0 else -1.0
            psi = sign*math.atan2(comp_tan, comp_rad)
        else:
            psi = 0.0
        psis.append(math.degrees(psi))
        # azimuth（切平面内，相对 ref，取 [0,2π)）
        u = normalize(p - np.dot(p,C)*C)
        az = math.atan2(np.dot(u, perp), np.dot(u, ref))
        if az<0: az+=2*math.pi
        azs.append(math.degrees(az))
        p0list.append(p); vlist.append(v)
    devs=np.array(devs); mags=np.array(mags); psis=np.array(psis); azs=np.array(azs)
    # 取 1/6 基本域：azimuth ∈ [0,60)（一个由顶点到边中点的直角三角形扇形）
    sext = (azs>=0)&(azs<60.0)
    return dict(dev=devs[sext], m=mags[sext], psi=psis[sext], az=azs[sext],
                p0=np.array(p0list)[sext], v=np.array(vlist)[sext],
                n_sext=int(sext.sum()), n_face=int(sel.sum()))

# --------------------------- Step4 拟合 ---------------------------
def fit_1d(x, y, deg=5):
    coef=np.polyfit(x, y, deg)
    yp=np.polyval(coef, x)
    ss_res=np.sum((y-yp)**2); ss_tot=np.sum((y-np.mean(y))**2)
    r2 = 1-ss_res/ss_tot if ss_tot>0 else 1.0
    return coef, r2

# --------------------------- 主流程 ---------------------------
def main():
    n=27; M=10*n*n+2
    print(f"=== n={n}  M={M} ===")
    P0, face_idx, I, J, Cs = gen_points_meta(n)
    print(f"生成点数(去重后)={len(P0)}")
    rho0, _ = max_circumradius(P0)
    lb = fejes_lower_bound(M)
    print(f"[基线] ρ_max = {rho0:.8f}°  | Fejes Tóth 下界 = {lb:.8f}°  | gap = {rho0-lb:.8f}° ({(rho0-lb)/lb*100:.4f}%)  | ≤1.5°? {'YES' if rho0<=1.5 else 'NO'}")

    # Step2
    Popt = P0.copy()
    for it in range(40):
        Popt = lloyd_step(Popt)
    rho_lloyd, _ = max_circumradius(Popt)
    print(f"[Lloyd×40] ρ_max = {rho_lloyd:.8f}°  | ≤1.5°? {'YES' if rho_lloyd<=1.5 else 'NO'}")
    Popt = worst_cell_descent(Popt, iters=20, beta=0.1)
    rho_opt, _ = max_circumradius(Popt)
    print(f"[+最坏单元下降×20] ρ_max = {rho_opt:.8f}°  | ≤1.5°? {'YES' if rho_opt<=1.5 else 'NO'}")
    print(f"[优化后] gap 到下界 = {rho_opt-lb:.8f}° ({(rho_opt-lb)/lb*100:.4f}%)")

    # 对称性自检：20 面各自 ρ_max 应一致
    face_rhos=[]
    for fi in range(20):
        sel=(face_idx==fi)
        rr,_=max_circumradius(Popt[sel])
        face_rhos.append(rr)
    face_rhos=np.array(face_rhos)
    print(f"[对称自检] 20 面 ρ_max 范围 = [{face_rhos.min():.8f}, {face_rhos.max():.8f}]°, 极差={face_rhos.ptp():.2e}° (应≈0)")

    # Step3 位移场（取 face 0 的 1/6 基本域）
    field = extract_move_field(P0, Popt, face_idx, I, J, Cs, face_select=0)
    print(f"[位移场] 单面点数={field['n_face']}, 1/6 基本域点数={field['n_sext']}")
    print(f"  m(dev) 范围 = [{field['m'].min():.4f}, {field['m'].max():.4f}]°  (中心应最大)")
    print(f"  psi(dev) 范围 = [{field['psi'].min():.4f}, {field['psi'].max():.4f}]°")

    # Step4 拟合
    coef_m, r2_m = fit_1d(field['dev'], field['m'], deg=5)
    coef_p, r2_p = fit_1d(field['dev'], field['psi'], deg=5)
    print(f"[拟合] m(dev)  R²={r2_m:.5f}  | psi(dev) R²={r2_p:.5f}")
    print(f"  m(dev) 系数(高次→低次): {np.round(coef_m,8)}")
    print(f"  psi(dev) 系数(高次→低次): {np.round(coef_p,8)}")

    # Step5 重建验证：用拟合幅度 + 实测方向
    m_fit = np.polyval(coef_m, field['dev'])
    Precon_p0=[]; Precon_v=[]
    # 对全部点做重建（用各自 dev 拟合幅度 + 自身方向）
    dev_all=np.array([math.degrees(angle(P0[k], Cs[face_idx[k]])) for k in range(len(P0))])
    m_all = np.polyval(coef_m, dev_all)
    Precon=np.empty_like(P0)
    for k in range(len(P0)):
        p=P0[k]; v=field  # placeholder
        # 重新计算该点位移方向（与 extract 同法）以避免重复存全部
        q=Popt[k]; cos_t=np.clip(np.dot(p,q),-1,1); t=np.arccos(cos_t)
        if t<1e-12:
            Precon[k]=p
        else:
            vdir=(q-cos_t*p)/math.sin(t)  # 单位切向量
            Precon[k]=exp_map(p, (m_all[k]/math.degrees(t))*vdir*math.radians(math.degrees(t)))  # 缩放幅度到拟合值
    rho_recon, _ = max_circumradius(Precon)
    print(f"[重建(拟合幅度+实测方向)] ρ_max = {rho_recon:.8f}°  | ≤1.5°? {'YES' if rho_recon<=1.5 else 'NO'}")

    # 保存 CSV
    import csv
    out="E:/毕业论文/算法/improved_points_n27.csv"
    with open(out,"w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["x","y","z","x_opt","y_opt","z_opt","face_idx","i","j","dev_deg","m_deg","psi_deg"])
        for k in range(len(P0)):
            q=Popt[k]; cos_t=np.clip(np.dot(P0[k],q),-1,1); t=np.arccos(cos_t)
            mg=math.degrees(t) if t>=1e-12 else 0.0
            # psi 仅对 sext 有，这里用全量重算代价高；CSV 只给 dev/m（m=实测幅度），psi 在 sext 子集另存
            w.writerow([P0[k,0],P0[k,1],P0[k,2],q[0],q[1],q[2],int(face_idx[k]),int(I[k]),int(J[k]),
                        dev_all[k], mg, 0.0])
    # sext 子集（含 psi）
    with open("E:/毕业论文/算法/improved_sextant_n27.csv","w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["dev_deg","m_deg","psi_deg","az_deg"])
        for d,m,p,a in zip(field['dev'],field['m'],field['psi'],field['az']):
            w.writerow([d,m,p,a])
    print(f"[保存] {out} 与 improved_sextant_n27.csv")

    # 报告汇总
    print("\n================ 汇总 ================")
    print(f"n=27 M={M}: 基线 ρ_max={rho0:.6f}° → 优化后 ρ_max={rho_opt:.6f}° → 拟合重建 ρ_max={rho_recon:.6f}°")
    print(f"Fejes Tóth 下界={lb:.6f}°  | 优化后 gap={rho_opt-lb:.6f}° ({(rho_opt-lb)/lb*100:.3f}%)")
    print(f"1/6 基本域 m(dev) R²={r2_m:.5f}, psi(dev) R²={r2_p:.5f}; 基本域点数={field['n_sext']}")

    # 出图
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        # 图B：两条 1D 剖面
        fig,ax=plt.subplots(1,2,figsize=(12,4.5))
        ax[0].scatter(field['dev'],field['m'],s=12,c='steelblue',alpha=.6,label='samples')
        xd=np.linspace(field['dev'].min(),field['dev'].max(),100)
        ax[0].plot(xd,np.polyval(coef_m,xd),'r-',label=f'fit (R²={r2_m:.4f})')
        ax[0].set_xlabel('dev (°): distance to face center'); ax[0].set_ylabel('m (°) move magnitude'); ax[0].set_title('Function ① m(dev)'); ax[0].legend()
        ax[1].scatter(field['dev'],field['psi'],s=12,c='darkgreen',alpha=.6,label='samples')
        ax[1].plot(xd,np.polyval(coef_p,xd),'r-',label=f'fit (R²={r2_p:.4f})')
        ax[1].set_xlabel('dev (°)'); ax[1].set_ylabel('ψ (°) direction'); ax[1].set_title('Function ② ψ(dev)'); ax[1].legend()
        fig.tight_layout(); fig.savefig("E:/毕业论文/算法/fig_fit_profiles.png",dpi=130)
        # 图A：quiver（dev vs az），箭头方向=psi，颜色=m
        fig2,ax2=plt.subplots(figsize=(6.5,5.5))
        ur=field['m']*np.cos(np.radians(field['psi']))   # 径向分量
        ut=field['m']*np.sin(np.radians(field['psi']))   # 角向分量
        ax2.quiver(field['az'],field['dev'],ut,ur,field['m'],cmap='plasma',angles='xy',scale_units='xy',scale=1.0)
        ax2.set_xlabel('azimuth within sextant (°)'); ax2.set_ylabel('dev (°)'); ax2.set_title('Move field on 1/6 fundamental domain\n(arrow=ψ, color=m)')
        fig2.tight_layout(); fig2.savefig("E:/毕业论文/算法/fig_move_field.png",dpi=130)
        print("[出图] fig_fit_profiles.png, fig_move_field.png")
    except Exception as e:
        print(f"[出图跳过] {e}")

if __name__=='__main__':
    main()
