import sys, os, json, time
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(),"test_scripts"))
import numpy as np, qutip as qt
from utilities.generate import generate_mackey_glass
from test_QRC import create_qubit, create_fock, create_linear, create_multiqubit
OUT=sys.argv[1]
data = generate_mackey_glass(1000, tau=17, dt=1); f=750; tr, te = data[:f], data[f:]
chain=lambda delay=1: create_multiqubit(np.array([[0,1,0],[1,0,1],[0,1,0]]),[2.7]*3,delay=delay)
tri=lambda delay=1: create_multiqubit(np.array([[0,1,1],[1,0,1],[1,1,0]]),[2.7]*3,delay=delay)
makers={"qubit":create_qubit,"cavity":create_fock,"chain":chain,"triangle":tri,"linear":create_linear}
delays=list(range(1,22)); res={"delays":delays}
t=time.time()
for name,mk in makers.items():
    r=mk(); Ftr=r.simulate_data(tr,True); Fte=r.simulate_data(te,False)
    errs=[]
    for d in delays:
        r=mk(delay=d); r.simulate_data=lambda data,is_train,**k: Ftr if is_train else Fte
        r.train(tr); _,e=r.test(te); errs.append(float(e))
    res[name]=errs; print(name, [round(x,3) for x in errs[:3]], round(time.time()-t))
res["persistence"]=[float(np.sqrt(np.mean((te[19:len(te)-d]-te[19+d:])**2))/np.std(te[19+d:])) for d in delays]
json.dump(res,open(os.path.join(OUT,"delay_sweep.json"),"w"),indent=1)
# labeled dynamics for qubit & cavity
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"Arial","font.size":13})
for name,mk,labels in [("qubit",create_qubit,[r"$\langle\sigma_z\rangle$",r"$\langle\sigma_y\rangle$"]),
                       ("cavity",create_fock,[f"$P_{n}$" for n in range(8)])]:
    r=mk(); times,ex,edges=r.simulate_window_dynamics(tr[:20])
    fig,ax=plt.subplots(figsize=(6.4,3.6))
    for i,tr_ in enumerate(ex):
        if name=="cavity" and i>2: lab=None if i>3 else r"$P_{n\geq3}$"; ax.plot(times,tr_,color="0.6",lw=1.5,label=lab); continue
        ax.plot(times,tr_,lw=2.5,label=labels[i])
    for e in edges: ax.axvline(e,color="0.85",lw=0.6,zorder=0)
    ax.set_xlabel("time (20 input pulses)"); ax.set_ylabel("expectation value")
    ax.spines[["top","right"]].set_visible(False); ax.legend(frameon=False,ncol=4 if name=="cavity" else 2,loc="upper center",bbox_to_anchor=(0.5,1.15))
    fig.tight_layout(); fig.savefig(os.path.join(OUT,f"dyn_{name}.png"),dpi=250); plt.close(fig)
    print(name,"final",np.round(ex[:,-1],3))
