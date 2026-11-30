import sys, os, json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["mathtext.fontset"]="cm"
OUT=sys.argv[1]
E={
"rc_state": r"$\mathbf{x}(t)=f\,\left(\mathbf{x}(t-1),\,u(t)\right)$",
"rc_readout": r"$\hat{y}(t)=\sum_{i=1}^{K}W_i\,x_i(t)$",
"rc_ridge": r"$\mathbf{W}^{T}=\mathbf{y}\,X^{T}\left(XX^{T}+\lambda I\right)^{-1}$",
"lindblad": r"$\dot{\rho}=-i\left[H_0+u_k H_{\mathrm{in}},\,\rho\right]+\sum_j \kappa_j\left(L_j\rho L_j^{\dagger}-\frac{1}{2}\{L_j^{\dagger}L_j,\rho\}\right)$",
"features": r"$x_i(t_k)=\mathrm{Tr}\left[O_i\,\rho(t_k)\right]$",
"target": r"$z_{\mathbf{d}}(t)=\prod_{i}\,\tilde{P}_{d_i}\left(u(t-i)\right),\qquad D=\sum_i d_i$",
"capacity": r"$C[z]=1-\frac{\langle(z-\hat{z})^2\rangle_T}{\langle z^2\rangle_T}$",
"total": r"$C_{\mathrm{tot}}=\sum_{\mathbf{d}}C[z_{\mathbf{d}}]\ \leq\ K$",
"noise": r"$\mathbb{E}\left[C_{\mathrm{noise}}\right]\approx\frac{K}{T}\quad\Rightarrow\quad \sum_{\mathrm{targets}} C_{\mathrm{noise}}\approx N_{\mathrm{targets}}\,\frac{K}{T}$",
"H_qubit": r"$H=u_k\,\sigma_x,\qquad L=\sqrt{\kappa}\,\sigma_-$",
"H_cavity": r"$H=u_k\,(a+a^{\dagger}),\qquad L=\sqrt{\kappa}\,a$",
"H_chain": r"$H=J\sum_{\langle ij\rangle}X_iX_j+h\sum_i Z_i+u_k X_1$",
"parity": r"$u\rightarrow-u:\quad \rho\rightarrow\Pi\,\rho\,\Pi\quad\Rightarrow\quad P_n(-u)=P_n(u)$",
}
sizes={}
for k,s in E.items():
    fig=plt.figure(figsize=(0.01,0.01)); fig.text(0,0,s,fontsize=30,color="#1a1a1a")
    p=os.path.join(OUT,k+".png"); fig.savefig(p,dpi=300,transparent=True,bbox_inches="tight",pad_inches=0.04); plt.close(fig)
    from PIL import Image; w,h=Image.open(p).size; sizes[k]=[w,h]
json.dump(sizes,open(os.path.join(OUT,"sizes.json"),"w")); print(sizes)
