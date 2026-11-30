import sys, os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["mathtext.fontset"]="cm"
OUT=sys.argv[1]
E={
"H_eff": r"$H_{\mathrm{eff}}=\frac{\Omega}{2}\,\sigma_x-\frac{i\gamma}{2}\,|e\rangle\langle e|$",
"lambda_pm": r"$\lambda_{\pm}=-\frac{i\gamma}{4}\pm\frac{1}{2}\sqrt{\Omega^{2}-\gamma^{2}/4}$",
"ep_cond": r"$\gamma_{\mathrm{EP}}=2\,\Omega$",
"H_chain_nn": r"$H=J\sum_{i=1}^{n-1}X_iX_{i+1}+h\sum_i Z_i+u_k X_1$",
"L_multi": r"$L_i=\sqrt{\kappa_i}\,\sigma_-^{(i)}$",
}
for k,s in E.items():
    fig=plt.figure(figsize=(0.01,0.01)); fig.text(0,0,s,fontsize=30,color="#1a1a1a")
    fig.savefig(os.path.join(OUT,k+".png"),dpi=300,transparent=True,bbox_inches="tight",pad_inches=0.04); plt.close(fig)
