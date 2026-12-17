# Part 1b iii: grid over the three parameters that matter most
import numpy as np
import matplotlib.pyplot as plt
import moon

obs = {"k2_month": moon.OBS["k2_month"], "k2_year": moon.OBS["k2_year"], "h2": moon.OBS["h2"],
       "imk2_month": moon.imk2_obs("month"), "imk2_year": moon.imk2_obs("year")}
names = list(obs)

d_lvz = np.linspace(0, 500e3, 51)
eta_lvz = np.logspace(14.5, 18.5, 49)
mu_m = np.arange(60e9, 72.1e9, 0.5e9)

import os
if os.path.exists("results_part1b_grid.npz"):
    saved = np.load("results_part1b_grid.npz")
    res = {n: saved[n] for n in names}
else:
  res = {n: np.zeros((len(mu_m), len(d_lvz), len(eta_lvz))) for n in names}
  for a, m in enumerate(mu_m):
    for i, d in enumerate(d_lvz):
        for j, e in enumerate(eta_lvz):
            o = moon.observables(moon.layered_moon(d_lvz=d, eta_lvz=e, mu_mantle=m))
            for n in names:
                res[n][a, i, j] = o[n]
  np.savez("results_part1b_grid.npz", d_lvz=d_lvz, eta_lvz=eta_lvz, mu_m=mu_m, **res)

# misfit of each observable in units of its error
z = {n: (res[n] - obs[n][0]) / obs[n][1] for n in names}
chi2 = sum(z[n]**2 for n in names)
fit_all = np.all([np.abs(z[n]) <= 1 for n in names], axis=0)      # all within 1 sigma
fit_2s = np.all([np.abs(z[n]) <= 2 for n in names], axis=0)
print("models where all five observables fit within 1 sigma:", fit_all.sum(), "of", fit_all.size)
ii2, jj2 = np.where(fit_2s.any(axis=0)); a2 = np.where(fit_2s.any(axis=(1, 2)))[0]
print("within 2 sigma: %d models, d_lvz %.0f-%.0f km, eta_lvz %.1e-%.1e Pa s, mu_mantle %.1f-%.1f GPa"
      % (fit_2s.sum(), d_lvz[ii2].min() / 1e3, d_lvz[ii2].max() / 1e3, eta_lvz[jj2].min(), eta_lvz[jj2].max(),
         mu_m[a2].min() / 1e9, mu_m[a2].max() / 1e9))
best = np.unravel_index(np.argmin(chi2), chi2.shape)
print("best fit: mu_mantle = %.1f GPa, d_lvz = %.0f km, eta_lvz = %.2e Pa s, chi2 = %.2f"
      % (mu_m[best[0]] / 1e9, d_lvz[best[1]] / 1e3, eta_lvz[best[2]], chi2[best]))
for n in names:
    print("   %-11s model %.5f obs %.5f +- %.5f" % (n, res[n][best], obs[n][0], obs[n][1]))
for a, m in enumerate(mu_m):
    ok = fit_all[a]
    if ok.any():
        ii, jj = np.where(ok)
        print("mu_m %4.1f GPa: %3d fits, d_lvz %3.0f-%3.0f km, eta_lvz %.1e-%.1e Pa s"
              % (m / 1e9, ok.sum(), d_lvz[ii].min() / 1e3, d_lvz[ii].max() / 1e3, eta_lvz[jj].min(), eta_lvz[jj].max()))
    else:
        print("mu_m %4.1f GPa: no model fits all within 1 sigma" % (m / 1e9))
ii, jj = np.where(fit_all.any(axis=0))
a_ok = np.where(fit_all.any(axis=(1, 2)))[0]
print("overall: d_lvz %.0f-%.0f km, eta_lvz %.1e-%.1e Pa s, mu_mantle %.1f-%.1f GPa"
      % (d_lvz[ii].min() / 1e3, d_lvz[ii].max() / 1e3, eta_lvz[jj].min(), eta_lvz[jj].max(),
         mu_m[a_ok].min() / 1e9, mu_m[a_ok].max() / 1e9))
np.savez("results_part1b_fit.npz", fit_all=fit_all, fit_2s=fit_2s, chi2=chi2, best=np.array(best))

# figure: misfit maps at the best mantle rigidity, plus the trade-off with mantle rigidity
a = best[0]
X, Y = np.meshgrid(np.log10(eta_lvz), d_lvz / 1e3)
labels = {"k2_month": "Re $k_2$ month", "k2_year": "Re $k_2$ year", "h2": "Re $h_2$",
          "imk2_month": "$-$Im $k_2$ month", "imk2_year": "$-$Im $k_2$ year"}
fig, ax = plt.subplots(2, 3, figsize=(12, 7.2))
ax = ax.ravel()
for k, n in enumerate(names):
    cs = ax[k].pcolormesh(X, Y, z[n][a], cmap="RdBu_r", vmin=-5, vmax=5, shading="auto")
    ax[k].contour(X, Y, np.abs(z[n][a]), levels=[1], colors="k", linewidths=1.2)
    ax[k].contour(X, Y, fit_all[a].astype(float), levels=[0.5], colors="lime", linewidths=1.5)
    ax[k].set_title("(%s) %s" % ("abcde"[k], labels[n]), loc="left", fontsize=10)
    ax[k].set_xlabel("log$_{10}$ LVZ viscosity [Pa s]")
    ax[k].set_ylabel("LVZ thickness [km]")
cb = fig.colorbar(cs, ax=ax[2], pad=0.02)
cb.set_label("(model $-$ obs) / $\\sigma_{obs}$")
# trade-off between LVZ thickness and mantle rigidity (any LVZ viscosity)
XM, YM = np.meshgrid(mu_m / 1e9, d_lvz / 1e3)
any1 = fit_all.any(axis=2).T.astype(float)
any2 = fit_2s.any(axis=2).T.astype(float)
ax[5].contourf(XM, YM, any2, levels=[0.5, 1.5], colors=["0.8"])
ax[5].contourf(XM, YM, any1, levels=[0.5, 1.5], colors=["C2"])
chi_min = chi2.min(axis=2).T
c = ax[5].contour(XM, YM, chi_min, levels=[2, 5, 10, 20], colors="k", linewidths=0.8)
ax[5].clabel(c, fontsize=7, fmt="%g")
ax[5].plot(mu_m[best[0]] / 1e9, d_lvz[best[1]] / 1e3, "r*", ms=11)
ax[5].plot([], [], "s", color="C2", label="all within 1$\\sigma$")
ax[5].plot([], [], "s", color="0.8", label="all within 2$\\sigma$")
ax[5].plot([], [], "k-", lw=0.8, label="min. $\\chi^2$ over viscosity")
ax[5].plot([], [], "r*", label="best fit")
ax[5].set_ylim(100, 400)
ax[5].legend(fontsize=7, loc="upper left")
ax[5].set_xlabel("mantle rigidity [GPa]")
ax[5].set_ylabel("LVZ thickness [km]")
ax[5].set_title("(f) trade-off, any LVZ viscosity", loc="left", fontsize=10)
for k in range(6):
    ax[k].grid(alpha=0.3)
fig.suptitle("(a)-(e): mantle rigidity %.1f GPa, black line = within 1$\\sigma$, green = all five within 1$\\sigma$"
             % (mu_m[a] / 1e9), fontsize=10)
fig.tight_layout()
fig.savefig("figures/fig3_grid.png", dpi=200)

# extra check: the LVZ rigidity was fixed at 35 GPa; how does the best fit move for 20 and 50 GPa?
for mu_l in (20e9, 50e9):
    best_c = None
    for d in d_lvz:
        for e in eta_lvz:
            o = moon.observables(moon.layered_moon(d_lvz=d, eta_lvz=e, mu_mantle=mu_m[best[0]], mu_lvz=mu_l))
            c = sum(((o[n] - obs[n][0]) / obs[n][1])**2 for n in names)
            if best_c is None or c < best_c[0]:
                best_c = (c, d, e)
    print("LVZ rigidity %.0f GPa: best d_lvz = %.0f km, eta_lvz = %.1e Pa s, chi2 = %.2f"
          % (mu_l / 1e9, best_c[1] / 1e3, best_c[2], best_c[0]))
