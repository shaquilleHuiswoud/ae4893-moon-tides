# Part 1b i-ii: layered Moon and one-at-a-time sensitivity
import numpy as np
import matplotlib.pyplot as plt
import moon

# i. reference model
p = moon.REF
rho_c, rho_m = moon.densities(p)
print("reference model: core %.0f km, rho_core = %.0f, rho_mantle = %.0f kg/m3" % (p["r_core"] / 1e3, rho_c, rho_m))
core_frac = rho_c * moon.shell_volume(0, p["r_core"]) / moon.M
print("core mass fraction %.2f %%" % (100 * core_frac))
ref = moon.observables(moon.layered_moon())
for k, v in ref.items():
    print("  %-11s %.5f" % (k, v))

# observed values and errors in the same units
obs = {"k2_month": moon.OBS["k2_month"], "k2_year": moon.OBS["k2_year"], "h2": moon.OBS["h2"],
       "imk2_month": moon.imk2_obs("month"), "imk2_year": moon.imk2_obs("year")}

# ii. vary one parameter at a time over a realistic range
ranges = {
    "r_core": (np.linspace(200e3, 400e3, 21), 1e-3, "core radius [km]"),
    "d_lvz": (np.linspace(0, 400e3, 21), 1e-3, "LVZ thickness [km]"),
    "eta_lvz": (np.logspace(14, 19, 26), 1, "LVZ viscosity [Pa s]"),
    "mu_lvz": (np.linspace(5e9, 65e9, 21), 1e-9, "LVZ rigidity [GPa]"),
    "mu_mantle": (np.linspace(55e9, 80e9, 21), 1e-9, "mantle rigidity [GPa]"),
    "eta_mantle": (np.logspace(19, 26, 22), 1, "mantle viscosity [Pa s]"),
    "d_crust": (np.linspace(30e3, 50e3, 11), 1e-3, "crust thickness [km]"),
    "mu_crust": (np.linspace(15e9, 40e9, 11), 1e-9, "crust rigidity [GPa]"),
}
names = list(obs)
labels = {"k2_month": "Re $k_2$ month", "k2_year": "Re $k_2$ year", "h2": "Re $h_2$",
          "imk2_month": "$-$Im $k_2$ month", "imk2_year": "$-$Im $k_2$ year"}
out = {}
for par, (vals, scale, lab) in ranges.items():
    res = {n: [] for n in names}
    for v in vals:
        o = moon.observables(moon.layered_moon(**{par: v}))
        for n in names:
            res[n].append(o[n])
    out[par] = {n: np.array(res[n]) for n in names}

# spread of each observable over each range, in units of the observation error
spread = np.array([[np.ptp(out[par][n]) / obs[n][1] for n in names] for par in ranges])
print("\nspread over the range / observation error")
print("%-11s" % "" + "".join("%12s" % n for n in names))
for par, row in zip(ranges, spread):
    print("%-11s" % par + "".join("%12.1f" % x for x in row))

# figure: one row per observable is too big, so show the 4 parameters that matter
# most as curves, and the spread of all parameters as a table-like bar plot
fig = plt.figure(figsize=(12, 6.6))
gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.05])
show = ["d_lvz", "eta_lvz", "mu_lvz", "mu_mantle"]
colors = {"k2_month": "C0", "k2_year": "C9", "h2": "C1", "imk2_month": "C3", "imk2_year": "C6"}
for i, par in enumerate(show):
    vals, scale, lab = ranges[par]
    ax = fig.add_subplot(gs[0, i])
    for n in names:
        # plot (model - observed) / error so all observables share one axis
        ax.plot(vals * scale, (out[par][n] - obs[n][0]) / obs[n][1], color=colors[n], label=labels[n])
    ax.axhspan(-1, 1, color="grey", alpha=0.2, lw=0)
    ax.axvline(p[par] * scale, color="k", ls=":", lw=1)
    if par.startswith("eta"):
        ax.set_xscale("log")
    ax.set_ylim(-8, 8)
    ax.set_xlabel(lab)
    if i == 0:
        ax.set_ylabel("(model $-$ obs) / $\\sigma_{obs}$")
    ax.set_title("(%s)" % "abcd"[i], loc="left", fontsize=10)
    ax.grid(alpha=0.3)
fig.axes[0].legend(fontsize=7, loc="lower right")

ax = fig.add_subplot(gs[1, :])
x = np.arange(len(ranges))
w = 0.16
for j, n in enumerate(names):
    ax.bar(x + (j - 2) * w, spread[:, j], w, color=colors[n], label=labels[n])
ax.axhline(1, color="k", lw=1, ls="--")
ax.set_yscale("log")
ax.set_xticks(x)
ax.set_xticklabels([ranges[k][2].replace(" [", "\n[") for k in ranges], fontsize=8)
ax.set_ylabel("spread over range / $\\sigma_{obs}$")
ax.set_title("(e) change of each observable when one parameter is varied over its range", loc="left", fontsize=10)
ax.legend(fontsize=7, ncol=5, loc="upper right")
ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig("figures/fig2_sensitivity.png", dpi=200)
np.savez("results_part1b_sens.npz", spread=spread, params=list(ranges), names=names)
