# Part 2b: layered Moon (liquid core + convecting mantle below a conductive lid),
# its thermal evolution and its tidal response at a few epochs
import numpy as np
import matplotlib.pyplot as plt
import moon
import thermal as th
from delftide.core import PlanetaryObject, PlanetarySystem, OrbitalModel, TidalModel
from delftide.interior import ConductiveLayer, FixedTemperatureBoundary, LayeredInteriorModel, InviscidCoreLayer
from delftide.orbital import PrescribedOrbit
from delftide.tidal import MatrixPropagatorIncompressible
from moon import TidalLayer, LiquidRheology, MaxwellRheology

R = moon.R
T_END = th.AGE * th.GYR / 1e9
P = moon.REF
rho_c, rho_m = moon.densities(P)
r_c = P["r_core"]
r_moho = R - P["d_crust"]
M_MANTLE = rho_m * moon.shell_volume(r_c, r_moho)
M_CRUST = P["rho_crust"] * moon.shell_volume(r_moho, R)
MU_MANTLE = 66.5e9                         # best fit from Part 1b

# hpe: bulk HPE relative to Taylor (1982), 0.6 is about Earth-like (20 ppb U)
# f_crust: fraction of the bulk heat-producing elements (HPE) that sits in the crust
RUNS = {
    "reference":    dict(T0=1750.0, hpe=1.0, f_crust=0.5, T_sol=1750.0, eta_sol=1e19),
    "cold start":   dict(T0=1000.0, hpe=1.0, f_crust=0.5, T_sol=1750.0, eta_sol=1e19),
    "HPE in mantle": dict(T0=1750.0, hpe=1.0, f_crust=0.0, T_sol=1750.0, eta_sol=1e19),
    "low HPE":      dict(T0=1750.0, hpe=0.6, f_crust=0.5, T_sol=1750.0, eta_sol=1e19),
    "very low HPE": dict(T0=1750.0, hpe=0.4, f_crust=0.5, T_sol=1750.0, eta_sol=1e19),
    "low solidus":  dict(T0=1600.0, hpe=1.0, f_crust=0.5, T_sol=1600.0, eta_sol=1e19),
    "stiff mantle": dict(T0=1750.0, hpe=1.0, f_crust=0.5, T_sol=1750.0, eta_sol=1e20),
}


def build(T0, hpe, f_crust, T_sol, eta_sol):
    # liquid core (no heat flow), convecting mantle, conductive crust with part of the HPE
    core = InviscidCoreLayer(density=rho_c)
    core.thermal_model.set_initial_upper_boundary_radius(r_c)
    s_mantle = hpe * (1 - f_crust) * moon.M / M_MANTLE
    s_crust = hpe * f_crust * moon.M / M_CRUST
    mat = th.rock(rho=rho_m, tidal=True, T_sol=T_sol, eta_sol=eta_sol, heating=th.lunar_species(scale=s_mantle))
    mantle = ConductiveLayer(n_grid=40, order=5, material=mat)
    mantle.thermal_model.set_initial_upper_boundary_radius(r_moho)
    mantle.thermal_model.set_uniform_initial_temperature(T0)
    mantle.thermal_model.allow_convection(elastic_conductive_layer=True)
    cmat = th.rock(rho=P["rho_crust"], tidal=True, T_sol=T_sol, eta_sol=eta_sol, heating=th.lunar_species(scale=s_crust))
    crust = ConductiveLayer(n_grid=8, order=5, material=cmat, top_boundary=FixedTemperatureBoundary(th.T_SURF))
    crust.thermal_model.set_initial_upper_boundary_radius(R)
    crust.thermal_model.set_linear_initial_temperature(T0, th.T_SURF)
    body = PlanetaryObject(name="Moon", interior_model=LayeredInteriorModel(layers=[core, mantle, crust]),
                           orbital_model=OrbitalModel(check_eccentricity=False), tidal_model=TidalModel())
    return PlanetarySystem(bodies=[body])


def mantle_layers(r, eta, n_sub=80):
    # Love numbers today's way (Part 1 structure), with the viscosity from the evolution model
    ok = np.isfinite(eta) & (r > r_c)
    rr, ee = r[ok], eta[ok]
    edges = np.linspace(r_c, R, n_sub + 1)
    layers = [TidalLayer("core", thickness=r_c, density=rho_c, rheology=LiquidRheology())]
    for a, b in zip(edges[:-1], edges[1:]):
        mid = 0.5 * (a + b)
        e = 10 ** np.interp(mid, rr, np.log10(ee))
        crust = mid > r_moho
        layers.append(TidalLayer("s", thickness=b - a, density=P["rho_crust"] if crust else rho_m,
                                 shear_modulus=P["mu_crust"] if crust else MU_MANTLE,
                                 viscosity=e, rheology=MaxwellRheology()))
    return layers


def tidal_response(r, eta):
    return moon.observables(mantle_layers(r, eta))


t_arr = np.unique(np.concatenate([np.logspace(np.log10(1e-3), np.log10(1.0), 25), np.linspace(1.0, th.AGE / 1e9, 40)])) * th.GYR
EPOCHS = [1.0, 3.0, th.AGE / 1e9]
results = {}
for name, cfg in RUNS.items():
    system = build(**cfg)
    integ = th.integrate(system, T_END)
    d = th.diagnose(integ, "Moon", t_arr, n_r=300)
    r = d.interior.radius if np.ndim(d.interior.radius) == 2 else np.tile(d.interior.radius, (len(t_arr), 1))
    T, eta = d.interior.temperature, d.interior.viscosity
    # melt fraction from the viscosity law's definition (T above the solidus, linear to the liquidus)
    phi = np.clip((T - cfg["T_sol"]) / th.MELT_RANGE, 0, 1)
    # temperature at the base of the mantle, lid base radius, surface heat flow
    T_cmb = np.array([T[i][np.isfinite(T[i]) & (r[i] > r_c)][0] for i in range(len(t_arr))])
    lid = np.array([np.array(d.interior.layer_boundaries[i], dtype=float)[1] for i in range(len(t_arr))])
    q = []
    for t in t_arr:
        seg = next(s for s in integ.ode_results if s.t[0] <= t <= s.t[-1])
        top = seg.planetary_system.bodies[-1].interior_model.layers[-1]
        q.append(top.thermal_model.compute_top_flux(t, seg.sol(t)))
    q = np.array(q)
    tid = {}
    for ep in EPOCHS:
        i = np.argmin(np.abs(t_arr / th.GYR - ep))
        tid[ep] = tidal_response(r[i], eta[i])
    # tidal heating estimate along the past orbit (as in Part 2a), from this run's viscosity
    t_tab, a_tab, _ = th.orbit_history(a0_re=10.0)
    P_tid = []
    for i, t in enumerate(t_arr):
        a_now = np.interp(t, t_tab, a_tab)
        k2 = moon.love(mantle_layers(r[i], eta[i], n_sub=40), 2 * np.pi / th.mean_motion(a_now))[0]
        P_tid.append(th.eccentricity_tide_power(-k2.imag, a_now))
    P_tid = np.array(P_tid)
    results[name] = dict(r=r, T=T, eta=eta, phi=phi, T_cmb=T_cmb, lid=lid, q=q, tid=tid, P_tid=P_tid)
    print("%-11s: T_cmb today %.0f K (max %.0f K at %.2f Gyr), lid %.0f km thick, q today %.1f mW/m2, "
          "min viscosity today %.1e Pa s, max melt %.2f"
          % (name, T_cmb[-1], T_cmb.max(), t_arr[np.argmax(T_cmb)] / th.GYR, (R - lid[-1]) / 1e3,
             q[-1] * 1e3, np.nanmin(eta[-1]), np.nanmax(phi[-1]) if np.isfinite(phi[-1]).any() else 0.0))
    for ep in EPOCHS:
        o = tid[ep]
        print("      %.2f Gyr: k2 month %.4f year %.4f | -Im k2 month %.2e year %.2e | h2 %.4f"
              % (ep, o["k2_month"], o["k2_year"], o["imk2_month"], o["imk2_year"], o["h2"]))
    rad = np.array([th.lunar_species(scale=cfg["hpe"]).get_total_specific_heating_rate(t) for t in t_arr]) * moon.M
    ratio = P_tid / rad
    j = np.argmax(ratio)
    above = t_arr[ratio > 1]
    print("      tides (estimate on a(t)): largest tidal/radiogenic ratio %.2e at %.1f Myr (a = %.1f R_E); tides > radiogenic until %s"
          % (ratio[j], t_arr[j] / th.MYR, np.interp(t_arr[j], t_tab, a_tab) / th.R_EARTH,
             "%.1f Myr" % (above.max() / th.MYR) if len(above) else "never"))
    results[name]["P_rad"] = rad

np.save("results_part2b.npy", {k: {kk: vv for kk, vv in v.items()} for k, v in results.items()}, allow_pickle=True)

# figures
cols = {"reference": "k", "cold start": "C0", "HPE in mantle": "C4", "low HPE": "C2", "very low HPE": "C5", "low solidus": "C3", "stiff mantle": "C1"}
fig, ax = plt.subplots(1, 4, figsize=(13, 3.6))
ref = results["reference"]
im = ax[0].pcolormesh(t_arr / th.GYR, ref["r"][0] / 1e3, ref["T"].T, shading="auto", cmap="inferno")
ax[0].plot(t_arr / th.GYR, ref["lid"] / 1e3, "c-", lw=1.5, label="base of lid")
ax[0].axhline(r_c / 1e3, color="w", lw=1)
ax[0].set_xscale("log")
ax[0].set_xlabel("time [Gyr]")
ax[0].set_ylabel("radius [km]")
ax[0].set_title("(a) reference run, temperature", loc="left", fontsize=10)
ax[0].legend(fontsize=7, loc="lower left")
fig.colorbar(im, ax=ax[0], label="T [K]")
for name, res in results.items():
    ls = "-"
    ax[1].plot(t_arr / th.GYR, res["T_cmb"], color=cols[name], ls=ls, label=name)
    ax[2].plot(t_arr / th.GYR, (R - res["lid"]) / 1e3, color=cols[name], ls=ls)
    ax[3].plot(t_arr / th.GYR, res["q"] * 1e3, color=cols[name], ls=ls)
ax[1].axhspan(1573, 1743, color="grey", alpha=0.25, lw=0, label="Mallik et al. 2019")
ax[1].set_ylabel("T at base of mantle [K]")
ax[1].set_title("(b) core-mantle boundary", loc="left", fontsize=10)
ax[1].legend(fontsize=7)
ax[2].set_ylabel("lid thickness [km]")
ax[2].set_title("(c) conductive lid", loc="left", fontsize=10)
ax[3].axhspan(16, 21, color="grey", alpha=0.25, lw=0, label="Apollo 15/17")
ax[3].set_ylabel("surface heat flow [mW/m$^2$]")
ax[3].set_title("(d) heat flow", loc="left", fontsize=10)
ax[3].legend(fontsize=7)
for a in ax[1:]:
    a.set_xlabel("time [Gyr]")
    a.set_xscale("log")
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("figures/fig5_layered_evolution.png", dpi=200)

# tidal response at the epochs, compared with today's observations
obs = {"k2_month": moon.OBS["k2_month"], "k2_year": moon.OBS["k2_year"],
       "imk2_month": moon.imk2_obs("month"), "imk2_year": moon.imk2_obs("year")}
labels = {"k2_month": "Re $k_2$ month", "k2_year": "Re $k_2$ year", "imk2_month": "$-$Im $k_2$ month", "imk2_year": "$-$Im $k_2$ year"}
fig, ax = plt.subplots(1, 5, figsize=(13, 3.4), gridspec_kw={"width_ratios": [1.2, 1, 1, 1, 1]})
for name, res in results.items():
    ax[0].semilogx(res["eta"][-1], res["r"][-1] / 1e3, color=cols[name], label=name)
ax[0].axhspan(r_c / 1e3, (r_c + 240e3) / 1e3, color="C2", alpha=0.15, lw=0, label="LVZ from Part 1")
ax[0].set_xlim(1e14, 1e29)
ax[0].set_ylim(0, R / 1e3)
ax[0].set_xlabel("viscosity today [Pa s]")
ax[0].set_ylabel("radius [km]")
ax[0].set_title("(a)", loc="left", fontsize=10)
ax[0].legend(fontsize=6)
for k, n in enumerate(obs):
    a = ax[k + 1]
    v, e = obs[n]
    a.axhspan(v - e, v + e, color="grey", alpha=0.3, lw=0)
    for name, res in results.items():
        a.plot(EPOCHS, [res["tid"][ep][n] for ep in EPOCHS], "o-", color=cols[name], ms=4,
               ls="-")
    if n.startswith("imk2"):
        a.set_yscale("log")
    a.set_xlabel("time [Gyr]")
    a.set_title("(%s) %s" % ("bcde"[k], labels[n]), loc="left", fontsize=10)
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("figures/fig6_tidal_through_time.png", dpi=200)
