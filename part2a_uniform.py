# Part 2a: the Moon as one conductive layer
import numpy as np
import matplotlib.pyplot as plt
import moon
import thermal as th
from delftide.core import PlanetaryObject, PlanetarySystem, OrbitalModel, TidalModel
from delftide.interior import ConductiveLayer, FixedTemperatureBoundary, LayeredInteriorModel
from delftide.orbital import PrescribedOrbit
from delftide.tidal import MatrixPropagatorIncompressible

R = moon.R
T_END = th.AGE * th.GYR / 1e9


def moon_body(material, T0, n_grid=30, orbit=None, tidal=False, name="Moon"):
    layer = ConductiveLayer(n_grid=n_grid, order=5, material=material,
                            top_boundary=FixedTemperatureBoundary(th.T_SURF))
    layer.thermal_model.set_initial_upper_boundary_radius(R)
    layer.thermal_model.set_uniform_initial_temperature(T0)
    body = PlanetaryObject(name=name, interior_model=LayeredInteriorModel(layers=[layer]),
                           orbital_model=orbit if orbit is not None else OrbitalModel(check_eccentricity=False),
                           tidal_model=MatrixPropagatorIncompressible(max_log_viscosity_change=0.5) if tidal else TidalModel())
    return body, layer


def profile(layer, integ, t, n_grid):
    # read the temperature from the integrator's own copy of the Moon (last body)
    seg = next(s for s in integ.ode_results if s.t[0] <= t <= s.t[-1])
    lay = seg.planetary_system.bodies[-1].interior_model.layers[0]
    r = np.linspace(0, R, n_grid + 2)[1:-1]
    return r, lay.thermal_model.get_temperature_grid(seg.sol(t))


# i. verification with constant heating
H = 1e-8                                    # W/m3, about today's lunar value
kappa = th.K_ROCK / (th.RHO * th.CP)
tau = R**2 / kappa
print("kappa = %.2e m2/s, R^2/kappa = %.1f Gyr" % (kappa, tau / th.GYR))
ver = {}
for n in (20, 41):                          # 41 nodes halves the grid spacing of 20
    body, layer = moon_body(th.rock(heating=th.constant_heating(H)), th.T_SURF, n_grid=n)
    integ = th.integrate(PlanetarySystem(bodies=[body]), 5 * tau, rtol=1e-8, atol=1e-8)
    seg = integ.ode_results[-1]
    r, T = profile(layer, integ, seg.t[-1], n)
    _, T45 = profile(layer, integ, T_END, n)          # transient profile at 4.57 Gyr
    lay = seg.planetary_system.bodies[-1].interior_model.layers[0]
    q = lay.thermal_model.compute_top_flux(seg.t[-1], seg.sol(seg.t[-1]))
    ver[n] = (r, T, T45, q)
Ta = lambda r: th.T_SURF + H * (R**2 - r**2) / (6 * th.K_ROCK)
for n, (r, T, T45, q) in ver.items():
    print("n_grid %d: max |T - T_analytical| = %.1e K, surface flux %.4f mW/m2 (HR/3 = %.4f)"
          % (n, np.max(np.abs(T - Ta(r))), q * 1e3, H * R / 3 * 1e3))
r20, r41 = ver[20][0], ver[41][0]
d_steady = np.max(np.abs(np.interp(r20, r41, ver[41][1]) - ver[20][1]))
d_trans = np.max(np.abs(np.interp(r20, r41, ver[41][2]) - ver[20][2]))
print("grid 20 vs 41: max difference %.1e K at steady state, %.1e K at 4.57 Gyr" % (d_steady, d_trans))

# ii. radiogenic heating with lunar abundances, and different conductivities
T0 = 1000.0                                 # warm, fully solid start
t_arr = np.linspace(0, T_END, 200)
runs = {}
for k in (1.0, 3.0, 10.0):
    body, layer = moon_body(th.rock(k=k), T0, n_grid=30)
    integ = th.integrate(PlanetarySystem(bodies=[body]), T_END)
    Ts = np.array([profile(layer, integ, t, 30)[1] for t in t_arr])
    runs[k] = (profile(layer, integ, 0, 30)[0], Ts)
    kap = k / (th.RHO * th.CP)
    i_hot = np.unravel_index(np.argmax(Ts), Ts.shape)
    print("k = %4.1f: kappa = %.1e, R^2/kappa = %6.1f Gyr, hottest %.0f K at r = %.0f km, t = %.2f Gyr, T_centre now %.0f K"
          % (k, kap, R**2 / kap / th.GYR, Ts[i_hot], runs[k][0][i_hot[1]] / 1e3, t_arr[i_hot[0]] / th.GYR, Ts[-1, 0]))
r = runs[3.0][0]
Tsol = th.solidus_peridotite(th.pressure_uniform(r) / 1e9)
for k, (rr, Ts) in runs.items():
    above = Ts > Tsol[None, :]
    if above.any():
        it = np.argmax(above.any(axis=1))
        frac = (rr[above[-1]]**2).sum() / (rr**2).sum() if above[-1].any() else 0
        print("   k = %4.1f: above the peridotite solidus from %.2f Gyr; today %.0f%% of the volume (inner %.0f km)"
              % (k, t_arr[it] / th.GYR, 100 * frac, rr[above[-1]].max() / 1e3 if above[-1].any() else 0))
    else:
        print("   k = %4.1f: never above the peridotite solidus" % k)
print("   T > solidus of the viscosity law (%.0f K) for k = 3 from %.2f Gyr"
      % (th.SOLIDUS, t_arr[np.argmax((runs[3.0][1] > th.SOLIDUS).any(axis=1))] / th.GYR))

# radiogenic power through time (whole Moon)
spec = th.lunar_species()
P_rad = np.array([spec.get_total_specific_heating_rate(t) for t in t_arr]) * moon.M
print("radiogenic power: %.2e W at formation, %.2e W today" % (P_rad[0], P_rad[-1]))

# tides (1): coupled run on today's orbit, to see the feedback T -> viscosity -> Im(k2) -> heating
from delftide.orbital import FrozenOrbit
body, layer = moon_body(th.rock(tidal=True), T0, n_grid=30, orbit=FrozenOrbit(a=th.A_NOW, e=th.E_NOW), tidal=True)
integ = th.integrate(PlanetarySystem(bodies=[th.earth(), body]), T_END, rtol=1e-5, atol=1e-6)
d = th.diagnose(integ, "Moon", t_arr)
Ttid = np.array([profile(layer, integ, t, 30)[1] for t in t_arr])
P_tid_now = d.tidal.total_heating
j = np.argmax(-d.tidal.k2_imag)
print("coupled, today's orbit: Im(k2) %.1e at 1 Gyr -> %.1e at %.2f Gyr (max), %.1e today; P_tid today %.2e W"
      % (d.tidal.k2_imag[np.argmin(np.abs(t_arr / th.GYR - 1))], d.tidal.k2_imag[j], t_arr[j] / th.GYR,
         d.tidal.k2_imag[-1], P_tid_now[-1]))
print("   largest tidal/radiogenic ratio %.3f; centre temperature today %.0f K (without tides %.0f K)"
      % (np.max(P_tid_now / P_rad), Ttid[-1, 0], runs[3.0][1][-1, 0]))

# tides (2): estimate along the past orbit a(t), using the temperature of the run without tides.
# Im(k2) at the orbital frequency of that time, then the eccentricity-tide formula.
# (A coupled run with PrescribedOrbit became numerically unstable after the interior passed the
#  dissipation peak, so we use this decoupled estimate instead.)
t_tab, a_tab, _ = th.orbit_history(a0_re=10.0)
law = th.viscosity_law()
r_nodes = runs[3.0][0]
edges = np.linspace(0, R, 31)
P_est, imk_est, a_t = [], [], []
for i, t in enumerate(t_arr):
    T_mid = np.interp(0.5 * (edges[:-1] + edges[1:]), r_nodes, runs[3.0][1][i])
    layers = [moon.TidalLayer("s", thickness=edges[1] - edges[0], density=th.RHO, shear_modulus=th.MU_ROCK,
                              viscosity=float(law.function(Tm)), rheology=moon.MaxwellRheology()) for Tm in T_mid]
    a_now = np.interp(t, t_tab, a_tab)
    k2 = moon.love(layers, 2 * np.pi / th.mean_motion(a_now))[0]
    imk_est.append(-k2.imag)
    a_t.append(a_now)
    P_est.append(th.eccentricity_tide_power(-k2.imag, a_now))
P_est, imk_est, a_t = map(np.array, (P_est, imk_est, a_t))
ratio = P_est / P_rad
k = np.argmax(ratio)
print("estimate along a(t): largest tidal/radiogenic ratio %.2e at %.2f Gyr (a = %.1f R_E, Im k2 = %.1e)"
      % (ratio[k], t_arr[k] / th.GYR, a_t[k] / th.R_EARTH, imk_est[k]))
for tt in (0.01, 0.1, 0.5, 1.0, 1.5, 2.0, 3.0, th.AGE / 1e9):
    i = np.argmin(np.abs(t_arr / th.GYR - tt))
    print("   t = %.2f Gyr: a = %4.1f R_E, -Im(k2) = %.1e, P_tid = %.1e W, P_rad = %.1e W"
          % (t_arr[i] / th.GYR, a_t[i] / th.R_EARTH, imk_est[i], P_est[i], P_rad[i]))
# what Im(k2) would early tides need to compete with radioactivity at a = 10 R_E?
need = P_rad[0] / th.eccentricity_tide_power(1.0, 10 * th.R_EARTH)
print("at a = 10 R_E tides equal radiogenic heating for -Im(k2) = %.1e (e = 0.055)" % need)
t_log, P_tid, P_rad_log = t_arr, P_est, P_rad
np.savez("results_part2a.npz", t_arr=t_arr, r=r, Tsol=Tsol, T_k1=runs[1.0][1], T_k3=runs[3.0][1],
         T_k10=runs[10.0][1], T_tid=Ttid, P_tid_est=P_est, P_tid_now=P_tid_now, P_rad=P_rad, imk2_est=imk_est, a=a_t)

# figure
fig, ax = plt.subplots(1, 4, figsize=(13, 3.6))
rr, T, _, _ = ver[41]
rf = np.linspace(0, R, 200)
ax[0].plot(Ta(rf), rf / 1e3, "k-", lw=4, alpha=0.3, label="analytical")
ax[0].plot(ver[20][1], ver[20][0] / 1e3, "C0o", ms=3, label="DelfTIDE, 20 nodes")
ax[0].plot(T, rr / 1e3, "C1.", ms=3, label="DelfTIDE, 41 nodes")
ax[0].set_xlabel("temperature [K]")
ax[0].set_ylabel("radius [km]")
ax[0].set_title("(a) steady state, constant H", loc="left", fontsize=10)
ax[0].legend(fontsize=7)

for t_show, c in zip([0.0, 0.5, 1.5, 3.0, th.AGE / 1e9], plt.cm.inferno(np.linspace(0.1, 0.8, 5))):
    i = np.argmin(np.abs(t_arr / th.GYR - t_show))
    ax[1].plot(runs[3.0][1][i], r / 1e3, color=c, label="%.1f Gyr" % (t_arr[i] / th.GYR))
ax[1].plot(Tsol, r / 1e3, "k--", lw=1, label="peridotite solidus")
ax[1].axvline(th.SOLIDUS, color="grey", ls=":", lw=1, label="solidus in viscosity law")
ax[1].set_xlabel("temperature [K]")
ax[1].set_title("(b) radiogenic, $k$ = 3 W/m/K", loc="left", fontsize=10)
ax[1].legend(fontsize=6, loc="lower left", framealpha=0.9)

for k, c in zip((1.0, 3.0, 10.0), ("C3", "C1", "C0")):
    kap = k / (th.RHO * th.CP)
    ax[2].plot(t_arr / th.GYR, runs[k][1][:, 0], color=c, label="$k$ = %g, $R^2/\\kappa$ = %.0f Gyr" % (k, R**2 / kap / th.GYR))
ax[2].plot(t_arr / th.GYR, Ttid[:, 0], "C1--", label="$k$ = 3, tides on today's orbit")
ax[2].axhline(Tsol[0], color="k", ls="--", lw=1)
ax[2].set_xlabel("time [Gyr]")
ax[2].set_ylabel("centre temperature [K]")
ax[2].set_title("(c) effect of diffusivity", loc="left", fontsize=10)
ax[2].legend(fontsize=7)

tg = np.maximum(t_arr, 1e-3 * th.GYR) / th.GYR
ax[3].semilogy(tg, P_rad, "k", label="radiogenic")
ax[3].semilogy(tg, P_est, "C3", label="tidal, past orbit $a(t)$ (estimate)")
ax[3].semilogy(tg, np.maximum(P_tid_now, 1e3), "C3:", label="tidal, today's orbit (coupled)")
ax[3].set_xlabel("time [Gyr]")
ax[3].set_ylabel("heating power [W]")
ax[3].set_ylim(1e3, 1e14)
ax[3].set_title("(d) tidal vs radiogenic heating", loc="left", fontsize=10)
ax[3].legend(fontsize=7, loc="lower right")
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("figures/fig4_uniform_thermal.png", dpi=200)
