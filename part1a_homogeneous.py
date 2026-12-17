# Part 1a: homogeneous Moon, elastic and viscoelastic Love numbers
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq
import moon
from moon import TidalLayer, MaxwellRheology, AndradeRheology, ElasticRheology

R, RHO, g = moon.R, moon.RHO_MEAN, moon.G_SURF
ANDRADE = dict(zeta=1.0, n=0.3)      # typical Andrade values


def uniform(mu, eta=None, rheology=None):
    if rheology is None:
        rheology = ElasticRheology() if eta is None else MaxwellRheology()
    return [TidalLayer("moon", thickness=R, density=RHO, shear_modulus=mu,
                       viscosity=eta if eta is not None else 1e30, rheology=rheology)]


def analytic(mu):
    # homogeneous incompressible sphere
    a = 1 + 19 * mu / (2 * RHO * g * R)
    return 1.5 / a, 2.5 / a


# i. verification: elastic body
mus = np.logspace(9, 11.5, 30)
k_num = np.array([moon.love(uniform(m), moon.P_MONTH)[0].real for m in mus])
h_num = np.array([moon.love(uniform(m), moon.P_MONTH)[1].real for m in mus])
k_an, h_an = analytic(mus)
err_k = np.abs(k_num / k_an - 1)
err_h = np.abs(h_num / h_an - 1)
print("max relative error elastic k2: %.1e, h2: %.1e" % (err_k.max(), err_h.max()))

# i. verification: fluid limit, Maxwell body with omega -> 0
mu0, eta0 = 65e9, 1e20
periods = np.logspace(0, 11, 45) * moon.DAY
k_f = np.array([moon.love(uniform(mu0, eta0), P)[0] for P in periods])
h_f = np.array([moon.love(uniform(mu0, eta0), P)[1] for P in periods])
print("longest period: k2 = %.5f, h2 = %.5f (fluid limit 1.5, 2.5)" % (k_f[-1].real, h_f[-1].real))
tau = eta0 / mu0

# ii. which rigidity matches the monthly Re(k2)?
k_obs = moon.OBS["k2_month"][0]
mu_fit = brentq(lambda m: analytic(m)[0] - k_obs, 1e9, 1e12)
print("elastic rigidity for k2 = %.5f: mu = %.1f GPa" % (k_obs, mu_fit / 1e9))

# Im(k2) over viscosity for Maxwell and Andrade at both periods
etas = np.logspace(8, 26, 250)
imk = {}
for name, rh in [("Maxwell", MaxwellRheology()), ("Andrade", AndradeRheology(**ANDRADE))]:
    for per, P in [("month", moon.P_MONTH), ("year", moon.P_YEAR)]:
        imk[name, per] = np.array([-moon.love(uniform(mu_fit, e, rh), P)[0].imag for e in etas])

# fit rigidity and viscosity together to the monthly Re(k2) and Im(k2),
# then see what each model predicts for the yearly period
from scipy.optimize import least_squares
im_m = moon.imk2_obs("month")[0]
fits = {}
for name, rh in [("Maxwell", MaxwellRheology()), ("Andrade", AndradeRheology(**ANDRADE))]:
    def misfit(x):
        km = moon.love(uniform(10**x[0], 10**x[1], rh), moon.P_MONTH)[0]
        return [km.real / k_obs - 1, -km.imag / im_m - 1]
    fits[name] = []
    sol = least_squares(misfit, [np.log10(mu_fit), 18.0], bounds=([9.5, 12.0], [11.5, 25.0]), xtol=1e-12)
    x = sol.x
    if max(abs(np.array(misfit(x)))) < 1e-6:
        mu, eta = 10**x[0], 10**x[1]
        km = moon.love(uniform(mu, eta, rh), moon.P_MONTH)[0]
        ky = moon.love(uniform(mu, eta, rh), moon.P_YEAR)[0]
        fits[name].append((mu, eta, km, ky))
        print("%s: mu = %.1f GPa, eta = %.2e Pa s -> month k2 = %.4f Q = %.1f | year k2 = %.4f Q = %.1f"
              % (name, mu / 1e9, eta, km.real, abs(km) / -km.imag, ky.real, abs(ky) / -ky.imag))
# low-viscosity branch of a uniform Maxwell Moon at the fitted rigidity
le = np.log10(etas)
vals = imk["Maxwell", "month"] - im_m
for i in range(len(le) - 1):
    if vals[i] * vals[i + 1] < 0 and le[i] < 14:
        eta_low = 10 ** brentq(lambda x: -moon.love(uniform(mu_fit, 10**x), moon.P_MONTH)[0].imag - im_m, le[i], le[i + 1])
        k_low = moon.love(uniform(mu_fit, eta_low), moon.P_MONTH)[0]
        print("Maxwell low-viscosity branch: eta = %.2e Pa s gives Re(k2) = %.3f" % (eta_low, k_low.real))

# figure
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
ax[0].loglog(mus / 1e9, k_an, "k-", lw=3, alpha=0.3, label="$k_2$ analytical")
ax[0].loglog(mus / 1e9, k_num, "C0o", ms=3, label="$k_2$ DelfTIDE")
ax[0].loglog(mus / 1e9, h_an, "k-", lw=3, alpha=0.3)
ax[0].loglog(mus / 1e9, h_num, "C1s", ms=3, label="$h_2$ DelfTIDE")
ax[0].axvline(mu_fit / 1e9, color="grey", ls=":")
ax[0].set_xlabel("rigidity $\\mu$ [GPa]")
ax[0].set_ylabel("elastic Love number")
ax[0].set_title("(a) elastic homogeneous Moon", loc="left", fontsize=10)
ax[0].legend(fontsize=8, loc="lower left")
ins = ax[0].inset_axes([0.6, 0.62, 0.36, 0.3])
ins.loglog(mus / 1e9, err_k + 1e-17, "C0", mus / 1e9, err_h + 1e-17, "C1")
ins.set_title("rel. error", fontsize=7)
ins.tick_params(labelsize=6)

ax[1].semilogx(periods / tau, k_f.real, "C0", label="Re $k_2$")
ax[1].semilogx(periods / tau, h_f.real, "C1", label="Re $h_2$")
ax[1].axhline(1.5, color="C0", ls="--", lw=1)
ax[1].axhline(2.5, color="C1", ls="--", lw=1)
ax[1].set_xlabel("forcing period / Maxwell time $\\eta/\\mu$")
ax[1].set_ylabel("Love number")
ax[1].set_title("(b) fluid limit ($\\omega \\to 0$)", loc="left", fontsize=10)
ax[1].legend(fontsize=8)

for (name, per), ls in zip(imk, ["-", "--", "-", "--"]):
    c = "C0" if name == "Maxwell" else "C3"
    ax[2].loglog(etas, imk[name, per], color=c, ls=ls, label="%s, %sly" % (name, per))
for per, c in [("month", "k"), ("year", "grey")]:
    v, e = moon.imk2_obs(per)
    ax[2].axhspan(v - e, v + e, color=c, alpha=0.25, lw=0)
ax[2].set_ylim(1e-6, 1)
ax[2].set_xlabel("viscosity $\\eta$ [Pa s]")
ax[2].set_ylabel("$-$Im($k_2$)")
ax[2].set_title("(c) dissipation, $\\mu$ = %.0f GPa" % (mu_fit / 1e9), loc="left", fontsize=10)
for name, c in [("Maxwell", "C0"), ("Andrade", "C3")]:
    for f in fits[name]:
        ax[2].plot(f[1], -f[2].imag, "o", color=c, mec="k", ms=5)
ax[2].legend(fontsize=7, title="dots: fit to monthly data", title_fontsize=7)
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("figures/fig1_homogeneous.png", dpi=200)

np.savez("results_part1a.npz", mu_fit=mu_fit, err_k=err_k.max(), err_h=err_h.max(),
         k_long=k_f[-1].real, h_long=h_f[-1].real,
         fits=np.array([(n, f[0], f[1], f[2].real, abs(f[2]) / -f[2].imag, f[3].real, abs(f[3]) / -f[3].imag)
                        for n in fits for f in fits[n]], dtype=object))
