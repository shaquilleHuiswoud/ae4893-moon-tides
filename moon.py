# shared constants, observations and model builders for the Moon
import numpy as np
from delftide.tidal.matrix_propagator_incompressible_machinery import (
    TidalInterior, TidalLayer, TidalResponse, LiquidRheology)
from delftide.interior import MaxwellRheology, AndradeRheology, ElasticRheology

G = 6.6743e-11
R = 1737.15e3                       # mean radius [m]
M = 4902.80008e9 / G                # mass from GM [kg]
RHO_MEAN = M / (4 / 3 * np.pi * R**3)
G_SURF = G * M / R**2
DAY = 86400.0
YEAR = 365.25 * DAY

# observations
P_MONTH = 27.212 * DAY              # monthly tidal period (Goossens et al. 2024)
P_YEAR = 365.26 * DAY               # yearly tidal period
OBS = {
    "k2_month": (0.024053, 0.00022),   # Goossens et al. 2024
    "Q_month": (36.73, 3.519),
    "k2_year": (0.025909, 0.00070),
    "Q_year": (53.09, 13.53),
    "h2": (0.0387, 0.0025),            # Thor et al. 2021
}
MOI_SOLID = 0.392728                # solid Moon, Williams et al. 2014
R_MOI = 1738.0e3                    # radius used to normalise that MoI


def imk2_obs(name):
    # -Im(k2) = |k2| / Q, with the error from both values
    k, dk = OBS["k2_" + name]
    q, dq = OBS["Q_" + name]
    val = k / q
    err = val * np.sqrt((dk / k)**2 + (dq / q)**2)
    return val, err


def love(layers, period):
    # complex k2 and h2 of a list of TidalLayers at one forcing period
    interior = TidalInterior("Moon", layers)
    resp = TidalResponse(interior, 2 * np.pi / period)
    return complex(resp.k2.item()), complex(resp.h2.item())


def shell_volume(r_in, r_out):
    return 4 / 3 * np.pi * (r_out**3 - r_in**3)


def shell_inertia(r_in, r_out):
    # moment of inertia of a shell with unit density
    return 8 / 15 * np.pi * (r_out**5 - r_in**5)


# reference layered model (Part 1b)
REF = {
    "r_core": 330e3,        # liquid core radius (Weber et al. 2011)
    "d_lvz": 150e3,         # low-viscosity zone thickness
    "eta_lvz": 2e16,        # LVZ viscosity (Harada et al. 2014)
    "mu_lvz": 35e9,         # LVZ rigidity
    "mu_mantle": 65e9,      # mantle rigidity
    "eta_mantle": 1e22,     # mantle viscosity
    "d_crust": 40e3,        # crust thickness (Wieczorek et al. 2013)
    "mu_crust": 26e9,       # crust rigidity
    "rho_crust": 2550.0,    # crust density (GRAIL)
    "eta_crust": 1e25,
}


def densities(p):
    # mantle density from the solid-Moon MoI (the liquid core does not count),
    # then core density from the total mass. The LVZ has the mantle density.
    r_c, r_moho = p["r_core"], R - p["d_crust"]
    I_crust = p["rho_crust"] * shell_inertia(r_moho, R)
    rho_m = (MOI_SOLID * M * R_MOI**2 - I_crust) / shell_inertia(r_c, r_moho)
    m_rest = p["rho_crust"] * shell_volume(r_moho, R) + rho_m * shell_volume(r_c, r_moho)
    rho_c = (M - m_rest) / shell_volume(0, r_c)
    return rho_c, rho_m


def layered_moon(p=None, rheology=None, **changes):
    # list of TidalLayers: liquid core, LVZ, mantle, crust
    p = dict(REF if p is None else p)
    p.update(changes)
    rho_c, rho_m = densities(p)
    if rheology is None:
        rheology = MaxwellRheology()
    r_c, r_moho = p["r_core"], R - p["d_crust"]
    r_lvz = r_c + p["d_lvz"]
    layers = [TidalLayer("core", thickness=r_c, density=rho_c, rheology=LiquidRheology())]
    if p["d_lvz"] > 0:
        layers.append(TidalLayer("lvz", thickness=p["d_lvz"], density=rho_m,
                                 shear_modulus=p["mu_lvz"], viscosity=p["eta_lvz"],
                                 rheology=rheology))
    layers.append(TidalLayer("mantle", thickness=r_moho - r_lvz, density=rho_m,
                             shear_modulus=p["mu_mantle"], viscosity=p["eta_mantle"],
                             rheology=rheology))
    layers.append(TidalLayer("crust", thickness=p["d_crust"], density=p["rho_crust"],
                             shear_modulus=p["mu_crust"], viscosity=p["eta_crust"],
                             rheology=rheology))
    return layers


def observables(layers):
    # the five observables we compare with
    k_m, h_m = love(layers, P_MONTH)
    k_y, _ = love(layers, P_YEAR)
    return {"k2_month": k_m.real, "k2_year": k_y.real, "h2": h_m.real,
            "imk2_month": -k_m.imag, "imk2_year": -k_y.imag}
