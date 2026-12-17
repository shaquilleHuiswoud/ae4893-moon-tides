# shared pieces for the thermal evolution runs (Part 2)
import copy
import numpy as np
import astropy.units as u
from delftide.core import (IntegrationHandler, InteriorModel, OrbitalModel,
                           PlanetaryObject, PlanetarySystem, TidalModel)
from delftide.interior import (ConductiveLayer, FixedTemperatureBoundary, LayeredInteriorModel,
                               Material, MaterialProperty, RadioIsotope, RadioactiveSpecies,
                               ArrheniusViscosity, MaxwellRheology, InviscidCoreLayer)
from delftide.orbital import PrescribedOrbit
from delftide.tidal import MatrixPropagatorIncompressible
from delftide.utility import SystemDiagnosticsExtractor
import moon

GYR = u.Gyr.to(u.s)
MYR = u.Myr.to(u.s)
AGE = 4.5687e9                  # age of the Solar System [yr]
T_SURF = 250.0                  # mean surface temperature [K]
RHO = moon.RHO_MEAN
K_ROCK = 3.0                    # thermal conductivity [W/m/K]
CP = 1100.0                     # specific heat [J/kg/K]
ALPHA = 3e-5                    # thermal expansivity [1/K]
M_EARTH = 5.9722e24
R_EARTH = 6371.0e3
A_NOW = 384400e3                # present semi-major axis [m]
E_NOW = 0.0549

# bulk Moon heat-producing elements (Taylor 1982), present-day mass fractions
LUNAR_HPE = {"U": 33e-9, "Th": 125e-9, "K": 83e-6}
# half-life [yr], isotope fraction today, heat release [W/kg] (Hussmann et al. 2010, as in DelfTIDE)
ISOTOPES = {"U-238": (4.468e9, 0.992745, 9.48e-5), "U-235": (0.7038e9, 7.2e-3, 5.69e-4),
            "Th-232": (14.05e9, 1.0, 2.69e-5), "K-40": (1.277e9, 1.17e-4, 2.92e-5)}


def lunar_species(scale=1.0, present_time_yr=AGE):
    # t = 0 in the model is the formation of the Moon, "today" is present_time_yr
    iso = []
    for name, (half, frac, heat) in ISOTOPES.items():
        iso.append(RadioIsotope(name=name, half_life_yr=half, initial_isotope_fraction=frac,
                                initial_time_yr=present_time_yr, heat_release=heat,
                                elemental_abundance=scale * LUNAR_HPE[name.split("-")[0]]))
    return RadioactiveSpecies(iso)


def constant_heating(H):
    # constant volumetric heating H [W/m3]: an "isotope" that never decays
    return RadioactiveSpecies([RadioIsotope(name="const", half_life_yr=1e30, initial_isotope_fraction=1.0,
                                            initial_time_yr=0.0, heat_release=H / RHO,
                                            elemental_abundance=1.0)])


# viscosity of the mantle rock: Arrhenius law below the solidus, melt weakening above it
SOLIDUS = 1750.0                # [K], dry peridotite solidus at ~3 GPa, mid-mantle (Hirschmann 2000)
MELT_RANGE = 400.0              # liquidus - solidus [K]
ETA_SOLIDUS = 1e19              # viscosity at the solidus [Pa s]
E_ACT = 300e3                   # activation energy [J/mol]
B_MELT = 26.0                   # melt weakening (Mei et al. 2002)
MU_ROCK = 65e9                  # rigidity from Part 1


def viscosity_law(T_sol=SOLIDUS, eta_sol=ETA_SOLIDUS):
    return ArrheniusViscosity(eta0=eta_sol, Ea=E_ACT, T0=T_sol, eta_max=1e28,
                              T_liq=T_sol + MELT_RANGE, B=B_MELT)


def rock(k=K_ROCK, cp=CP, rho=RHO, heating=None, tidal=False, T_sol=SOLIDUS, eta_sol=ETA_SOLIDUS):
    mat = Material({
        "density": MaterialProperty.from_constant_value(rho),
        "thermal_conductivity": MaterialProperty.from_constant_value(k),
        "specific_heat": MaterialProperty.from_constant_value(cp),
        "thermal_expansivity": MaterialProperty.from_constant_value(ALPHA),
        "radioactive_species": heating if heating is not None else lunar_species(),
    })
    if tidal:
        mat["viscosity"] = viscosity_law(T_sol, eta_sol)
        mat["elastic_shear_modulus"] = MaterialProperty.from_constant_value(MU_ROCK)
        mat["complex_shear_modulus"] = MaxwellRheology()
    return mat


def solidus_peridotite(p):
    # dry peridotite solidus (Hirschmann 2000), p in GPa, result in K
    return 1120.0 + 132.9 * p - 5.1 * p**2 + 273.15


def pressure_uniform(r, rho=RHO, R=moon.R):
    return 2 / 3 * np.pi * moon.G * rho**2 * (R**2 - r**2)


def orbit_history(a0_re=10.0, e=E_NOW, n=400, t_end=AGE * u.yr.to(u.s)):
    # a(t) for a constant tidal Q of the Earth: a^(13/2) grows linearly with time
    # (Goldreich 1966), from a0 at t = 0 to today's distance at t_end
    t = np.linspace(0, t_end, n)
    a0 = a0_re * R_EARTH
    a = (a0**6.5 + (A_NOW**6.5 - a0**6.5) * t / t_end) ** (1 / 6.5)
    return t, a, np.full_like(t, e)


def earth():
    return PlanetaryObject(name="Earth", radius=R_EARTH, mass=M_EARTH, interior_model=InteriorModel(),
                           orbital_model=OrbitalModel(), tidal_model=TidalModel())


def integrate(system, t_end, rtol=1e-6, atol=1e-6, **kw):
    integ = IntegrationHandler(planetary_system=system, t_span=[0.0, t_end], method="Radau",
                               rtol=rtol, atol=atol, **kw)
    last = integ.ode_results[-1]
    if integ.error is not None or last.status != 0:
        raise RuntimeError("integration failed: %s %s" % (integ.error, last.message))
    return integ


def diagnose(integ, name, t_arr, n_r=300):
    return SystemDiagnosticsExtractor(integ, t_arr, bodies=[name]).extract(n_r_vals=n_r).bodies[name]


def mean_motion(a):
    return np.sqrt(moon.G * (M_EARTH + moon.M) / a**3)


def eccentricity_tide_power(imk2, a, e=E_NOW):
    # tidal heating of a synchronous moon by eccentricity tides (e.g. Segatz et al. 1988)
    return 10.5 * imk2 * moon.G * M_EARTH**2 * moon.R**5 * mean_motion(a) * e**2 / a**6
