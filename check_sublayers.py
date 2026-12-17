# check that 80 sub-layers are enough for the Love numbers of the evolution runs (run after part2b_layered.py)
import numpy as np, moon
# reuse the setup part of part2b_layered.py without running the evolution again
src = open("part2b_layered.py").read().split("t_arr = np.unique")[0]
exec(src)
res = np.load("results_part2b.npy", allow_pickle=True).item()
for name in ["reference", "very low HPE"]:
    r, eta = res[name]["r"][-1], res[name]["eta"][-1]
    for n in (40, 80, 160):
        o = moon.observables(mantle_layers(r, eta, n_sub=n))
        print(name, n, "%.5f %.5f %.3e %.3e" % (o["k2_month"], o["k2_year"], o["imk2_month"], o["imk2_year"]))
