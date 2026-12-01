import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

csv_file = "/media/jrjoseph/Elements/projects/fem_memristor/md_simulations/cscl_graphene_50MHz_ls6/TESTCsCl_50MHz_run1_20ns_translocations.csv"

jovin_data = pd.read_csv(csv_file)

mohan_file = "/media/jrjoseph/Elements1/fluxVsTime/50MHz/t_cflux.dat"
mohan_data = np.loadtxt(mohan_file)

plt.scatter(jovin_data["timesteps"], jovin_data["cumulative_charge_translocation"], label = "Jovin's code")
plt.xlabel("Timesteps (fs)")
plt.ylabel("Charge Translocation (electron charges)")
plt.scatter(mohan_data[:, 0] * 10e2, mohan_data[:, 1], label = "Mohan's code")
plt.plot(jovin_data["timesteps"], np.abs(jovin_data["cumulative_charge_translocation"] - mohan_data[:, 1]), label = "Abs. Difference")
plt.legend()

plt.show()