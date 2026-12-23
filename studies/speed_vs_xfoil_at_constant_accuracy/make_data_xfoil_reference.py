from make_cases import *

outputs = []
for i in tqdm(range(len(afs))):
    xf = asb.XFoil(
        airfoil=afs[i],
        Re=Re_f[i],
        mach=0,
        verbose=False,
        xfoil_repanel=True,
        max_iter=100,
    )
    t = Timer()
    t.tic()
    out = xf.alpha(alpha)
    out["time"] = t.toc()
    outputs.append(out)

df = results_to_df(outputs, outputs[0].keys())
df.to_csv("data/reference_data.csv")
