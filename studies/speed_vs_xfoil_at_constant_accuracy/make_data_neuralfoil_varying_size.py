from make_cases import *

from neuralfoil import MODEL_SIZES, get_aero_from_kulfan_parameters

for model_size in MODEL_SIZES:
    print(f"model_size = {model_size}")

    outputs = []
    for i in tqdm(range(len(afs))):
        t = Timer()
        t.tic()
        out = get_aero_from_kulfan_parameters(
            kulfan_parameters=afs[i].kulfan_parameters,
            alpha=alpha,
            Re=Re_f[i],
            model_size=model_size,
        )
        out["time"] = t.toc()
        outputs.append(out)

    df = results_to_df(outputs, ["CL", "CD", "CM", "time"])
    df.to_csv(f"data/nf_{model_size}.csv")
