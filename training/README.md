# Training NeuralFoil

These scripts generate XFoil data, train a model on it, and export the result for NeuralFoil's NumPy inference. Run them from the root of the repository, after `uv sync`. Each has a `--help`.

**1. Build XFoil** (Debian or Ubuntu; needs `gcc`, `gfortran`, `make`, `curl`, `patch`, and `libx11-6`). The data generator reads XFoil's output files, whose layout varies between builds, so use this one:

```bash
training/tools/build_xfoil.sh ~/xfoil
export PATH=~/xfoil:$PATH
```

**2. Generate data.** The generator runs until you stop it with Ctrl+C. Several machines can write to the same folder. Each case is one airfoil and flow condition at 7 angles of attack; about half of them converge, and the rest teach the model its confidence.

```bash
uv run python -m training.training_data.generate --output-dir data
uv run python -m training.training_data.generate_cylinder_data --output-dir data
uv run python -m training.training_data.compact_shards --directory data  # optional: merge small files
uv run python -m training.training_data.health_check --directory data
```

**3. Train.** Use `uv run torchrun --nproc-per-node <GPUs> -m training.train` for several GPUs. Add `--resume` to continue an interrupted run.

```bash
uv run python -m training.train --data-dir data --run-dir runs/large --n-residual-blocks 5 --width 168
```

The run folder then holds `checkpoint.npz`, which has already been checked against PyTorch.

**4. Export into the package.** The checkpoint's name selects the model size that it replaces:

```bash
cp runs/large/checkpoint.pth nn-large.pth
uv run python -m training.export --install --theta-denominator-floor 0.03 nn-large.pth  # 0.15 for xsmall and small, 0.05 for medium
uv run python -m tests.fixtures.generate  # refresh the values that the tests expect
```

The packaged models also went through fine-tuning stages that are not in this repository, so a model trained with these scripts alone is less accurate.
