# Seeing Strikes: pitch-location perception game

Zero-sum swing/take game with imperfect batter perception, calibrated with 2025 Statcast run expectancy.

## Layout
- `src/download.py`: pulls the 2025 regular season via pybaseball into `data/`
- `src/model.py`: closed-form equilibrium solver (`python src/model.py` checks it against a linear-programming solution)
- `src/analysis.py`: RE288, per-pitch ΔER, payoffs a,b,c,d per count, p_obs / p_edge, equilibrium fit of p*, exploitability. Writes `results/`
- `src/figures.py`, `src/tables.py`: write `paper/figures/` and `paper/tables/` from `results/`
- `paper/main.tex`: the paper (compile with `tectonic -X compile main.tex` from `paper/`)

## Reproduce
The raw Statcast download (`data/`, ~108 MB) is not in the repo; the first command below recreates it.

```bash
python3 -m venv .venv && .venv/bin/pip install pybaseball scipy matplotlib pandas numpy pyarrow
.venv/bin/python src/download.py 2025
.venv/bin/python src/analysis.py
.venv/bin/python src/figures.py && .venv/bin/python src/tables.py
cd paper && tectonic -X compile main.tex
```
