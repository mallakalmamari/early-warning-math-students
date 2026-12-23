# Early Warning for Math Students

Can a model warn of failure in mathematics better than a one-line rule?
Mallak Almamari (ID 160112), COMP6601, Sultan Qaboos University, Fall 2026. Supervisor: Dr. Hamza Zidoum.

## Reproduce every results table and figure

Python 3.13. Run these in order, from this folder:

```
pip install -r requirements.txt
python analysis.py        # about 11 minutes on two cores; writes results/splits.csv, sweep.csv, predictions.csv
python compare.py         # seconds; writes results/comparisons.csv, matched.csv
python make_outputs.py    # seconds; writes the figures and the LaTeX tables
```

| In the paper | Made by | File |
|---|---|---|
| Fig. 1 to 4 | make_outputs.py | figures/fig1_data, fig2_pipeline, fig4_absences (Fig. 3), fig3_tradeoff (Fig. 4) |
| Table 2 | make_outputs.py | paper/tab_error.tex |
| Table 3 | make_outputs.py | paper/tab_warn.tex |
| Table 4 | compare.py, make_outputs.py | paper/tab_match.tex |
| Table 5 | make_outputs.py | paper/tab_zero.tex |
| Differences and intervals in the text | compare.py | results/comparisons.csv |
| Error analysis (Section 7.6) | make_outputs.py | results/error_groups.csv |

Table 1 summarises other studies and is written by hand.
To rebuild the PDF: `cd paper && latexmk -pdf main.tex` (needs the elsarticle class).

`early_warning_analysis.py` is the earlier version used for the poster.

## Data

`student-mat.csv`: UCI Student Performance (P. Cortez, 2014), CC BY 4.0, https://doi.org/10.24432/C5TG7T. Fields are separated by semicolons.
