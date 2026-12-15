# Mathematical Modeling for Chemical and Food Engineering — companion repository

Companion repository of the textbook

> G. Lamberti, *Mathematical Modeling for Chemical and Food Engineering*, 1st edition (in preparation).

Every script printed or discussed in the book is here, in **Python** and in **MATLAB**.
The two versions of each script have the same structure and give the same results.

## Contents

The repository has two folders:

- `Lectures/` – slides of the course lessons (PDF). Lesson *n* corresponds to Chapter *n* of the book.
  In the academic year 2026-27 Lessons 12 and 13 are replaced by the short lesson `L12-13_ML_for_Industry_ANN.pdf` (problem statements, artificial neural networks, hybrid-kinetics example).
  `Lectures/media/` holds the videos shown in the lessons: `L10_rotatability_animation.mp4` (95 s, silent, English captions) compares rotatable and face-centered central composite designs through the scaled prediction variance. `L12-13_ann_training_animation.mp4` (83 s, silent) shows a network with one hidden layer learning a one-input function: data and network output, the blocks *v_j* tanh(*w_j z* + *b_j*) that build it, and the errors during training (Lesson 12-13, slide 10.4.13).
- `Scripts/` – the scripts, one subfolder per chapter:

| Folder | Book chapter | Scripts |
|---|---|---|
| `Scripts/ch03_Algebraic_Equations` | 3 – Algebraic Equations | Newton–Raphson and variants; Examples 3.1–3.2 (CSTR) |
| `Scripts/ch04_Ordinary_Differential_Equations` | 4 – Ordinary Differential Equations | Examples 1–4; built-in solvers; BVP; DAE; Examples 4.1–4.2 (PFR) |
| `Scripts/ch05_Partial_Differential_Equations` | 5 – Partial Differential Equations | Cases A–C; can sterilization; slab drying; laminar tubular reactor |
| `Scripts/ch06_Parameter_Estimation` | 6 – Parameter Estimation | Thermistor, thin-layer drying, Herschel–Bulkley; batch-reactor labs (data generation, fitting, Arrhenius, confidence intervals) |
| `Scripts/ch07_Constrained_Optimization` | 7 – Constrained Optimization | Tableau simplex method; bakery product mix, least-cost burger, thermal process design |
| `Scripts/ch08_Statistics_for_Quality_Control` | 8 – Statistics for Quality Control | Net weight of biscuit packs (tests, capability, OC curves); ovens (ANOVA, ANCOVA); HTST control chart |
| `Scripts/ch09_Design_of_Experiments` | 9 – Design of Experiments | Cereal extrusion (2³ factorial with center points, ANOVA, curvature); sealing of snack bags (2⁶⁻² screening, half-normal plot, Lenth's method) |
| `Scripts/ch10_Response_Surface_Methodology` | 10 – Response Surface Methodology | Lycopene extraction (first-order model, steepest ascent); cereal extrusion (central composite design, second-order model, canonical analysis, desirability) |
| `Scripts/ch11_Basics_of_Machine_Learning` | 11 – Basics of Machine Learning | Model selection on quasi-periodic data: polynomials vs truncated Fourier series, hyperparameter chosen by R², AICc and 5-fold cross-validation, final test set |
| `Scripts/ch12-13_ML_for_Industry_ANN` | 12–13 – ML for Industry: Artificial Neural Networks (short lesson) | Hybrid kinetics: white-box, grey-box (ANN correction trained through the ODE solver, weight decay, two-step ANN and random forest) and black-box (ANN) models judged against a known truth; data in `E13_1_kinetics.csv` |

Further chapters will be added as the book is completed.
The problems solved in the case histories are stated in Chapter 2 (the guiding example: catalytic
dehydrogenation of ethylbenzene to styrene).

## How to use

**Without git:** click the green **Code** button → **Download ZIP**, then unzip.

**Python** (3.9 or later):

```
python -m pip install -r requirements.txt
cd Scripts/ch03_Algebraic_Equations
python Example_2_1_CSTR_isothermal.py
```

Run each script from its own folder: the scripts write their figures and data files in the current folder.

**MATLAB** (R2016b or later; `Solving_AEs.m` needs R2020a, because it saves its figures with `exportgraphics`): open the `.m` file and press **Run** (F5). Most scripts need no toolbox. The exceptions are:

| Script (chapter) | Toolbox | Use |
|---|---|---|
| `PDE_CaseB_Laplace2D.m`, `PDE_Example_CanSterilization_solvepde.m` (5) | Partial Differential Equation | finite-element solution (`createpde`, `solvepde`), required |
| `L7_Examples.m` (7) | Optimization | `linprog` and `fmincon`, required |
| `L7_Simplex_Tableau.m` (7) | Optimization | `linprog`, final check of the tableau results |
| `Lab5_BatchFitting_LM_k1k2.m`, `Lab7_GlobalFit_4Params.m` (6) | Optimization | `lsqnonlin`, optional cross-check (skipped if the toolbox is missing) |
| `Lab8_ConfidenceIntervals.m` (6) | Statistics and Machine Learning | `tinv` and `finv`, optional cross-check (skipped if the toolbox is missing) |
| `Ex9_1_Extrusion_Factorial.m`, `Ex9_2_Sealing_Screening.m` (9) | Statistics and Machine Learning | `tinv`, `fcdf`, `norminv` for t, F and normal quantiles, required |
| `Ex10_1_Lycopene_SteepestAscent.m`, `Ex10_2_Extrusion_CCD.m` (10) | Statistics and Machine Learning | `fcdf`, `tcdf`, `tinv` for F and t probabilities and quantiles, required |
| `Example_11_8_model_selection.m` (11) | Statistics and Machine Learning | `cvpartition` for the 5-fold cross-validation, required |
| `L13_hybrid_kinetics.m` (12–13) | Statistics and Machine Learning | `TreeBagger` for the random forest (model GB-6), optional (skipped if the toolbox is missing) |

## Errata and questions

Errors in the book or in the code are listed in [`ERRATA.md`](ERRATA.md).
To report a new one, open an [issue](../../issues).

## How to cite

Use the **Cite this repository** button (top right), or the DOI badge of the Zenodo archive.

## License

Code: [MIT](LICENSE). Data and figures: CC BY 4.0.
