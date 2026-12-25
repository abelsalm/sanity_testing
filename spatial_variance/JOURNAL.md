# Journal of decisions
| When | Decision or finding | Reason |
|---|---|---|
| 24 Dec | Own deviation integrated numerically (20-node adaptive Gauss-Hermite) | error < 2e-4 on log-probability against brute force |
| 24 Dec | Fields fitted by variational inference instead of Laplace (plan said Laplace) | uncertainty on the mean enters the variance; checked against MCMC: correlation > 0.998, sd 2-9% too small |
| 24 Dec | M0 = Sanity checked on 6 genes: same LTQs (4 decimals) at the same v | Sanity's own v is 2-22% lower for variable genes: its Gaussian shortcut for the integral. Reproduced with the same shortcut |
| 24 Dec | No 3D on LUNA | slices are not aligned (arbitrary rotation and offset per slice); 3D is tested on the atlas, registered to a common brain |
| 24 Dec | First version (exact GP per slice) stopped | cubic cost, 1.9 s per iteration for L2/3 IT |
| 24 Dec | Matern 3/2 kernel for both fields | total hidden-cell gain within 1-2% of exponential and RBF on 88 gene-type pairs; allows a compact basis (2% of variance left out, returned to the uncertainty) |
| 24 Dec | Neighbours < 20 um are NOT excluded (plan said they would be) | not possible inside a smooth field; ranges start at 100 um so a 20 um effect cannot be followed; leakage tested by simulation S6a |
| 25 Dec | Variance field averaged over size and range, as Sanity averages over v | choosing one value gave overconfident intervals |
| 25 Dec | Test and map separated: map computed given that v may vary | coverage 0.89-0.90 when the variation exists |
| 25 Dec | NoVaTeST re-implemented from the equations | public code does not run as is; our version finds 483 genes on their melanoma data (paper: 473) |
| 25 Dec | NoVaTeST's test is unstable | 20 sets of random splits on their data: 0 genes in 4 cases, 485-725 in 16. The smallest p-value of 10 pairs is 0.002, so ~511 of 13,079 genes must reach it together |
| 25 Dec | Variance step judges each cell against the prediction of its neighbours only (cell taken out), instead of the smooth curve that has seen it | v was over-estimated and over-confident when the mean varies at short range. Hard MCMC cases: bias of log v +0.35 -> +0.09, sd ratio 0.75 -> 0.95; simulated coverage S1 was 0.67 |
| 25 Dec | Development simulations: seeds 1, 2, 3. Final simulations will use seed 100 | the change above was made after seeing seeds 1 and 2 |
| 25 Dec | Added the expectation-propagation correction to the evidence | without it, summing "each cell given its neighbours" counts neighbours several times: 23% false alarms in the trap S3. With it, evidence within 0.01-0.13 of brute-force sampling on 12 small checks |
| 25 Dec | Grid of the variance field: om2 in {.05,.2,.6,2} instead of {.03,.1,.3,1,3} | same span of plausible sizes, 20% faster |
| 25 Dec | Prediction P5 refuted (partial atlas run): plain 3D is worse than 2D; 3D with half of the smooth variation specific to each slice is better than both | each slice has its own level |
| 25 Dec | Development simulation seed 4, with the corrected evidence | false alarms: S3 1%, S5a 1%, S5f 0%, S2b 0%; still too many in S5c 11% (limit 5%) and S5d 8%; intervals of log v cover about 80% (target 85-95%). Threshold log BF > 1 NOT changed |
| 25 Dec | Carcinoma sample, NoVaTeST re-implementation run twice with different random splits | 1323 and 1365 genes, 468 in common (paper: 771) |
| 25 Dec | Same evidence formula now used for the variance map as for the mean map (before: a lower bound) | with everything known, intervals of v cover 89%, so the fit is right; the loss came from under-estimating the SIZE of the variation. New formula: coverage 87/84% instead of 85/82% (Astro/Pvalb, 36 data sets, broad grid), 88/87% when the prior matches the simulator (125 data sets). On tiny data sets both formulas agree with brute force |
| 25 Dec | Sizes om2 in {.05,.12,.3,.75,2}: finer, same broad span. NOT narrowed to the simulator's values | narrowing would flatter the simulations without meaning on real data |
| 25 Dec | Atlas, 200 pairs complete: plain 3D minus 2D -1175 [-1788,-679]; 3D + slice part minus 2D +963 [802,1140], better in 171/200 | P5 refuted for plain 3D |
| 25 Dec | Carcinoma, our model on 40 + 40 genes: 10% of genes called by NoVaTeST twice, 57% of expressed genes it did not call | NOT a fair comparison yet: the first group has a median of 0.01 molecule per spot, the second 0.18. To redo with matched expression |
| 25 Dec | Development simulation seed 5 (new evidence, new grid) | S3 3%, S5a 0%, S5f 0%, S2b 1% false alarms; S5c 11% and S5d 11% remain, nearly all above 3 molecules per cell; coverage of log v 82% (S1) and 87% (S4) |
| 25 Dec | Idea dropped: warning when the variance map follows the mean map | no S5c/S5d false alarm has a correlation above 0.5, but 38% of true S4 detections do |
| 25 Dec | Testing instead a goodness-of-fit warning (fitcheck.py): position of each count in the distribution predicted from the neighbours | on/off genes should break the bell-shaped assumption. Warning only; decision rule unchanged |
| 25 Dec | Warning "law does not fit" adopted: ks > 0.03 | seed 5, genes above 1 molecule per cell: flags 11 of 13 S5c false alarms, 0 of 131 true detections (S1, S4, S5b), 0 of 13 S5d (sharp borders stay a known limit). Limit chosen after seeing these data -> to confirm on seed 100 |
| 25 Dec | Warning now also needs p < 0.01 | in small groups of cells ks exceeds 0.03 by chance (seen in the small real-data test, before any full mouse 1 result) |
| 25 Dec | Mouse 1, hidden cells (5515 pairs): type +622036, smooth mean +140449 [125004,155290], varying v +6586 [5614,7610]; 758 pairs called (14%), of which 733 also called with all cells (807) | each step passes the agreed rule; v adds little on average as predicted (P1) |
| 25 Dec | Suspicion: in the strongest calls v is high where the mean is low (rank correlation -0.7 to -0.9), and many are layer markers (Cux2, Rorb, Rspo1 in L4/5 IT) | signature of a changing mix of two subtypes. Test: subtypes.py gives the model subgroups built from the other genes |
| 25 Dec | Hidden subtypes, mouse 1 (758 called pairs): with 8 / 20 subgroups built from the other genes, 77% / 72% are still called and 61% / 48% of the evidence is left (median); 2% of 200 uncalled pairs become called | part of "v varies" is cell composition, part is not explained by it. Subgroups from 242 noisy genes are imperfect: lower bound |
| 25 Dec | Same question on the atlas with its own supertypes and clusters (abc_labels.py), exploratory | labels were built with the tested genes: upper bound. Also shows whether mouse 1 calls repeat in another data set |
| 25 Dec | Atlas, 378 pairs shared with mouse 1 | called in the atlas: 44/198 (22%) of the pairs called in mouse 1, 6/180 (3%) of the others (odds ratio 8; not corrected for expression level). Of 50 atlas calls, 80% survive supertypes and 74% clusters. The atlas has fewer cells per type here, so less power |
| 25 Dec | New check: spread of the counts of hidden cells where v is predicted high or low (moment_check.py) | does not use the likelihood of the model |
