# CURRENT PHASE (2026-12-25, agreed with the user): smooth true expression + 1 to 4 Gaussians per gene, v constant in space
The "v varies" call and everything about it (sections below) is put aside. Score 4 (false positives) is dropped with the user's agreement because it only judged that call.

Model, one gene in one cell type: n_c ~ Poisson(N_c exp(s(r_c) + e_c)), s = smooth map (Matern 3/2), e_c ~ sum_k w_k Normal(a_k, v_k), K = 1..4.

## Scores
1. Hidden cells (10%, same cells as before) and hidden molecules (half): sum of log p. Main scores, unchanged.
2. Simulations: error (RMSE) to the true log expression x and to the true map s.
3. Coverage of 90% intervals for x (and for s). Target 85-95%.
Extra, not a main score: hidden patches (whole discs of tissue hidden).

## Rules written before any result of the joint fit
- K is chosen inside the fitting cells only, by 5-fold prediction: a cell is predicted from the map without itself and a law fitted without its fold. Smallest K within one standard error of the best. Hidden cells never take part in the choice.
- "K chosen per gene" is kept only if (a) it beats K = 1 on hidden cells AND on hidden molecules, 95% interval above 0 (bootstrap over slices), and (b) coverage of x in simulations is in 85-95% or at most 1 point further from 90% than with K = 1.
- Control: K Gaussians WITHOUT the map must be compared too (do several Gaussians only imitate space?).
- Simulations: development seed 11, final seed 200. Mouse 2 stays closed until the method is frozen and the user agrees.
- The number of Gaussians is a description of a shape, not a number of biological states.

## Smoothness (range) of the map: rule written on 2026-12-25 before the full mouse 1 run (seen before: development simulations seed 31, and two small cell types, Sncg and L6 IT Car3)
M2K = one range chosen; AVG = ranges and map sizes averaged; LOC = AVG and "range varying in space" weighted by their evidence.
- LOC is adopted if (a) total score on hidden cells AND on hidden patches beats M2K, 95% interval above 0 (bootstrap over slices); (b) in simulations its map coverage is closer to 90% than M2K's, and the median map error is not more than 1% larger in any scenario where one range is true. If only AVG passes, AVG is adopted. If none passes, M2K stays.
- LOC against AVG is reported in the same way: does the VARYING range add something beyond averaging? If not, AVG is preferred (simpler).
- Confirmation simulations: seed 300, run once after the choice.
- Atlas (other lab, never used for this model): reported as an external test, not used to tune anything.

## One posterior for everything (bayes.py): rule written on 2026-12-25 before any real-data comparison and before the first complete simulations
FB = priors on every unknown, draws from the posterior. LOC = the previous adopted model (grid averages + evidence weights, law chosen and plugged in). Asked by the user for elegance and honesty of the error bars, so FB does not need to win the prediction score; it must not lose.
- Validity: genes drawn from the model's own priors (PR): 90% intervals of map and expression contain the truth 88-92% of the time.
- FB is adopted if (a) validity holds; (b) on the usual simulations its map and expression coverages are, on average over scenarios, at least as close to 90% as LOC's; (c) on hidden cells and hidden patches of mouse 1 (the same random pairs for both, seed 2024) the total score is not worse than LOC: lower end of the 95% interval of FB - LOC above -0.1% of the gain of LOC over M1.
- "Artificially smoothed?": size (sd over cells) of the estimated map against the true one, for one chosen fit, averages and FB, and for single draws of FB.
- Confirmation simulations: seed 500, once, with M2K and LOC on the same genes.
- 2026-12-26: seed 500 FAILED validity (map .863). Causes found on other genes: compression of the map at 1%, walk too short. Final version: compression .0001, walk 3 times longer (180 + 480 rounds). New confirmation, written before it runs: seed 600, once; PR 60 genes, usual scenarios 84 genes with M2K and LOC. Same limits. If it fails again: stop and ask the user.

## Mouse 2, the final test: rule written on 2026-12-26 before opening it for this model
The user agreed to freeze the model and run mouse 2 once. Frozen = bayes.py of commit a0a69d9 with its final settings (compression .0001, 180 + 480 rounds, 40 draws). The code is copied to runs/2026-12-26-mouse2/code and run from there. Work on speed starts at the same time but cannot touch this copy.
- Data: 700 random gene x type pairs of mouse 2 (seed 2024), hidden cells and hidden patches made as for mouse 1. LOC and M1 run on the same pairs.
- Rule 1 (does the map bring something in a new animal?): FB - M1 above 0, 95% interval (bootstrap over slices), for cells and for patches.
- Rule 2 (same as rule (c) of mouse 1): lower end of FB - LOC above -0.1% of the gain LOC - M1, for cells and for patches.
- Rule 3 (are the errors right on real data?): the share of hidden single cells whose count falls inside the central 90% of what the model predicts, averaged over pairs with at least 1 molecule per cell, is 88-92%. (With rare genes this number is near 90% for almost any model, so they are reported separately.) For patches it is reported without a limit: a hidden patch asks for more than the model promises.
- Reported without a limit: gain per hidden cell in mouse 2 against mouse 1; are the pairs with a large gain the same in both mice; share of pairs with few effective draws.
- One run. A pair is run again only if the program crashes or meets the time limit, with the same seed. No change of the model after seeing the result.

## Fast engine (fast.py): when may it replace the frozen computation? Written on 2026-12-26 before the comparisons were run
Same model, so it must give the same answers. 180 rounds thrown away + 960 used (cheaper rounds, twice as many as the frozen version).
- Q1 data switched off: priors recovered (each number within 3 standard errors).
- Q2 same posterior as the frozen engine on 50 small-tissue genes drawn from the priors (long walks): z = difference / Monte Carlo error has a mean compatible with 0 (|mean| below 3 standard errors for each quantity) and sd below 1.3; two frozen runs with different seeds are the yardstick. If it fails, look whether the frozen law step (not exactly reversible) explains it, with exact values.
- Q2 RESULT: FAILED as written (one mean at 3.5 standard errors, several sd above 1.3). The yardstick (frozen against frozen, other seed) also exceeds 1.3 (1.53, 1.36): the Monte Carlo error taken from ONE walk is too optimistic. Replaced by Q2b, written before it was run:
- Q2b 40 NEW genes (seed 77), 6 independent walks per gene and engine, 180 + 960 rounds for both; the error is the spread BETWEEN walks. Ten quantities (settings, log p, level and spread of the law, scale Ru, size of the map, error bars of map and expression). Pass if, for each: mean difference over genes within 3 standard errors, and the number of genes with p < .05 is not more than chance allows (binomial p > .01). If it fails: the fast engine is not adopted before the cause is found.
- Q3 240 new small-tissue genes: truth inside the 90% intervals 88-92% of the time for the map and the expression (average over cells).
- Q4 hidden cells of mouse 1, the same 700 pairs: lower end of the 95% interval of fast - frozen above -0.1% of the gain LOC - M1 (-20 log units).
- Q4 RESULT: PASS, +205 [129, 295]; the frozen run compared was the short one, most of the difference comes from pairs where it had fewer than 5 effective draws. Q1, Q2b, Q3, Q4 passed: adopted for new runs. Mouse 2 stays judged with the frozen engine.
- Reported: CPU time per pair and per effective draw against the frozen engine, by size of the cell type; share of pairs with fewer than 10 effective draws.

## Comparison with Sanity, NoVaTeST and naive methods: written on 2026-12-27 before the new comparisons were run (asked by the user)
Seen before: on mouse 1, hidden cells and patches, earlier versions of our model beat NB, 20 neighbours, NoVaTeST and Sanity. Never computed: the same methods on mouse 2; any method but ours on the seed 600 genes; hidden molecules with the final model.
The model is frozen: nothing in it changes whatever the result. Every method and every test below is reported, also when our model loses.
- Methods. Naive: each cell alone (raw count; Jeffreys gamma for its uncertainty); average of the type (gamma law); 20 nearest cells (gamma law). Published: Sanity 3.2.0, original program, all cells together; the same formula inside one cell type (Sanity in its best conditions); NoVaTeST, re-implemented (the public code does not run as is), as published, and "helped": its smooth map followed by a gamma count law fitted on the visible cells, so that it is not punished for working on transformed counts. Ours: final model (FB), and several Gaussians without map (M1K).
- Test A, invented genes (seed 600, the 84 usual genes already used for FB): error on the expression of each cell, error on the map, share of truths inside 90% bars. Meaningful for Sanity (expression, bars), neighbours (both), NoVaTeST (map only: it has no value for one cell).
- Test B, hidden cells and patches, mouse 2 (700 pairs, FB already scored), mouse 1 as a repeat. Meaningful for NoVaTeST and the neighbours. Sanity is not made to predict unseen cells: it only says "a typical cell"; reported with this remark.
- Test C, hidden molecules (half of the molecules of every cell), both mice, the 700 random pairs (seed 2024). The fairest test for Sanity: value given to a cell that we do see. Naive methods and the helped NoVaTeST map are also updated with the cell's own visible count. FB with the fast engine, 180 + 960 rounds, one run.
- FB is called better than a method on a test if the 95% interval of the difference (bootstrap over slices) is above 0, worse if below 0, otherwise equal. Main score log p; squared error on the hidden half and share inside the central 90% (pairs with at least 1 visible molecule per cell) are reported beside it. Also by expression level.
- Mouse 2 is not an untouched test any more for the hidden molecules; since nothing is tuned, it is a repeat, not a new exam.

# PREVIOUS PHASE (put aside)
# Fixed before opening mouse 2, the final simulations and the atlas (2026-12-25)
Development used: mouse 1 (all), simulations with seeds 1 to 5 (final simulations: seed 100). Mouse 2 simple statistics (counts, distances) were seen on 2026-12-23.

## Main scores (agreed with the user)
1. Hidden cells: sum over 10% hidden cells of log p(count), per gene x type. Hidden molecules: log p(hidden half | visible half).
2. Error to the truth in simulations, for x (RMSE) and for the v field (correlation, RMSE of log v).
3. Coverage of 90% intervals for x and log v in simulations. Target 85-95%.
4. False positives of the test "v varies" at the nominal 5%: share of constant-variance simulations called. Must be <= 5% in S2, S2b, S3, S5a, S5c, S5f.
Reported without a pass mark, because they are situations where we expect to be fooled: S5d (sharp borders), S6a (leakage), S6b (wrong labels), S6c (hidden subtypes).

## Fixed choices
- Kernels Matern 3/2 for both fields. L_s in {100,200,400,800,1600} um by evidence; variance field averaged over om2 in {.05,.12,.3,.75,2} x L_h in {200,400,800,1600} um.
- "v varies" is declared when log Bayes factor > 1 (prior probability 1/2 for constant v). Chosen on simulation seed 1.
- A ladder step is kept if its total hidden-cell score beats the previous step with a 95% interval above 0 (bootstrap over slices).
- Gene x type pairs with fewer than 20 molecules are skipped by every method.
- Warning "law does not fit" when ks > 0.03 AND its p-value < 0.01 (fitcheck.py; the p-value avoids chance warnings in small cell groups), chosen on simulation seed 5. It is shown next to the result and does NOT change the decision or the main scores; false positives are always reported without removing flagged genes, and separately with them removed.
- Prediction P6 for the final simulations (seed 100): the warning catches more than half of the S5c false alarms and fewer than 5% of the detections in S1 and S4.

## Predictions, written before looking at mouse 2 maps or atlas fits
- P1: most of the gain comes from cell type, then smooth mean; the varying variance adds little on average and matters for a minority of pairs.
- P2: pairs with log BF > 1 in mouse 1 are enriched among those of mouse 2 (odds ratio > 3).
- P3: with positions shuffled within type and slice, < 5% of pairs have log BF > 1.
- P4: excitatory neurons have a larger share of pairs with varying v than vascular cells.
- P5: 3D beats 2D on hidden atlas cells for the smooth mean.
- Note of 2026-12-25: the atlas was opened during development; P5 is already refuted for plain 3D, and 3D with a slice-specific part was added afterwards, so it is exploratory.

## Local variance, step 1: a measurement (2026-12-30, asked by the user; written before any result)
Goal: for each gene, cell type and place r: phi(r) = variance of the counts of close and alike cells / Poisson variance (1 = Poisson, may go below 1), and c2(r) = (phi - 1) / level = squared relative difference between cells (may be negative). The current model is not changed.
Method (locvar.py, run_mean.py)
- Expected count of a cell: map of the current model computed WITHOUT that cell (EP cavity), with its error, which is subtracted. Shorter walk than usual (80 + 160 rounds), checked against the usual one.
- Alike: the expected count is corrected by what the OTHER genes of the cell say (10 main patterns computed without the gene, and the size of the cell), fitted on other cells (5 folds). Both versions are reported; "alike" is the main one.
- Floor: mu (1 - mu/N), because the total N of the cell is known and contains the gene.
- Local average: same kernel shape and same local distances as the map of the current model, multiplied by one factor f in {.25, .5, 1, 2, 4}, pulled to the general trend c2 = exp(a + b log level) with a strength k0 in {10, 30, 100, 300, infinity} cells. (f, k0) chosen per pair on visible cells, each cell predicted without itself.
Fake genes (sim_locvar.py; real positions, sizes and types; development seeds 1-9; confirmation ONCE on seed 700)
 P0 perfect Poisson | TR constant relative difference, strong map (trap: phi copies the map) | OO on/off cells, constant share, map | SB sharp borders of the mean, constant difference | LT difference falls with the level | LV difference changes in space on its own | SU 0.6 x Poisson in a quarter of the tissue | MX share of on cells changes in space | ST part of the difference is visible in the other genes
 F1 90% bars of c2(r) contain the truth in 80 to 97% of the cells, averaged over P0, TR, LT, LV, SU (SB, OO, MX reported).
 F2 "variance is local beyond the level" (p < .05, scores shuffled between cells of the same slice and similar level): at most 10% of P0, TR, LT genes (OO and SB reported apart: known hard cases).
 F3 SU: true zone found below 1 (upper 95% end < 1) in more cells than in P0; in P0 at most 5% of the cells.
Real tissue: 500 random gene x type pairs with at least .3 molecule per cell and 1000 cells in mouse 1, the same pairs in mouse 2; 10% hidden cells as before.
 Score (two moments only, valid below Poisson too): - log V - (y - mu)^2 / V on hidden cells, V = predicted variance. Difference summed over pairs, 95% interval by slices.
 R1 trend better than constant relative difference | R2 local better than trend: main result. Passed if the interval is above 0 in both mice.
 R3 observed variance of hidden cells in the thirds predicted tight / middle / loose must follow the prediction (reported).
 R4 below Poisson: hidden cells where the map says "below 1" (upper 95% end < 1): observed ratio, with interval. Compared with fake P0 genes.
Mouse 1 is looked at first; mouse 2 is run after the method is fixed. Mouse 2 is no longer an untouched mouse.
Changes made on development fake genes, before any real result (2026-12-30):
- factor .25 removed; the test F2 leaves out cells closer than half the map distance (they share the error of their expected count: false signal in 60% of P0 genes); bars include the error of the level and 20% on the stated error of the expected count.
- Added control for real tissue, TWINS: for 100 of the real pairs, a fake gene with the same cells, the same fitted map and the general trend of the variance only (gamma law), refitted from the start. R2, R4 and the share of pairs with "local" variance must be clearly larger in the real genes than in their twins; the twins measure what is artefact.
- Exposure changed to the molecules of the OTHER genes of the cell (floor = mu exactly) instead of N with floor mu (1 - mu/N): on fake genes that make up 10-20% of a cell the variance was 45% too low. Expected counts are also corrected by a local drift (observed / expected among the neighbours), needed when the mix of cells changes in space.
- The local drift was removed again: the neighbours' expected counts contain the cell's own count, so this correction let a cell predict itself (phi .84 in perfect Poisson fake genes).
- Instead of the drift: the expected count combines the model map with plain averages of the 12 and 40 nearest cells (never the cell itself); the weights are learned per pair on other cells, never negative, 0 when the map is enough. Needed when the share of "on" cells changes in space: there the current model's map follows the position of the groups and its mean is wrong by up to 1.8 times (development genes MX above 3 molecules). The state of a cell is compared with the state of its neighbours.
- METHOD FROZEN after these changes (development seed 1: bars .88 on average; false "local" calls 1 in 14 or fewer per type in P0, TR, LT except TR in L5 IT 1 of 5; true zones below Poisson are found in only about 5% of their cells: low power, will be reported). Next: seed 700, once; mouse 1; twins; mouse 2.
- Added after mouse 1 and before mouse 2: check_below.py. Zones that look tighter than Poisson in the raw local measurement: observed ratio of their hidden cells, by band; the claim "tighter than Poisson" needs an interval entirely below 1 in both mice and not in the twins.
- Known point, checked after freezing: the patterns of the other genes were scaled by the cell total INCLUDING the gene (the fake genes could not reveal it). Rerun with clean totals on mouse 1: phi changes by a factor .999 at the median (above 3% share: 1.004). Frozen version kept for the verdict.
- check_below.py on mouse 1 showed impossible (negative) ratios in the lowest band: cells whose expected count is badly known. Rule fixed before mouse 2 and twins: only cells whose squared error of the expected count is below half of the Poisson variance ("known"); the main reading is "known", all bands reported.
