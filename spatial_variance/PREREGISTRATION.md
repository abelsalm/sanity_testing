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
