# Evaluation

| Experiment | What is measured | Workflow |
| --- | --- | --- |
| Chignolin (CLN025) | Homochirality across nine α-carbon stereocenters, L/D ratio among homochiral samples, and geometric validity | [Chignolin sampling and evaluation](../shared_training/chignolin/README.md) |
| QM9 and GEOM-Drugs | Valence stability, chemical validity and geometry MMD. JODO supports both predicted and coordinate-inferred graphs. EDM uses coordinate-inferred bonds. | [Molecular sampling and evaluation](../shared_training/molecular/README.md) |

The paper uses 10,000 generated samples per run. For Chignolin, use the topology and train-derived geometry thresholds from the same preparation as the checkpoint. For molecular generation, identify the bond construction alongside each reported score. For geometry MMD, compare against held-out reference statistics from the matching dataset. [Data preparation](../data/README.md)
