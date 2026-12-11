# results

What `../kit` produced for the revision: the `revision_results.zip` that
`kit/collect_results.sh` writes, unpacked here. `../analysis/run_all.sh` recomputes every
new value in the manuscript from these files and the repository's `data/` folder.

| Folder | Contents |
|---|---|
| `arms/` | Redesigned perturbation arms: the manifest of inputs and every method's calls |
| `extra/` | Unseen-family genera and the five further draws |
| `hitac/`, `hitac_filter_paper/` | HiTaC's calls on the rebuilt references, and its confidence filter fitted to them |
| `hits/`, `sintax/`, `repro_check.txt` | Alignment and SINTAX rerun on a second machine, and the reproduction check |
| `its1/` | The ITS1 analysis |
| `matched/` | Matched references and the MycoAI architectures retrained on them (predictions and training logs) |
| `overlap/` | Every query searched against MycoAI's training data, with the training labels |
| `scores/` | Every uncertainty score of the released MycoAI models |
| `testsets/` | The released models on MycoAI's own test sets |
| `token/` | The transformer's 254-token window |
| `logs/` | Logs of every step |
| `models/`, `preds/` | An earlier retraining on the records both loci share; only its GPU timing benchmark is used (Appendix B) |
