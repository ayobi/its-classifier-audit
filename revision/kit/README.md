# Revision kit (BIB-26-2436), version 2.4

Runs the new analyses that need your machine: retraining, HiTaC refits, the overlap
audit, the new perturbation arms and the ITS1 run. Version 2 replaces both earlier zips
(parts 1 and 2 are both in here) and adds a setup step that finds or rebuilds every input.

## Quick start

1. Stop anything left from the first try:

       pkill -f revision_kit/ ; pkill -f records/10946477

2. Unzip over the old kit: `unzip -o revision_kit_v2.zip -d ~`
3. Set up (safe to rerun; it picks up where it left off):

       conda activate mycoai
       bash ~/revision_kit/00_setup.sh

   It looks for vsearch, HiTaC and ITSx in all your conda envs. If they aren't there,
   it offers to install vsearch 2.31.0, ITSx 1.1.3 and HiTaC 2.2.2 into a new env called
   `itstools` (your mycoai env is not touched). It tests the GPU with a real computation.
   Then it looks for the harness inputs on this machine. Anything it can't find, it
   rebuilds from UNITE+INSD 2024 (the dnabarcoder release, Zenodo 13336328; up to about
   2.2 GB to download, resumable) with the harness's own scripts. It checks each input
   against the published sizes and truth tables and puts everything in `~/revision_work`.
4. Start everything:

       cd ~/revision_work && nohup bash ~/revision_kit/run_all.sh > run_all.out 2>&1 &

5. Send me `~/revision_work/revision_results.zip`. A first one appears when part 1
   finishes (`tail ~/revision_work/run_all.out` shows when); the final one at the end.

## What run_all.sh does

| step | what | log | time (rough) |
| --- | --- | --- | --- |
| overlap audit | every query against MycoAI's own training data (R1.2, R4.3-4); runs alongside the rest | overlap.out | 1-2 h incl. the 918 MB download |
| part 1 | token-window check (R4.8); alignment and SINTAX at the same locus and across loci (R3); identical-record references (R1.3); HiTaC refits; a reproduction check against the published per-query results; MycoAI-CNN retrained at each locus; a BERT timing benchmark | part1.out | about 1 h |
| BERT | MycoAI-BERT retrained at each locus, if the benchmark projects 24 h or less per model (a GPU makes this short) | bert.out | GPU: 1-3 h |
| part 2 | the new perturbation arms below, every method on every arm (R4.6), the ITS1 run (R4.15), HiTaC's confidence filter and extra MycoAI scores (R1.6, R3, R4.11-12) | part2.out | GPU: 1-2 h; CPU: 4-6 h |
| part 3 | matched references (the paper's full-ITS reference with each record's own ITS2: same records at both loci, every genus kept) with all five methods (R1.3, R3.3-4, R4.1); the label on each query's nearest MycoAI training sequence (R1.2, R2.1, R4.3-4); the released models on MycoAI's own test sets against the published results (R4 minor 8); unseen families and five repeated one-per-genus draws (R4.4, R4.14); BERT's token window on the new arms (R4.8); BERT's training time on the CPU alone, projected from two short epochs (R4 minor 7) | part3.out | GPU: 3-4 h, mostly BERT |
| part 4 | HiTaC's confidence filter refitted to the paper's own references, so HiTaC has a novelty score in the Table 1 setting (R1.6, R3, R4.11); run on its own: `nohup bash ~/revision_kit/run_part4.sh > ~/revision_work/part4.out 2>&1 &` | part4.out | CPU: 3-4 h |

`revision_results/repro_check.txt` says whether this machine reproduces the paper:
alignment should match the published hits for essentially every query; SINTAX for
nearly all (its bootstrap is random); HiTaC depends on its version.

The new arms (all on the full-ITS queries, keeping the native layout
[upstream][ITS2][LSU remnant] unless noted):

| arm | what changes | reviewers |
| --- | --- | --- |
| far | upstream region (ITS1 + 5.8S) swapped for a length-matched donor's from another phylum; 3 donors per query | R1.4, R4.6 |
| near | the same, donor from the query's own order but another family | R4.6 |
| dishuf | own upstream region shuffled, dinucleotide counts kept | R4.9 |
| k4shuf | own upstream region shuffled, 4-mer counts kept (the CNN's input barely changes) | R4.9, the paper's own §6 test |
| gcpad | upstream replaced by random sequence of the same length and GC | R1.4, R4.9 |
| trunc | 25/50/75/100% of the upstream region removed from the 5' end, or of ITS2 from the 3' end (2,000 queries) | R4.9 |
| mask | 50 bp windows set to N, every 25 bp, labelled ITS1 / 5.8S / ITS2 (500 queries) | R4.10 |
| amp | amplicon-like ITS2: from the gITS7/fITS7 site in 5.8S to the record's end | R3 p16-17 |

## If something goes wrong

- **Setup prints a PROBLEM line:** send me the setup output.
- **GPU "Driver/library version mismatch":** the NVIDIA driver was updated without a
  reboot. If setup's GPU test passes anyway, nothing to do. If it fails, the kit uses the
  CPU; after a reboot, rerun setup to use the GPU.
- **BERT skipped as too slow:** `cd ~/revision_work && EPOCHS=10 nohup bash ~/revision_kit/run_bert.sh > bert.out 2>&1 &`
  (the same number of epochs is used for both loci).
- **One step only:** `run_part1.sh`, `run_bert.sh`, `run_part2.sh`, `run_part3.sh`,
  `05_overlap_audit.sh` and `collect_results.sh` each run on their own, in that order of
  dependence. Every step skips work whose output already exists, so rerunning `run_all.sh`
  only does what is missing; delete an output to redo its step.
- `bash ~/revision_kit/00_check.sh` shows what the kit will use.

## Notes

- `kit.local.conf` holds what setup found (paths, threads, GPU). `bin/` holds small
  launchers for tools that live in other conda envs.
- `ref_data/` holds the published truth tables, label space, donor assignments and
  per-query results that setup and the reproduction check compare against; `harness/`
  holds the repo's own builders for the references and the paper's arms.
- `mycoai_compat.py` holds the two Appendix A workarounds (wandb login, unpickling) and an
  offline stand-in for the wandb run MycoAI's trainer opens, so training needs no wandb
  account.
- `03_train_mycoai.py` follows `mycoai/scripts/train.py` from mycoai-its 0.0.5 (same
  encoders, architectures, loss, label smoothing, optimizer, batch size and 50 epochs),
  except that duplicate sequences are kept and the 10% validation split is fixed by record
  id, so both loci train on exactly the same records. Each run writes a `*_trainlog.json`
  (wall time, device, GPU, peak memory, per-epoch validation accuracy) for the compute
  table Reviewer 4 asked for; `logs/versions.txt` records every tool version.
