# KinFold 0.1.0

KinFold partitions the proteins of many genomes into root-level orthogroups.
It is a single original C++17 program (`src/kinfold.cpp`, no external
libraries, CPU only, no GPU code). Entry point: `run.sh <proteomes.tar>
<out.tsv> <threads>`; `build.sh` compiles it.

## Algorithm

### 1. Homology search (own seed-and-extend search, no all-vs-all alignment)

* Sequences are read straight from the tar into one concatenated residue
  array with sentinels between proteins.
* **Seeds**: spaced seeds over a 10-letter reduced amino-acid alphabet
  (`AST | C | DENQ | KR | H | G | P | ILVM | FY | W`), several different
  spaced patterns ("shapes") of the same weight. Every seed of every protein
  is hashed into a bucket table (one table per shape; counting-sort layout:
  bucket starts + position list). Seeds with fewer than three distinct
  letters (low complexity) are skipped and buckets larger than a cap
  (`max(400, 24 x genomes)`) are dropped, which bounds the work caused by
  repeats and huge domain families.
* **Adaptive sensitivity**: the seed weight `w` is chosen from the input
  size (smallest `w >= 5` for which the expected number of random seed hits
  `R^2 * shapes * p^w` stays under a fixed budget of 6e10 and the expected
  number of random two-hit diagonals per query stays under 3000; `p` =
  measured per-position match probability of the reduced alphabet, `R` =
  residues). The bucket table has about `R/2 .. R` buckets (at most 2^27)
  and is built in parallel by giving each thread its own hash range.
  Small inputs therefore get short, sensitive seeds; large ones longer,
  more specific seeds. The number of shapes is 8 for up to 40 genomes and is
  reduced (6/4/2) for more genomes or >300 M residues, because the number of
  true homologous hits per query grows with the number of genomes.
* **Two-hit diagonal filter**: for each query protein all seed hits to
  proteins located *after* it in the input (each unordered pair is examined
  once) are collected as `(diagonal, query position)` keys, radix sorted, and
  only diagonals with at least two hits are kept. Each surviving diagonal is
  extended without gaps (BLOSUM62, x-drop 20).
* Per target the best ungapped HSP must reach 48 raw score; the diagonals of
  all HSPs within +-128 of the best diagonal define the alignment band.
* **Candidate selection**: for every protein (seen from both ends of each
  pair) the best `K` candidates per target genome are kept, ranked by
  ungapped score (`K = clamp(240/genomes, 3, 20)`, at most 400 per protein).
  A pair is aligned if either end selects it.
* **Gapped alignment**: banded affine-gap local alignment (BLOSUM62, gap
  open 11, extend 1) restricted to the HSP diagonal band +-24. The row
  update is split into an auto-vectorisable pass (diagonal and vertical
  moves, using a per-protein score profile shared by all its alignments)
  and a cheap running-maximum pass for horizontal gaps. Raw scores are
  turned into bit scores (lambda 0.267, K 0.041) and a pair is kept if
  `bits >= log2(Lq*Lt) + log2(mean proteins per genome / 1e-3)`
  (a symmetric E-value style cutoff).

### 2. Score normalisation (length and genome pair)

* Length: a global line `log10(bits) = a*log10(Lq*Lt) + b` is fitted
  through the top 5 % of hits in equal-count length bins (the idea used by
  OrthoFinder); the residual to that line is the length-normalised score.
* Genome pair: for each pair of genomes the 95th percentile of the
  residuals (histogram based, O(hits)) is used as that pair's level and
  subtracted, so that typical orthologues between close and distant genomes
  get comparable scores. Pairs with fewer than 40 hits use the global
  level; within-genome hits use the level of the closest other genome.

### 3. Graph construction

* Reciprocal best normalised hits (RBH) between genomes are found from
  per-protein per-genome best scores.
* Each protein gets a threshold `max(lowest RBH score, 0.5 * median RBH
  score)`. The median term makes the threshold robust against a single very
  weak RBH (typically a gene fragment), which otherwise opens the door to
  out-paralogues.
* An edge is kept if it is an RBH, or if its score reaches the threshold of
  either endpoint (this admits in-paralogues and co-orthologues).

### 4. Partitioning

* **Markov clustering** (own sparse implementation written for this tool:
  self loops with the column maximum, expansion by sparse column products
  with per-thread dense accumulators, pruning below 1e-4 and to the 120
  largest entries per column, inflation 1.5, convergence on the
  `max - sum of squares` chaos measure). Clusters are the connected
  components of the converged matrix.
* **Lineage-restricted cluster attachment** (root-level correction). A
  genome tree is built by average linkage from the genome-pair score levels.
  For each cluster B, its genome set is widened to the smallest tree clade
  containing it. If that clade leaves out at least `max(2, 20 % of genomes)`
  genomes, and the best hits of B's members in the left-out genomes fall
  consistently (>= 60 % of votes, >= that many distinct genomes) into one
  other cluster A, with mean normalised score >= 0.1 and >= 0.3 x A's mean
  threshold, B is attached to A. Rationale: a clade-restricted cluster
  whose relatives elsewhere all belong to one orthogroup is most
  parsimoniously a duplicate that arose after the root (in-paralogue clade,
  e.g. after a whole-genome duplication), a fragment, or a piece split off
  by clustering, whereas an out-paralogous family would be expected to have
  its own members across the root. Up to three rounds are applied.
* Every protein is written exactly once; proteins without edges become
  singletons. Output is deterministic (all parallel stages produce
  order-independent results and the merges are canonicalised by sorting).

### Scaling strategy for many genomes

* No genome-pair searches: one index, one pass over the queries.
* Work is bounded by the bucket cap, the seed-hit budget (seed weight grows
  with input size), the per-genome/per-protein candidate caps, the reduced
  shape count for many genomes and a per-query cap on stored candidates
  that shrinks with the number of proteins.
* Memory is linear in residues (index: 4 bytes x residues x shapes plus the
  bucket tables) and in the number of kept candidate pairs; the only
  genome-pair structure is a `G x G x 128` histogram (skipped beyond the
  point where it would exceed 2 GiB; then a global level is used and the
  attachment step runs without the tree; the tree, built with a simple
  O(G^3) average linkage, is also skipped above 1500 genomes).
* Nothing runs on a GPU.

## Workflow

Inputs: `<proteomes.tar>` (flat tar of `*.faa`), `<out.tsv>`, `<threads>`.

1. `run.sh` – picks the binary (`bin/kinfold_v3` when the CPU reports
   AVX2/BMI2/FMA, otherwise `bin/kinfold_base`; builds via `build.sh` if no
   binary exists) and executes it.
2. `build.sh` – compiles `src/kinfold.cpp` twice with g++ (`-O3`, baseline
   x86-64 and `-march=x86-64-v3`) into `bin/`.
3. `src/kinfold.cpp` – everything else, in this order:
   `read_tar`/`parse_fasta` (input) -> parameter selection -> `make_shapes`,
   `build_index` (seed index) -> prefilter loop (`seed_hash`,
   `radix_sort_hits`, `ungapped_extend`) -> per-protein candidate selection
   -> `build_profile`/`banded_sw` (gapped alignment) -> normalisation ->
   RBH thresholds and edge selection -> Markov clustering -> cluster
   attachment -> TSV output (`group_id<TAB>protein_id`).

Outputs: `<out.tsv>`; progress and stage timings go to stderr.
`tool.json` holds the tool metadata. Environment variables named `OG_*`
override individual parameters (used only for development experiments).

## References

No code was copied from any tool; the following published ideas informed
the design (read from memory of the literature, no source code consulted):

* Emms & Kelly (2015, 2019) OrthoFinder – length normalisation of bit
  scores by a fit to the top hits, RBH-derived per-gene thresholds, MCL on
  the resulting graph.
* van Dongen (2000) Graph clustering by flow simulation – the Markov
  clustering algorithm (re-implemented from the published description).
* Altschul et al. (1990, 1997) BLAST – two-hit seeding, x-drop ungapped
  extension, Karlin-Altschul bit scores; Henikoff & Henikoff (1992)
  BLOSUM62.
* Buchfink et al. (2015, 2021) DIAMOND and Steinegger & Söding (2017)
  MMseqs2 – reduced alphabets, spaced seeds and diagonal-based prefilters
  as general concepts.
* Remm et al. (2001) InParanoid – in-paralogue reasoning relative to an
  outgroup.
* Byrne & Wolfe (2005) Yeast Gene Order Browser – background on
  whole-genome-duplication paralogues, which motivated the attachment step.

## Development results

All measurements were made in this session on the supplied development set
`../dev/mini` (626 proteins, 6 genomes) and on synthetic scale-test inputs
generated by a throw-away script (random families mutated per genome; not
part of the tool). 8 threads, 64 GiB class machine.

Commands (from `work/`):

```sh
sh orthologs/build.sh
./orthologs/run.sh ../dev/mini/proteomes.tar out_mini.tsv 8
python - <<'PY'
import runpy
from pathlib import Path
score_run = runpy.run_path("../score.py")["score_run"]
dev = Path("../dev/mini")
print(score_run(dev, Path("out_mini.tsv"), dev, None))
PY
# synthetic scale tests (generator script kept in work/synth/, outside the tool)
python3 synth/gen.py full 20 5000 synth/full20     # 20 genomes x 5000 simulated families
python3 synth/gen.py full 8 3000 synth/full5       # 8 genomes x 3000 simulated families
python3 synth/gen.py many 300 synth/many300        # mini proteins mutated into 300 genomes
/usr/bin/time -v ./orthologs/run.sh synth/full20/proteomes.tar out_full20.tsv 8
/usr/bin/time -v ./orthologs/run.sh synth/many300/proteomes.tar out_many300.tsv 8
```

Development history on `../dev/mini` (weighted pair F1 / precision / recall):

| version | F1 | P | R |
|---|---|---|---|
| OrthoFinder-style graph + own MCL (first working version) | 0.928 | 0.946 | 0.912 |
| + robust RBH threshold (median term), no attachment | 0.951 | 1.000 | 0.906 |
| + cluster attachment without genome tree | 0.975 | 0.953 | 0.997 |
| + cluster attachment restricted to tree clades (submitted logic) | 0.998 | 1.000 | 0.997 |

Final measurements with the submitted code (8 threads unless noted):

| input | proteins / genomes / residues | wall time | peak RSS | weighted pair F1 (P / R) |
|---|---|---|---|---|
| `../dev/mini` (supplied, real) | 626 / 6 / 0.31 M | 0.17 s | 39 MB | 0.9984 (1.000 / 0.9968); 99 of 100 families exact, 101 groups |
| synthetic `full20` | 111,474 / 20 / 47 M | 56.4 s | 2.9 GB | 0.9992 (1.000 / 0.9984) against the simulation's own families |
| synthetic `many300` (mini proteins mutated into 300 genomes) | 187,800 / 300 / 94 M | 6 min 33 s | 4.9 GB | not scored (no meaningful truth) |

Stage times for `full20`: index 9 s, prefilter 38 s (5.5 G seed hits,
0.54 G ungapped extensions), gapped alignment 8 s (2.86 M pairs, 88 G
cells), normalisation + graph + MCL + attachment < 1 s. For `many300`:
index 17 s (measured before index construction was parallelised by hash
range; not re-measured), prefilter 105 s, gapped alignment 228 s (49.4 M
pairs), MCL 22 s.

`full20` with 4 threads: 1 min 49 s, 2.9 GB, output byte-identical to the
8-thread output.

The synthetic sets only test scale and plumbing; their accuracy numbers say
nothing about real data. The mini output is byte-identical for 1 and 8
threads and for the baseline and AVX2 builds (checked with `cmp`).

Measured trade-offs during development:

* Using each unordered pair once in the prefilter and raising the ungapped
  candidate threshold from 40 to 48 cut `full20` from 111 s / 5.7 GB to
  56 s / 2.9 GB with the same F1 on mini and on `full20` (0.9992 both
  times); on an 8-genome synthetic set the threshold change removed 83 % of
  the gapped alignments and 0.26 % of the significant hits.
* A first 300-genome run with 8 shapes had not finished its prefilter after
  about 4.5 minutes and was stopped; reducing the shape count for many
  genomes (a second attempt with 2 shapes but seed weight 7 was also
  stopped after about 4 minutes in the prefilter) and lowering the seed-hit
  budget from 2.5e11 to 6e10 gave the 6.5 minute run above (2 shapes,
  weight 8).

Sensitivity of the mini result to parameters (one changed at a time via
`OG_*` environment variables, e.g. `OG_INFL=2.0 ./orthologs/run.sh ...`;
swept before the last prefilter refactoring and not repeated after it): MCL
inflation 1.2 / 2.0 -> 0.998, 3.0 -> 0.995; median factor 0.3 -> 0.973,
0.7 -> 0.998; seed weight 5 or 7, 4 shapes -> 0.998; no genome-pair
normalisation -> 0.975.

Not measured: accuracy on real full proteomes and on any hidden set (only
the mini set is supplied; no other real data was used), comparison against
the reference tools (not installed, not allowed), thread counts other than
1 (mini only), 4 and 8, and runtime on real proteomes of more than 626 proteins
(synthetic sequences lack real low-complexity regions and large domain
families, so real runtimes may differ).

## Limits

* The parameters were tuned on one small yeast panel; the attachment step
  assumes that clade-restricted clusters whose relatives sit in one other
  cluster are post-root duplicates. Ancient paralogues that were lost in a
  whole clade will be merged with their sister family, and the step needs
  at least 3 genomes (it is skipped for 2).
* The genome tree is a quick average-linkage tree from score levels, not a
  phylogeny; a wrong tree makes the attachment step either too timid or
  too eager.
* No composition-based score correction and only a crude low-complexity
  seed filter; strongly biased proteins may collect spurious hits.
* Sensitivity is that of a two-hit seed search: very divergent homologues
  (roughly below 25-30 % identity, or without two seeds on one diagonal) are
  missed, more so for large inputs where seeds are longer and for more than
  40 genomes where fewer shapes are used.
* Banded alignment: indels larger than the band (HSP diagonal span +-24,
  at most +-128 around the best diagonal) are not bridged; only the best
  local alignment per pair is scored (no multi-HSP sum).
* 32-bit positions: total input must stay below about 4.29 billion
  residues; proteins longer than 1,048,575 residues are not supported.
* Memory grows with residues x shapes (about 0.6 GiB per 10 M residues at 8
  shapes including bucket tables) plus candidate pairs; candidate caps
  bound this but very large inputs need tens of GiB.
* CPU only (`cpu` / `protein` profile). x86-64 Linux with g++ (C++17) and
  pthreads is assumed.
