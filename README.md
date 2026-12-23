# WSP-EEG

**Weight-Space Programming for personalized EEG decoding** · v1.0.0

Can a language model write an EEG spatial filter from three labeled trials per class? This CPU study tests where personalization resides by exchanging only the written matrices between participants. GPT supplies up to 48 signed numbers per person. Signal processing code computes whitening, templates and class centroids. Inference and replay run locally without an API key.

[All 86 participant records](reference/participants.csv) · [Dataset means](reference/summary.csv) · [Exchange tests](study/results/assignments.csv) · [Generation protocol](study/GENERATION.md) · [中文说明](README.zh-CN.md)

![Calibration summary, three spatial outputs and CPU decoding](paper/figures/program.svg)

## Reproduce

Use Python 3.11 and a recent curl on PATH. Run from the repository root. The quick check uses only the standard library. It compares the working tables against the frozen v1 reference, recomputes participant averages and checks the original 12JFPM coefficient seals.

~~~bash
python check.py
~~~

For signal-level replication, review the source terms below and allow several GB for downloads and temporary files. Use a fresh checkout since replay replaces generated tables. GPU, MATLAB and an LLM service are unnecessary.

~~~bash
conda create -n wsp-eeg python=3.11 -y
conda activate wsp-eeg
python -m pip install -r requirements.txt
python study/replay.py --prepare --original
python check.py --raw
~~~

The full command downloads or reuses cached recordings, prepares splits, recomputes the original FB-eTRCA baseline and four rotations, replays all written filters, recomputes ablations and permutation tests, and checks the decisions. The final check compares every participant metric to v1. Numerical routines and library versions can affect near-tied decisions. For the original study alone run the following in order.

~~~bash
python 12JFPM/download.py
python 12JFPM/v2_reference.py
python 12JFPM/v3_eval.py
python 12JFPM/v3_eval.py --rotate
python 12JFPM/v3/summarize.py
python 12JFPM/v3/validate.py
~~~

Once data and original logs exist, run `python study/replay.py` for the extension and ablations. Optional figure regeneration uses `python -m pip install resvg-py==0.5.0` followed by `python paper/figures.py`. The four editable SVGs are included.

## Results

Balanced accuracy in percent, averaged across people within each dataset. The last column subtracts average performance with every other participant's matrices from performance with the recipient's own matrices, in percentage points. All other recipient statistics stay in place.

| Dataset | IDs | Classes | Test epochs | Baseline | WSP | Own minus donor |
|---|---|---:|---:|---:|---:|---:|
| [12JFPM](https://github.com/mnakanishi/12JFPM_SSVEP) | 01–10 | 12 | 1,440 | 89.44 | 93.06 | +14.60 |
| [Benchmark](https://zenodo.org/records/14865172) | 01–10 | 40 | 1,200 | 94.17 | 96.58 | +14.85 |
| [Dong](https://zenodo.org/records/18847318) | 01–10 | 40 | 397 | 32.65 | 49.72 | +19.24 |
| [MAMEM III](https://physionet.org/content/mssvepdb/1.0.0/) | 01–11 | 5 | 1,210 | 22.68 | 22.30 | +0.31 |
| [IV-2a](https://lampx.tugraz.at/~bci/database/001-2014/) | 01–09 | 2 | 1,183 | 59.98 | 60.27 | +5.84 |
| [IV-2b](https://lampx.tugraz.at/~bci/database/004-2014/) | 01–09 | 2 | 2,241 | 57.77 | 56.52 | −1.73 |
| [EEGMMIDB](https://physionet.org/content/eegmmidb/1.0.0/) | 01–09 | 2 | 270 | 60.92 | 60.16 | +4.59 |
| [BNCI-008](https://lampx.tugraz.at/~bci/database/008-2014/) | 01–08 | 2 | 32,640 | 53.41 | 53.72 | +2.27 |
| [BNCI-009](https://lampx.tugraz.at/~bci/database/009-2014/) | 01–10 | 2 | 16,320 | 57.25 | 60.85 | +2.66 |

**Scope.** The 86 dataset-local records cover every evaluated participant. Benchmark, Dong and EEGMMIDB are file-order subsets. No identity correspondence across datasets is assumed. There are 3,195 calibration and 56,901 primary test epochs. Three Dong test epochs repeated calibration waveforms and were removed from all methods. MAMEM III is offline because calibration can extend beyond some test events. P300 scores describe flashes, not spelled characters. Test flashes may overlap. The unit of analysis is the participant.

**Protocols.** [SSVEP](study/ssvep/README.md) uses a one-second five-band template matcher and FB-eTRCA. [Motor imagery](study/mi/README.md) uses left versus right log power and a two-band CSP + LDA baseline. [P300](study/erp/README.md) uses binned voltage and shrinkage LDA. See [filter bank source](https://github.com/mnakanishi/TRCA-SSVEP), [data citations](paper/datasets.bib) and [related work](paper/related.bib).

## What do the weights capture?

![Exchanging singular values or input directions on 12JFPM](paper/figures/factors.svg)

On 12JFPM, transferring singular values gives 92.11% and transferring input axes gives 79.10%. [Three fresh GPT writes](study/results/regeneration.csv) yielded 93.47%, 93.33% and 93.33%. The [scaled eigenvector reader](study/results/rounded.csv) is within 0.35 points of WSP on eight datasets. The original study was developed with earlier scores available. These exploratory comparisons measure personalization and do not establish superiority over analytical methods.

- [12JFPM windows and folds](12JFPM/v3/summary.csv) · [Ablations by participant](study/anchor/subjects.csv) · [Full donor matrix](study/anchor/matrix.csv)
- [Spatial factor swaps](study/results/factor_swap.csv) · [Individual donor results](study/results/) · [Permutation implementation](study/assign.py)
- [Core features](study/features.py) · [Readouts](study/evaluate.py) · [Independent score checks](study/verify.py)

## Provenance and license

GPT assisted with implementation, writing, analysis and the direct generation of the numerical matrices. Replay uses archived coefficients. New model sessions may produce different values. The project includes original code under the [MIT license](LICENSE). Original dataset licenses and attribution requirements remain with their providers. Raw EEG, prepared waveforms and individual trial archives are excluded from Git. Do not attempt to identify participants. This is an offline research implementation.
