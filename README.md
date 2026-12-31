# Continuous Split-State Non-Malleable Codes for Quantum Messages

## Statistical capacity and a computational phase transition

Qian Peng and Peiwei Wu · December 31, 2026  
Corresponding author [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

[Manuscript](main.pdf) · [LaTeX source](main.tex) · [Exact finite checks](verify.py) · [Citation](CITATION.cff)

A pair of laboratories can submit two halves of their own Bell pair on either side of a successful delivery of the original message. An observer testing all three answers can see correlations missed by separate tests of the slots. We ask how much storage is needed to simulate the complete ordered record, including its first rejection and an untouched reference for the input.

The laboratories start with one encoding. Each call consumes the submitted systems. The laboratories retain private memory and learn only whether the decoder remains live. Rejection causes permanent erasure. The simulator can route the input once and supply jointly entangled replacements in the remaining successful slots. The observer sees neither a delivery flag nor the private memories.

## Results

The rate counts message qubits divided by the total number of stored bits and qubits, including padding. A public common reference string (CRS), when used, is charged separately.

| Part | Security and setup | Stored lengths | Limiting rate |
| --- | --- | --- | --- |
| I | Statistical, fixed T, two shares | Unrestricted | 1/(T+1) |
| I | Statistical, diverging T, two shares | Unrestricted | 0 |
| II | Computational, fresh uniform CRS | Unequal, one share carries qubits | 1 |
| II | Computational, fresh uniform CRS | Two equal shares, one classical | 1/2 |
| III | Computational, no setup | b, m, m | 1 |
| III | Computational, no setup | b, b/2, b/2 | 1/2 |
| III | Computational, no setup | b, b, b | 1/3 |

Part I proves capacity in full diamond norm. Its converse uses finite-dimensional spatial strategies and its construction covers arbitrary commuting laboratories. A finite independent public CRS does not change that capacity.

For a varying horizon, Section 10.3 distinguishes two ways of choosing storage lengths. On a prescribed sequence, the supremum of limiting lower rates is $1/(1+\limsup_j T(N_j))$. Requiring every sufficiently large length gives the all-integer limsup. If the family can choose its own lengths, the value is $1/(1+\liminf_N T(N))$. An infinite limit in either denominator gives zero. For example, with one call at even lengths and two at odd lengths, covering all lengths gives 1/3 and choosing even lengths gives 1/2.

Parts II and III assume the explicit post-quantum decisional plain LWE distribution of Section 12. Each family works against efficient laboratories and joint tests for every polynomially bounded horizon. The uniform experiment supplies the reduction with both the payload length and the horizon in polynomial time. The entire preparation must also be efficient. Nonuniform lengths and instance-independent polynomial quantum advice require matching assumptions. The statistical estimates do not depend on the dimension of the prior entanglement. The three-share resource starts independent of the joint input and reference and of the private encoding coins.

Both computational constructions store k + 2λ qubits in the first share. In Part III, P is the least power of two at least λ, with λ ≥ 16. The parameters are m = P^188, n = P^178, k = λ(2m + n + 2λ) and b = k + n + 2λ. The unpadded aggregate rate is exactly λ/(λ+1). The next two allocations use checked classical padding. These large polynomial powers give asymptotic constructions of theoretical interest.

## Release history

[v1.0.0](https://github.com/zxcipo753/continuous-quantum-split-state-nmc-phase-transition/releases/tag/v1.0.0) established the two-share statistical capacity and the two-share construction with public setup. **v1.1.0** adds the three-share construction without setup in Sections 19–24, together with finite checks for the prefix comparison and seed initialization.

## Reading guide

- Section 1 defines the record and states the three theorems. Sections 2–11 and Appendices A–G give the statistical arguments.
- Sections 12–18 cover the public setup, a signed header and the comparison that retains the verification key on acceptance.
- Sections 19–24 remove setup. On a match, the other two returns identify the first laboratory’s marked prefix. Two operator inequalities allow disclosure of the preceding prefix during extraction and bound the mass of a correct guess after that copy is removed. The label construction handles a correlated initial seed.
- Section 25 leaves open whether two shares without setup suffice in this quantum experiment and whether one half is the computational upper bound for two equal unrestricted quantum shares. Section 26 details the scope of each finite check.

## Reproduction

Check all seven files listed in [the manifest](SHA256SUMS.txt) before rebuilding the PDF. These include the [Zenodo metadata](.zenodo.json), the [license](LICENSE) and the compiled manuscript. The verifier uses the Python 3 standard library and deterministic integer and rational arithmetic.

```sh
shasum -a 256 -c SHA256SUMS.txt
python3 -I -B -W error verify.py
```

A successful run ends with `PASS (exact finite checks only)`. The calculations cover small channel and authentication identities, signed headers, stopping, noncommuting prefix operators, nested match projections, a rectangular seed factor, toy label and fingerprint identities, parameter inequalities, and exact sampler intervals. The grid checks cover capacity, the grid-count bound and a numerical overlap inequality. In the nine-weight example the code checks individual membership for all 2,048 input coins and the counts of all 729 possible outputs.

The general proofs are analytic. The script does not implement the full alternating extractor, establish the security reductions, test LWE hardness or certify a practical implementation.

Build with [Tectonic](https://tectonic-typesetting.github.io/). The bibliography is included in the source. A rebuild can change the PDF creation time and checksum.

```sh
tectonic main.tex
```

## Attribution and licensing

The manuscript is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [MIT license](LICENSE) applies to the new software. Adapted material retains its original attribution under CC BY 4.0.

The single-output arguments draw on Peng and Wu’s [quantum split-state capacity paper, third release](https://github.com/zxcipo753/commuting-operator-full-quantum-split-state-nmc-and-capacity/blob/50899229c920455e695f2285fa8e2c541748a838/main.tex). Their [classical-message continuous coding paper](https://doi.org/10.5281/zenodo.25823447) supplies separating advice, classical reductions and parts of the sampler, shift and signed-header examples.

The [bounded-depth companion, Section 2](https://github.com/zxcipo753/bounded-depth-quantum-non-malleable-codes-commuting-operators/blob/4c4ffa1eb36abe07e4d2aa1bd8644561fa508128/main.tex#L318-L361) compares a whole list of labels simultaneously and sets parameters using its maximum length. Here Lemma 10 exposes at most one selected symbol. Lemma 11 uses that comparison to control a matched prefix with parameters independent of the horizon.
