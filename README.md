# Continuous Split-State Non-Malleable Codes for Quantum Messages

## Statistical capacity and a computational phase transition

Qian Peng and Peiwei Wu · December 31, 2026  
[Read the preprint](main.pdf) · [LaTeX source](main.tex) · [Verification program](verify.py) · [Citation](CITATION.cff)

Two laboratories receive the shares of one quantum message. Each live call consumes the submitted systems. Acceptance allows a further call, and the first rejection permanently disables the decoder. The observer retains the entire ordered record and the untouched reference. An ideal record can deliver the input once, with jointly entangled replacements in other successful slots.

### Rates

The rate counts message qubits per stored bit or qubit across both shares. The public setup is separate.

| Security requirement | Horizon and allocation | Result |
| --- | --- | --- |
| Vanishing full diamond error | Fixed `T ≥ 1`, unrestricted lengths | Capacity `1/(T+1)` |
| Vanishing full diamond error | Any diverging horizon | Limiting rate zero |
| Computational indistinguishability | Polynomial horizon, unrestricted lengths | Rate tending to one |
| Computational indistinguishability | Polynomial horizon, equal lengths with one classical share | Rate `1/2 − 1/(2(λ+1))` |

Part I allows arbitrary commuting laboratories, including infinite-dimensional representations. Its converse uses only finite-dimensional spatial strategies. The broadcasting calculation explains why requiring several faithful reads would change the problem.

Part II assumes post-quantum decisional plain LWE with the polynomial modulus and error law in Section 12. It uses a fresh uniform public common reference string and one persistent decoder bit. The two computational limits are optimal for the indicated allocations. The optimal computational rate with two unrestricted quantum shares of equal length remains open here.

Section 1 defines the observation and states both theorems. Section 17 gives the loss both for individual hybrid steps and for uniform padded selection. Section 19 specifies the scope of the calculations. Appendices A–G prove the auxiliary estimates for Part I. All proofs and references are in the single LaTeX source.

### Reproduction

From this directory, check the six distributed files before rebuilding the PDF.

```sh
shasum -a 256 -c SHA256SUMS.txt
python3 -I -B -W error verify.py
```

Both suites run in a single Python 3 process using only the standard library. They use deterministic examples and exact arithmetic. A successful run ends with `PASS (exact finite checks only)`.

- The statistical suite checks Bell scores, single-slot inversion on matrix units, coherent histories with matching gauge indices, stopping, a row-span projection example and a finite minimization under the assumed entropy inequalities.
- The computational suite checks parameter arithmetic, sampling, small opening distributions, authentication, signed headers and joint records. The first-use environment is checked on all input matrix units with the key forgotten. The later same-key test checks weights on basis inputs and one joint Bell effect. The program averages squared per-key trace norms.

The asymptotic estimates and security reductions are proved analytically. The program does not assess LWE hardness or certify a cryptographic implementation.

To rebuild the paper, use [Tectonic](https://tectonic-typesetting.github.io/). A first build may fetch standard TeX packages. A rebuilt PDF can have different metadata and a different checksum.

```sh
tectonic main.tex
```

### Attribution and licensing

The manuscript is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [MIT license](LICENSE) applies to the new software. Adapted material retains its original CC BY 4.0 attribution.

The paper develops the single-use arguments of Peng and Wu, [Exact Capacities of Quantum Split-State Non-Malleable Codes for Commuting Operators](https://doi.org/10.5281/zenodo.25826750), for repeated submissions, a single possible delivery and an ordered quantum record. The classical advice and reductions, along with parts of the sampler, shift and signed-header examples, adapt their [classical-message continuous coding work](https://doi.org/10.5281/zenodo.25823447). Here the header determines a verification operation on a quantum register. The verification program includes the changed key lengths, both storage allocations and quantum continuation tests.

