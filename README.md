# Continuous Split-State Non-Malleable Codes for Quantum Messages

## Statistical capacity and a computational phase transition

Qian Peng and Peiwei Wu · December 31, 2026  
Corresponding author [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)  
[Zenodo series DOI](https://doi.org/10.5281/zenodo.25829526) · [Manuscript source](main.tex) · [Verification program](verify.py) · [Citation](CITATION.cff)

Two laboratories can submit one half of their own Bell pair, deliver the original message, and then submit the other half. The first and third answers can be entangled even when the second answer preserves every correlation with the reference. The paper asks how much storage is required to simulate this entire ordered record.

The laboratories receive one encoding and can keep private memory. Each call consumes the submitted systems. The decoder returns the answer to the observer and reveals only continuation or death to the laboratories. Rejection permanently disables decoding. The simulator can route the input at most once. The observer sees the public data, the untouched reference and the whole record. The private route and laboratory memories remain hidden.

## Rates and quantifiers

The rate divides message qubits by all stored bits and qubits, including padding. CQ means that one share is classical and only the other contains qubits. In a QQ pair, both contain qubits. The public reference string (CRS), when present, is independent, uniform and fresh per computational issuance.

| Part | Model | Allocation | Horizon | Limiting rate |
| --- | --- | --- | --- | --- |
| I | Statistical | Two shares | Fixed T | 1/(T+1) |
| I | Statistical | Two shares | T tending to infinity | 0 |
| II | Public CRS | CQ, unequal | Every polynomial | 1 |
| II | Public CRS | CQ, equal | Every polynomial | 1/2 |
| III | No setup | Three shares of lengths b, m, m | Every polynomial | 1 |
| III | No setup | Three shares of lengths b, b/2, b/2 | Every polynomial | 1/2 |
| III | No setup | Three equal shares | Every polynomial | 1/3 |
| IV, Result B | Public CRS | QQ, equal | Every polynomial | 1 |
| IV, Result A | No setup | CQ, unequal | Every T up to a prescribed polynomial bound | 1 |
| IV, Result A | No setup | CQ, equal | Every T up to a prescribed polynomial bound | 1/2 |

**Statistical capacity.** For fixed T a uniform polynomial-time family attains the limit in full diamond norm against arbitrary commuting laboratories. Section 10.4 chooses the largest power of two $g$ satisfying $g^{128}\le\lfloor\log_2 n\rfloor$. It bounds the rate deficit and the error by $O_T((\log N)^{-1/128})$. The converse uses finite spatial strategies and remains valid with a finite independent public CRS. With a prescribed set of lengths, mandatory coverage gives limiting lower capacity $1/(1+\limsup T)$. Free subsequence selection gives $1/(1+\liminf T)$.

**Computational security.** Parts II–IV assume the explicit post-quantum decisional plain LWE distribution in Section 12. The laboratories and joint tests are spatial quantum polynomial-time circuits. The scheduler and reduction have the permitted sizes and horizon. Uniform security requires efficient preparation of the entire experiment. One instance-independent polynomial-size quantum advice state requires the matching nonuniform assumption. Conditional on the public data, the joint message and reference, the shared laboratory resource, and fresh private encoding randomness satisfy a three-factor product law. Parts II and III also describe a separate instrument formulation for correlated inputs. The computational bounds give negligible advantage in the security parameter without a specified exponential rate in storage.

**Result B.** Each share has $b$ qubits and $H$ classical bits, where $b=\lambda^2(H+a+2\lambda)$ and $k=2b-a-2\lambda$. Even charging the string once, the rate tends to one. Section 25 bounds the ratio of public bits to payload by $9\lceil\log_2\lambda\rceil/\lambda$. At $\lambda=16$ there are 117,003,912,093,696 wires per share, 233,097,287,940,576 payload qubits and 355,142,256,295,936 public bits. The construction is asymptotic. It gives a conditional counterexample to a half-rate upper bound for two equal quantum shares with public setup.

**Result A.** Choose the horizon bound first, then choose the code family. Its word length depends on that bound. Even the padded rate exceeds the statistical ceiling eventually for each covered fixed T ≥ 2. A single two-share family without setup covering all polynomial horizons remains open. Section 30 proves a conditional implication and a necessary rectangle-union estimate for the proposed sufficient condition. The Arthur–Merlin equivalence concerns the rectangle estimate alone.

## Reading guide

- Section 1 defines the experiment and states the five theorems. Sections 2–11 and Appendices A–G give the statistical capacity proof.
- Sections 12–18 introduce signed headers, authentication and the first verification with a retained key. Sections 19–24 handle three shares without setup. The intermediate extraction estimate traces out the X-side memory and retains at most one selected changed label.
- Sections 25–27 analyze the coherent opening and its success weight. Sections 28–29 give the simultaneous list lemma, including the centered-moment and seed-transfer arguments, and apply it to the prescribed-horizon code.
- Sections 30–32 discuss the remaining question, storage restrictions, error scales and the exact scope of the calculations.

## Verification

Run the following command from this directory with Python 3.9 or later. The program uses only the standard library.

```sh
python3 -I -B -W error verify.py
```

A successful run exits with status zero and ends with `PASS (exact finite checks only)`. The checks use integers and rational arithmetic. They cover small channels, stopping and authentication identities, sampler intervals, signed headers, matched prefixes, paired openings, field characters, 24 ordered resolvent cases, a fourth-moment example, local rectangle identities and 2,500 signed comparisons with unchanged pairs. They also check dyadic schedule boundaries, public storage ratios at eleven security parameters and 44 choices of security parameter and horizon bound.

The script does not prove the asymptotic estimates or security reductions, implement the full alternating extractor, decide the open all-horizons condition, or test LWE hardness. The source contains the proofs and bibliography in one file. No external figures, bibliography database or companion manuscript is needed to typeset it.

## Attribution and licensing

The manuscript is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [MIT license](LICENSE) covers the new software. Adapted material retains its original attribution under CC BY 4.0.

The transmission and frame arguments build on Peng and Wu’s [single-use quantum capacity paper](https://doi.org/10.5281/zenodo.25834184). Their [classical-message paper](https://doi.org/10.5281/zenodo.25823447) supplies separating advice, classical reductions and parts of the sampler, shift and signed-header examples. The equal-share construction uses the [encryption commitment of Gunn, Ju, Ma and Zhandry](https://arxiv.org/abs/2210.05138v2). The self-contained list proof adapts the [centered-moment method of Cheng and Wu](https://arxiv.org/abs/2610.37122v2).
