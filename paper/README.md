# Paper — *StragglerPolicy: Straggler-Aware Elastic Membership for Decentralized Training*

arXiv-ready preprint (cs.DC / cs.LG) describing `churn`'s StragglerPolicy, the
deterministic simulator it is evaluated in, and the real-code gloo validation.

## Files
- `churn.tex` — the paper (two-column `article`, self-contained).
- `references.bib` — bibliography. **Verify arXiv IDs / venues before submission.**

## Build
Requires a TeX distribution with `algorithmicx` and `tikz` (TeX Live / MacTeX).

```bash
pdflatex churn
bibtex   churn
pdflatex churn
pdflatex churn
```

Or drop both files into a new [Overleaf](https://overleaf.com) project and compile
(no local install needed).

## Claims hygiene
The `4.59×` headline is a **simulator** result and is labeled as such throughout;
the real `torch.distributed`/gloo validation (`1.32×`, directional) is the
credibility anchor. Keep that provenance intact in any derived abstract, slide,
or social post — do not collapse the two numbers into one unqualified claim.
See `../integration/results/REPORT.md` for the validation artifact.
