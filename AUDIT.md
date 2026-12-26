# OE 0.1.0 audit and 0.2.0 migration

Baseline [860d0ea](https://github.com/virchow-zhang/virt_overexpression/tree/860d0ea59dc0aeb564a286efae00f562ce84e138).
Tested against the [virt_knock 0.6.3 merge](https://github.com/virchow-zhang/virt_knock/commit/96f92aa0e51627c7b448ba6c81ac0457faa7c58e).

| Finding in 0.1.0 | Resolution in 0.2.0 |
|---|---|
| Incoming regulation was labeled as row-first after the WT transpose. Copying a fallback column over a row reversed edges and could erase inhibition. | Incoming uses columns. Outgoing uses rows. A fallback scales the original axis. |
| A joint scenario could multiply a shared edge repeatedly and depended on target order. | Select and scale from the immutable WT. Deduplicate names and reject unknown targets. |
| A fold of 1 could change the graph through a fallback. | Explicit identity and neutral statistical output. |
| Absolute correlations promoted negative associations, used expression row positions and reduced empty arrays. | Opt-in positive correlations only, aligned labels, bounded rank blocks, no invented scale for an empty graph. |
| Pandas 3.1.2 raised a read-only array error on diagonal writes. | Work on a private floating-point copy. Require a finite WT with matching axes and zero diagonal. |
| The batch example failed at import and inferred input orientation from shape. It reused results by filename. | Shared API and explicit orientation, stage-specific state, atomic score writes and summaries including cached targets. |
| The former enrichment wrapper could relax the adjusted cutoff through its backend. | Combined enrichment honors the requested FDR and reports missing results. |
| The dependency range allowed incompatible backend APIs. README speed claims came from a different workload. | Pin the backend, add tests and supply a CPU/CUDA comparison harness. |

Original failures for the batch import, read-only diagonal and empty correlation
case were reproduced locally. Other baseline findings follow from source
inspection. Regression tests use synthetic matrices and mocked enrichment.
They cover algebraic invariants and software behavior, not biological validity.
Existing results and WT caches should be regenerated. The new default uses
CPM, exact PC regression, q=0.9, CP decomposition and R-style random streams.
The 4090 measurements of the older knockout branch do not apply to OE.
