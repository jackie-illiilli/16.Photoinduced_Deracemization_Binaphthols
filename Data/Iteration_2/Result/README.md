# Round 9 data note

[Round 9](./BINOL_result_0009.csv) contains 50 measured reactions. **All 50 have values for `Binol`, `Ligand`, `R` and `S`.** Only one of them appears in the [final cumulative file](./BINOL_result_sum_0014.csv).

The [original CSV at commit `0c3408e`](https://github.com/jackie-illiilli/16.Photoinduced_Deracemization_Binaphthols/blob/0c3408e9cb5ff22bd776424a6ed00e1e3554dee3/Data/Iteration_2/Result/BINOL_result_0010.csv#L6) used a different round number and molecule IDs. Its fifth column had no header. The current CSV restores that column verbatim while retaining the current IDs, measurements and row order. The only annotation is `configuration?` on line 6, the fifth data row. It is a question recorded in the source. The configuration remains unverified here.

The aggregation step in [the active learning notebook](../../../2_ActiveLearning.ipynb) applies `dropna()` to each input file before concatenation. pandas reads the unnamed column as `Unnamed: 4`. Its 49 blank cells cause the corresponding rows to be omitted. The annotated row is the only one retained. This reproduces the increase from 433 records after round 8 to 434 after round 9.
