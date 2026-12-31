# Step 2 catalog comparison

The base is `f7b9878ba935a367879a9aec031417b16663f0e1`. The head is
`3385622011844818f43927661bd7b63cd4468061` with the round 1 review fixes.
Both builds use the same corrected setup-prefix frontier. The 88 fp128
schedule rows are byte-identical between those builds apart from the v9 tags.

Regenerate both catalogs with `scripts/generate-schedule-artifacts.sh
--catalog-snapshot artifacts/schedule-catalog.tsv`. Set `BASE` to the base
catalog TSV path and run this join from the head checkout.

```sh
awk -F '\t' '
  BEGIN { OFS = FS
    print "family", "logical_key", "base_proof_bytes", "head_proof_bytes", "delta_bytes", "cause" }
  FNR == 1 || $1 !~ /^fp(32|64)_/ { next }
  NR == FNR { base[$1,$2] = $6; next }
  { if (!(($1,$2) in base)) exit 1
    print $1, $2, base[$1,$2], $6, $6 - base[$1,$2], "-" }
' "$BASE" artifacts/schedule-catalog.tsv > specs/evidence/galois-collapsed-packing/step2-catalog-comparison.tsv
```

The byte counts are planner estimates. I annotated increases after checking
each row against the sum of the nonterminal layouts, opening reductions,
Stage 3 payloads, terminal response and grinding plan. Recursive schedules
minimize setup capacity and then first-direct capacity before proof cost.
