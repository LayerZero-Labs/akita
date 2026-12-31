# Step 2 catalog comparison

The base is `f7b9878ba935a367879a9aec031417b16663f0e1`. The head is the
commit that updates this file and the accompanying catalog. Both use
the original setup-prefix frontier.
All 88 fp128 schedules are unchanged apart from the v9 tags. The catalog
reports the embedding stride as `rho` in place of `h`.

Run this command from the head checkout to reproduce the planner byte counts
for all 38 fp32 and fp64 rows. The output uses a dash for each cause until review.

```sh
git show f7b9878ba935a367879a9aec031417b16663f0e1:artifacts/schedule-catalog.tsv |
awk -F '\t' '
  BEGIN { OFS = FS
    print "family", "logical_key", "base_proof_bytes", "head_proof_bytes", "delta_bytes", "cause" }
  FNR == 1 || $1 !~ /^fp(32|64)_/ { next }
  NR == FNR { base[$1,$2] = $6; next }
  { if (!(($1,$2) in base)) exit 1
    print $1, $2, base[$1,$2], $6, $6 - base[$1,$2], "-" }
' - artifacts/schedule-catalog.tsv
```

Each increase has a hand-written explanation checked against the nonterminal
layouts, opening reductions, Stage 3 payloads, terminal response and grinding
plan. A dash marks a row whose proof estimate did not grow.
