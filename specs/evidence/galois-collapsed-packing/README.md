# Step 2 catalog comparison

The base is `f7b9878ba935a367879a9aec031417b16663f0e1`. The head is
`57eefbd1b`, the commit that last regenerated the catalog. Both use main's
setup-prefix frontier. The 88 fp128 schedules are unchanged apart from the
descriptor epoch (`protocol_epoch` 6 to 7 in each `.aks` file). The catalog
reports the embedding stride as `rho` in place of `h`.

Recursive schedules rank the padded setup envelope first, then the padded
first-direct setup capacity, then proof bytes and work. A recursive row can
therefore grow when the planner finds a smaller setup.

Run this command from the head checkout to reproduce the planner byte counts
for all 38 fp32 and fp64 rows. The command prints a dash in the cause column;
the committed file replaces it with a checked explanation for each row whose
estimate grew.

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
