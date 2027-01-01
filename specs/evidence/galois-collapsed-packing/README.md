# Galois collapse catalog comparisons

## Step 2

The base is `f7b9878ba935a367879a9aec031417b16663f0e1`. The head is
`57eefbd1b`, the commit that last regenerated the step-2 catalog. Both use
main's setup-prefix frontier. The 88 fp128 schedules are unchanged apart from
the descriptor epoch (`protocol_epoch` 6 to 7 in each `.aks` file). The catalog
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

## Step 3

The base is `57eefbd1b89af2558e29dc02a59626d6ee1271b3`. The head is the
step 3 commit that adds this section. The
[comparison](step3-catalog-comparison.tsv) includes the 51 rows whose
estimated proof bytes or policy changed. Sixteen changed policy only.

One proof estimate grew. For the recursive fp128 one-hot row with two
34-variable polynomials and two 16-variable precommits, both schedules
require capacity for 16,777,216 setup fields. The planner prefers the
smaller first-direct capacity (2,097,152 instead of 4,194,304 fields)
before comparing proof cost. The opening digits widened from 3 to 6 bits
at levels 1–3 and from 5 to 6 bits at level 4. Across all levels, Stage 1
grew by 6,672 bytes, Stage 2 shrank by 192 bytes, and the nonce budget
grew by 284 bytes. The other components stayed constant. The estimate
rose from 80,863 to 87,627 bytes. This per-stage split comes from repricing
the base and head schedules of this row with a one-off diagnostic that is not
in the repository. The commands below reproduce the totals only.

Run these commands from the repository root to reproduce the comparison.

```sh
AKITA_SCHEDULE_GEN_JOBS=8 scripts/generate-schedule-artifacts.sh \
  --catalog-snapshot artifacts/schedule-catalog.tsv \
  --planner-cost-snapshot artifacts/schedule-planner-cost.tsv
git show 57eefbd1b:artifacts/schedule-catalog.tsv |
awk -F '\t' '
  BEGIN { OFS = FS
    print "family", "logical_key", "base_proof_bytes", "head_proof_bytes", "delta_bytes", "cause" }
  FNR == 1 { next }
  NR == FNR { base[$1,$2] = $6; policy[$1,$2] = $9; next }
  {
    if (!(($1,$2) in base)) exit 1
    delta = $6 - base[$1,$2]
    if (delta || $9 != policy[$1,$2]) {
      cause = "-"
      if (delta > 0) {
        if ($1 != "fp128_onehot_recursive" || $2 != "final=34:2;precommitted=16:1,16:1" || delta != 6764) exit 1
        cause = "same setup capacity, first-direct capacity halved before proof cost (Stage 1 +6672, Stage 2 -192, nonces +284)"
      }
      print $1, $2, base[$1,$2], $6, delta, cause
    }
    delete base[$1,$2]
  }
  END { for (key in base) exit 1 }
' - artifacts/schedule-catalog.tsv > specs/evidence/galois-collapsed-packing/step3-catalog-comparison.tsv
```
