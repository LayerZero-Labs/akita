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

## Step 4 catalog comparison

The base is `4810dca6d`. The head is the step 4 commit that adds this
section. The [comparison](step4-catalog-comparison.tsv) includes every row
whose policy or proof estimate changed. All 34 estimates fell. No row
changed policy alone. The 129 reduced packing groups have a partial width
of `s` and no quotient. The other 340 packing groups retain a width-`s`
quotient.

| Profile | Changed / total | Median change, all rows (bytes) | Range, all rows (bytes) | Median change, changed rows (bytes) |
| --- | ---: | ---: | ---: | ---: |
| fp32 | 16 / 20 | -3064 | -4096 to 0 | -3222.5 |
| fp64 | 18 / 18 | -2744 | -3078 to -1192 | -2744 |
| fp128 | 0 / 88 | 0 | 0 to 0 | n/a |

Run from the repository root. The command checks that no estimate grew
before writing a dash in the cause column.

```sh
AKITA_SCHEDULE_GEN_JOBS=8 scripts/generate-schedule-artifacts.sh \
  --catalog-snapshot artifacts/schedule-catalog.tsv \
  --planner-cost-snapshot artifacts/schedule-planner-cost.tsv
git show 4810dca6d:artifacts/schedule-catalog.tsv |
awk -F '\t' '
  BEGIN { OFS = FS
    print "family", "logical_key", "base_proof_bytes", "head_proof_bytes", "delta_bytes", "cause" }
  FNR == 1 { next }
  NR == FNR { base[$1,$2] = $6; policy[$1,$2] = $9; next }
  {
    if (!(($1,$2) in base)) exit 1
    delta = $6 - base[$1,$2]
    if (delta > 0) exit 1
    if (delta || $9 != policy[$1,$2]) print $1, $2, base[$1,$2], $6, delta, "-"
    delete base[$1,$2]
  }
  END { for (key in base) exit 1 }
' - artifacts/schedule-catalog.tsv > specs/evidence/galois-collapsed-packing/step4-catalog-comparison.tsv
```

## Step 4 response diagnostics

The base is `4810dca6d`. The head is the step 4 commit that adds this
section. The [measurements](step4-response-diagnostics.tsv) cover the
level-3 reduced packing fold on the L2 route. Each group has three proofs
over independently seeded dense witnesses with 16 variables. The test
forces the fold and lets the planner choose the rest of the schedule.
The catalog uses a subset of the measured pairs.

All 36 observations fall inside the source energy envelope. For squared
challenge mass `c` and squared response cap `cap`, the modeled energy is
`M = floor(195 * cap / (206 * c))`. An observation lies outside when its
source energy `S` satisfies `100 * S > 103 * M`. The largest ratio was
1.0023 (rounded), on fp128 at `s = 128` and `d_A = 256`.

Run the tests serially so that each seed precedes its fold events.

```sh
cargo test --release -p akita-pcs --test integration --no-default-features \
  --features parallel,response-model-diagnostics,transcript-keccak \
  reduced_packing_l2_ -- --nocapture --test-threads=1 >target/step4-samples.log 2>&1
python3 - target/step4-samples.log >specs/evidence/galois-collapsed-packing/step4-response-diagnostics.tsv <<'PY'
import re, sys
from collections import defaultdict

groups = defaultdict(set)
rows = []
sample = None
for line in open(sys.argv[1]):
    match = re.search(r"packing proof profile=(fp\d+) s=(\d+) d_A=(\d+) seed=(\d+)", line)
    if match:
        assert sample is None
        profile, s, d, seed = match.groups()
        sample = profile, int(s), int(d), int(seed)
    if sample is None or "fold response model sample, level: 3," not in line:
        continue
    profile, s, d, seed = sample
    sample = None
    assert 'opening_method: "SubringCoefficientPacking"' in line
    values = dict(re.findall(r"(\w+): (?:Some\()?(\d+)", line))
    assert int(values["challenge_subring_dimension"]) == s and int(values["ring_dimension"]) == d
    c = int(values["challenge_l2_sq"])
    cap = int(values["response_l2_sq_cap"])
    S = int(values["source_l2_sq"])
    M = 195 * cap // (206 * c)
    groups[profile, s, d].add(seed)
    rows.append((profile, "fold", s, d, seed, S, c, cap, M, int(100 * S > 103 * M)))

assert sample is None and len(rows) == 36
for profile in ("fp32", "fp64", "fp128"):
    for s, d in ((64, 64), (128, 128), (64, 128), (128, 256)):
        assert len(groups[profile, s, d]) == 3
print("profile", "kind", "s", "d_A", "seed", "S", "c", "cap", "M", "outside", sep="\t")
for row in sorted(rows, key=lambda r: (int(r[0][2:]), *r[2:5])):
    print(*row, sep="\t")
PY
```
