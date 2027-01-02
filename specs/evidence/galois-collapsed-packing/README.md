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

## Step 5 catalog comparison

The base is `3f8c27bcc`. The head is the step 5 commit that adds this section.
The [comparison](step5-catalog-comparison.tsv) lists changes to policy or
estimated proof bytes. For comparison only, the command below inserts
`s=-` into the old evaluation-trace terminal records. This excludes changes
to the record format alone.

| Profile | Changed / total | Median change, all rows (bytes) | Range, all rows (bytes) |
| --- | ---: | ---: | ---: |
| fp32 | 20 / 20 | -1168 | -2674 to -596 |
| fp64 | 18 / 18 | -858 | -1695 to -600 |
| fp128 | 3 / 88 | 0 | 0 to 0 |

All 38 extension-field rows use packing throughout. Each estimate fell.
Three fp128 one-hot rows switched to packing terminals because the planner
could reduce the number of setup field elements at equal estimated proof
size. The other 85 fp128 rows still use evaluation trace. No estimate grew.

| Final group | Step 4 setup fields | Step 5 setup fields | Proof bytes in both steps |
| --- | ---: | ---: | ---: |
| `14:1` | 65,536 | 16,384 | 51,497 |
| `15:1` | 65,536 | 32,768 | 53,545 |
| `16:2` | 131,072 | 32,768 | 64,929 |

The planner built more descriptors on every profile. The table sums each
counter in `artifacts/schedule-planner-cost.tsv` by profile and shows the
change from step 4 to step 5. These counts measure work, not elapsed time.

| Profile | Suffix calls | Completed states | Generated candidates | Descriptor builds |
| --- | ---: | ---: | ---: | ---: |
| fp32 | -117,430 | -827 | +10,248,985 | +67,804,322 |
| fp64 | 0 | 0 | +3,281,954 | +49,634,118 |
| fp128 | 0 | 0 | -4,170,476 | +17,102,989 |

Run these commands at the repository root to regenerate and compare the catalogs.

```sh
AKITA_SCHEDULE_GEN_JOBS=8 scripts/generate-schedule-artifacts.sh \
  --catalog-snapshot artifacts/schedule-catalog.tsv \
  --planner-cost-snapshot artifacts/schedule-planner-cost.tsv
git show 3f8c27bcc:artifacts/schedule-catalog.tsv |
awk -F '\t' '
  BEGIN { OFS = FS
    print "family", "logical_key", "base_proof_bytes", "head_proof_bytes", "delta_bytes", "cause" }
  FNR == 1 { next }
  NR == FNR {
    sub(/method=ET,src=/, "method=ET,s=-,src=", $9)
    base[$1,$2] = $6; policy[$1,$2] = $9; next
  }
  {
    if (!(($1,$2) in base)) exit 1
    delta = $6 - base[$1,$2]
    if (delta > 0) exit 1
    if (delta || $9 != policy[$1,$2]) print $1, $2, base[$1,$2], $6, delta, "-"
    delete base[$1,$2]
  }
  END { for (key in base) exit 1 }
' - artifacts/schedule-catalog.tsv > specs/evidence/galois-collapsed-packing/step5-catalog-comparison.tsv
```

## Step 5 response diagnostics

The [measurements](step5-response-diagnostics.tsv) use the same base and
head as the comparison. The tests force a level-3 L2 packing fold or terminal
and draw three independent dense witnesses with 16 variables for each group.
All 72 observations are inside the step 4 envelope. The table gives the
largest observed ratio `S/M` per group, rounded to four decimal places.
Columns identify the pair `(s, d_A)`.

| Profile | Kind | (64, 64) | (64, 128) | (128, 128) | (128, 256) |
| --- | --- | ---: | ---: | ---: | ---: |
| fp32 | Fold | 0.9950 | 0.9966 | 0.9929 | 0.9985 |
| fp32 | Terminal | 0.9970 | 0.9948 | 0.9927 | 0.9968 |
| fp64 | Fold | 0.9893 | 0.9993 | 0.9991 | 1.0013 |
| fp64 | Terminal | 0.9990 | 0.9998 | 0.9982 | 0.9978 |
| fp128 | Fold | 0.9967 | 0.9959 | 0.9922 | 1.0016 |
| fp128 | Terminal | 0.9960 | 1.0059 | 0.9957 | 1.0000 |

Run the tests serially to match each seed to its level-3 event. Only the
L2 proofs enter the report.

```sh
cargo test --release -p akita-pcs --test integration --no-default-features \
  --features parallel,response-model-diagnostics,logging-transcript,transcript-keccak \
  -- packing_folds:: --nocapture --test-threads=1 >target/step5-samples.log 2>&1
python3 - target/step5-samples.log >specs/evidence/galois-collapsed-packing/step5-response-diagnostics.tsv <<'PY'
import re, sys
from collections import defaultdict

groups = defaultdict(set)
rows = []
sample = None
for line in open(sys.argv[1]):
    match = re.search(r"(terminal )?packing proof profile=(fp\d+) s=(\d+) d_A=(\d+) seed=(\d+) route=L2", line)
    if match:
        assert sample is None
        terminal, profile, s, d, seed = match.groups()
        sample = profile, "terminal" if terminal else "fold", int(s), int(d), int(seed)
    if sample is None or "fold response model sample, level: 3," not in line:
        continue
    profile, kind, s, d, seed = sample
    sample = None
    assert ("terminal fold response model sample" in line) == (kind == "terminal")
    assert 'opening_method: "SubringCoefficientPacking"' in line
    values = dict(re.findall(r"(\w+): (?:Some\()?(\d+)", line))
    assert int(values["challenge_subring_dimension"]) == s and int(values["ring_dimension"]) == d
    c = int(values["challenge_l2_sq"])
    cap = int(values["response_l2_sq_cap"])
    S = int(values["source_l2_sq"])
    M = 195 * cap // (206 * c)
    groups[profile, kind, s, d].add(seed)
    rows.append((profile, kind, s, d, seed, S, c, cap, M, int(100 * S > 103 * M)))

assert sample is None and len(rows) == 72
for profile in ("fp32", "fp64", "fp128"):
    for kind in ("fold", "terminal"):
        for s, d in ((64, 64), (128, 128), (64, 128), (128, 256)):
            assert len(groups[profile, kind, s, d]) == 3
print("profile", "kind", "s", "d_A", "seed", "S", "c", "cap", "M", "outside", sep="\t")
for row in sorted(rows, key=lambda r: (int(r[0][2:]), *r[1:5])):
    print(*row, sep="\t")
PY
```
