//! Generate the Σ-binding SIS width tables for both `D = 7` and `D = 8`:
//! the largest Module-SIS-hard width per module rank of a matrix the Whiteout
//! Σ-protocol opens, at its coefficient-ℓ∞ collision radius
//! (`akita_params::sis::sigma_binding::sigma_binding_radius`), under the
//! ADPS16 quantum model (`Quantum169BitADPS16`) at exact modulus
//! `Q128Offset6A23801F` (`q = 2^128 - 1780711455`).
//!
//! Search mode writes both certified CSVs (`sigma_binding_infinity_width_d7.csv`
//! and `sigma_binding_infinity_width_d8.csv`) and the runtime Rust module
//! (`crates/akita-params/src/sis/sigma_binding/generated.rs`). `--from-csv`
//! rewrites the runtime Rust module from the checked-in CSVs without a lattice
//! search. A test in this file checks that the checked-in module matches the
//! checked-in CSVs.
//!
//! ```text
//! cargo run --release -p akita-sis-estimator --features parallel \
//!     --example sigma_binding_width_table -- [--from-csv] [--dims 64,128,256,512]
//! ```

use akita_params::sis::sigma_binding::sigma_binding_radius;
use akita_sis_estimator::{
    width_table::{
        generate_infinity_width_rows, validate_infinity_width_rows, InfinityWidthOrigin,
        InfinityWidthProfile, InfinityWidthRow, InfinityWidthTableConfig, DEFAULT_MAX_RANK,
        INFINITY_WIDTH_EVALUATOR_ID,
    },
    AkitaModulusProfileId,
};
use sha3::{Digest, Sha3_256};
use std::{
    env, fs,
    path::{Path, PathBuf},
    process,
    time::Instant,
};

const MODULUS_PROFILE: AkitaModulusProfileId = AkitaModulusProfileId::Q128Offset6A23801F;
const CSV_NAME_D7: &str = "sigma_binding_infinity_width_d7.csv";
const CSV_NAME_D8: &str = "sigma_binding_infinity_width_d8.csv";
const MAX_RANK: u32 = DEFAULT_MAX_RANK;

struct Args {
    csv_d7: PathBuf,
    csv_d8: PathBuf,
    rust_output: PathBuf,
    from_csv: bool,
    dims: Vec<u32>,
}

struct CertifiedDepth {
    digits: u32,
    csv_name: &'static str,
    radius: u64,
    rows: Vec<InfinityWidthRow>,
    csv_bytes: Vec<u8>,
}

fn main() {
    let args = Args::parse();
    let radius_d7 = checked_radius(7);
    let radius_d8 = checked_radius(8);

    if args.from_csv {
        import_from_csv(&args, radius_d7, radius_d8).unwrap_or_else(|error| fatal(&error));
        return;
    }

    let started = Instant::now();
    let d7 = generate_depth(7, CSV_NAME_D7, &args.csv_d7, radius_d7, &args.dims);
    let d8 = generate_depth(8, CSV_NAME_D8, &args.csv_d8, radius_d8, &args.dims);
    write_file(&args.rust_output, &runtime_table(&d7, &d8));
    eprintln!(
        "certified Q128Offset6A23801F (q = {}) in {:.3}s: D=7 ({} rows, sha3={}), D=8 ({} rows, sha3={})",
        MODULUS_PROFILE.modulus(),
        started.elapsed().as_secs_f64(),
        d7.rows.len(),
        hex_digest(&d7.csv_bytes),
        d8.rows.len(),
        hex_digest(&d8.csv_bytes),
    );
}

fn checked_radius(digits: u32) -> u64 {
    let radius = sigma_binding_radius(digits)
        .unwrap_or_else(|| fatal(&format!("no Σ-binding radius defined for D={digits}")));
    u64::try_from(radius)
        .unwrap_or_else(|_| fatal(&format!("Σ-binding radius for D={digits} exceeds u64")))
}

fn generate_depth(
    digits: u32,
    csv_name: &'static str,
    csv_path: &Path,
    radius: u64,
    dims: &[u32],
) -> CertifiedDepth {
    let config = InfinityWidthTableConfig {
        profiles: vec![MODULUS_PROFILE],
        ring_dims: dims.to_vec(),
        coeff_linf_bounds: vec![radius],
        max_rank: MAX_RANK,
        explicit_origins: Some(
            dims.iter()
                .map(|&d| InfinityWidthOrigin {
                    modulus_profile: MODULUS_PROFILE,
                    d,
                    coeff_linf_bound: radius,
                })
                .collect(),
        ),
        ..InfinityWidthTableConfig::default()
    };
    let rows = generate_infinity_width_rows(&config)
        .unwrap_or_else(|error| fatal(&format!("D={digits} generation failed: {error}")));
    validate_infinity_width_rows(&rows).unwrap_or_else(|error| {
        fatal(&format!(
            "D={digits} certificate validation failed: {error}"
        ))
    });
    let mut csv = format!("estimator_id,{}\n", InfinityWidthRow::csv_header());
    for row in &rows {
        csv.push_str(&format!(
            "{INFINITY_WIDTH_EVALUATOR_ID},{}\n",
            row.to_csv_record()
        ));
    }
    write_file(csv_path, &csv);
    CertifiedDepth {
        digits,
        csv_name,
        radius,
        rows,
        csv_bytes: csv.into_bytes(),
    }
}

fn import_from_csv(args: &Args, radius_d7: u64, radius_d8: u64) -> Result<(), String> {
    let d7 = load_from_csv(7, CSV_NAME_D7, &args.csv_d7, radius_d7)?;
    let d8 = load_from_csv(8, CSV_NAME_D8, &args.csv_d8, radius_d8)?;
    write_file(&args.rust_output, &runtime_table(&d7, &d8));
    eprintln!(
        "rewrote {} from CSVs (D=7: {} rows, sha3={}; D=8: {} rows, sha3={})",
        args.rust_output.display(),
        d7.rows.len(),
        hex_digest(&d7.csv_bytes),
        d8.rows.len(),
        hex_digest(&d8.csv_bytes),
    );
    Ok(())
}

fn load_from_csv(
    digits: u32,
    csv_name: &'static str,
    csv_path: &Path,
    expected_radius: u64,
) -> Result<CertifiedDepth, String> {
    let csv_bytes =
        fs::read(csv_path).map_err(|error| format!("read {}: {error}", csv_path.display()))?;
    let rows = parse_csv(
        &String::from_utf8_lossy(&csv_bytes),
        digits,
        expected_radius,
    )?;
    Ok(CertifiedDepth {
        digits,
        csv_name,
        radius: expected_radius,
        rows,
        csv_bytes,
    })
}

fn parse_csv(
    csv: &str,
    digits: u32,
    expected_radius: u64,
) -> Result<Vec<InfinityWidthRow>, String> {
    let mut lines = csv.lines();
    let expected = format!("estimator_id,{}", InfinityWidthRow::csv_header());
    if lines.next() != Some(expected.as_str()) {
        return Err(format!("D={digits}: unexpected CSV header"));
    }
    let estimator_prefix = format!("{INFINITY_WIDTH_EVALUATOR_ID},");
    let rows = lines
        .map(|line| {
            let record = line
                .strip_prefix(&estimator_prefix)
                .ok_or_else(|| format!("D={digits}: CSV row has another estimator id"))?;
            InfinityWidthRow::from_csv_record(record)
                .map_err(|error| format!("D={digits}: invalid CSV row: {error}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if rows.is_empty() {
        return Err(format!("D={digits}: CSV has no rows"));
    }
    let required_profile = InfinityWidthProfile::LocalMinimum;
    for row in &rows {
        if row.profile != required_profile {
            return Err(format!(
                "D={digits}, d={}, rank={}: CSV row uses profile {} (expected {})",
                row.d,
                row.rank,
                row.profile.label(),
                required_profile.label()
            ));
        }
        if row.modulus_profile != MODULUS_PROFILE {
            return Err(format!(
                "D={digits}: unexpected modulus profile {:?}",
                row.modulus_profile
            ));
        }
        if row.coeff_linf_bound != expected_radius {
            return Err(format!(
                "D={digits}: row radius {} does not match expected {expected_radius}",
                row.coeff_linf_bound
            ));
        }
    }
    validate_infinity_width_rows(&rows)
        .map_err(|error| format!("D={digits}: certificate validation failed: {error}"))?;
    validate_contiguous_ranks(&rows, digits)?;
    Ok(rows)
}

fn validate_contiguous_ranks(rows: &[InfinityWidthRow], digits: u32) -> Result<(), String> {
    if rows.is_empty() {
        return Err(format!("D={digits}: table has no rows"));
    }
    let mut dims = rows.iter().map(|row| row.d).collect::<Vec<_>>();
    dims.sort_unstable();
    dims.dedup();
    for d in dims {
        let mut ranks = rows
            .iter()
            .filter(|row| row.d == d)
            .map(|row| row.rank)
            .collect::<Vec<_>>();
        ranks.sort_unstable();
        let expected: Vec<u32> = (1..=MAX_RANK).collect();
        if ranks != expected {
            return Err(format!(
                "D={digits}, d={d}: expected exactly one row per rank in 1..={MAX_RANK}, got {ranks:?}"
            ));
        }
    }
    Ok(())
}

fn format_grouped_u64(value: u64) -> String {
    let raw = value.to_string();
    let mut out = String::with_capacity(raw.len() + raw.len() / 3);
    for (idx, ch) in raw.chars().enumerate() {
        let remaining = raw.len() - idx;
        if idx > 0 && remaining.is_multiple_of(3) {
            out.push('_');
        }
        out.push(ch);
    }
    out
}

fn hex_digest(bytes: &[u8]) -> String {
    let digest: [u8; 32] = Sha3_256::digest(bytes).into();
    let mut out = String::with_capacity(64);
    for byte in digest {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

fn append_width_fn(output: &mut String, depth: &CertifiedDepth) {
    let digits = depth.digits;
    validate_contiguous_ranks(&depth.rows, digits).unwrap_or_else(|error| fatal(&error));
    let mut dims = depth.rows.iter().map(|row| row.d).collect::<Vec<_>>();
    dims.sort_unstable();
    dims.dedup();
    output.push_str(&format!(
        "/// Widths per rank (`widths[rank - 1]`) of a `d`-dimensional matrix at\n\
         /// [`SIGMA_BINDING_RADIUS_D{digits}`].\n\
         #[rustfmt::skip]\n\
         pub(super) fn sigma_binding_max_widths_d{digits}(\n\
         \x20   profile: SisModulusProfileId,\n\
         \x20   d: u32,\n\
         ) -> Option<&'static [u64]> {{\n\
         \x20   if profile != SisModulusProfileId::Q128Offset6A23801F {{\n\
         \x20       return None;\n\
         \x20   }}\n\
         \x20   match d {{\n"
    ));
    for d in dims {
        let mut cells = depth
            .rows
            .iter()
            .filter(|row| row.d == d)
            .map(|row| (row.rank, row.max_width))
            .collect::<Vec<_>>();
        cells.sort_unstable();
        let widths = cells
            .iter()
            .map(|(_, width)| width.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        output.push_str(&format!("        {d} => Some(&[{widths}]),\n"));
    }
    output.push_str("        _ => None,\n    }\n}\n");
}

/// Emit `crates/akita-params/src/sis/sigma_binding/generated.rs` for both `D = 7` and `D = 8`.
fn runtime_table(d7: &CertifiedDepth, d8: &CertifiedDepth) -> String {
    let modulus = MODULUS_PROFILE.modulus();
    let radius_d7 = format_grouped_u64(d7.radius);
    let radius_d8 = format_grouped_u64(d8.radius);

    let mut output = format!(
        "// AUTO-GENERATED by crates/akita-sis-estimator/examples/sigma_binding_width_table.rs -- do not edit by hand.\n\
         // Regenerate from the sources with\n\
         // `cargo run --release -p akita-sis-estimator --example sigma_binding_width_table -- --from-csv`.\n\
         // Sources:\n\
         // - crates/akita-sis-estimator/data/{}\n\
         // - crates/akita-sis-estimator/data/{}\n\
         // Largest Module-SIS-hard width per rank at the Σ collision radius, coefficient\n\
         // L-infinity, ADPS16 quantum model (169-bit), modulus profile Q128Offset6A23801F\n\
         // (exact modulus q = 2^128 - 1780711455 = {modulus}).\n\n\
         use super::super::ajtai_key::SisModulusProfileId;\n\n\
         /// Collision radius the `D = 7` table cells were certified at.\n\
         pub(super) const SIGMA_BINDING_RADIUS_D7: u128 = {radius_d7};\n\n\
         /// Collision radius the `D = 8` table cells were certified at.\n\
         pub(super) const SIGMA_BINDING_RADIUS_D8: u128 = {radius_d8};\n\n",
        d7.csv_name, d8.csv_name,
    );
    append_width_fn(&mut output, d7);
    output.push('\n');
    append_width_fn(&mut output, d8);
    output
}

fn write_file(path: &Path, contents: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .unwrap_or_else(|error| fatal(&format!("create output directory failed: {error}")));
    }
    fs::write(path, contents)
        .unwrap_or_else(|error| fatal(&format!("write {} failed: {error}", path.display())));
}

impl Args {
    fn parse() -> Self {
        let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let mut parsed = Self {
            csv_d7: manifest.join("data").join(CSV_NAME_D7),
            csv_d8: manifest.join("data").join(CSV_NAME_D8),
            rust_output: manifest.join("../akita-params/src/sis/sigma_binding/generated.rs"),
            from_csv: false,
            dims: vec![64, 128, 256, 512],
        };
        let mut args = env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--help" | "-h" => usage(0),
                "--from-csv" => parsed.from_csv = true,
                "--dims" => {
                    let value = args.next().unwrap_or_else(|| usage(2));
                    parsed.dims = value
                        .split(',')
                        .map(|entry| {
                            entry
                                .trim()
                                .parse()
                                .unwrap_or_else(|_| fatal("invalid dimension"))
                        })
                        .collect();
                }
                _ => usage(2),
            }
        }
        parsed
    }
}

fn usage(code: i32) -> ! {
    eprintln!("usage: sigma_binding_width_table [--from-csv] [--dims 64,128,256,512]");
    process::exit(code);
}

fn fatal(message: &str) -> ! {
    eprintln!("error: {message}");
    process::exit(2);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_in_runtime_table_matches_the_checked_in_csvs() {
        let load = |digits, csv_name, csv: &str| CertifiedDepth {
            digits,
            csv_name,
            radius: checked_radius(digits),
            rows: parse_csv(csv, digits, checked_radius(digits)).unwrap(),
            csv_bytes: csv.as_bytes().to_vec(),
        };
        let d7 = load(
            7,
            CSV_NAME_D7,
            include_str!("../data/sigma_binding_infinity_width_d7.csv"),
        );
        let d8 = load(
            8,
            CSV_NAME_D8,
            include_str!("../data/sigma_binding_infinity_width_d8.csv"),
        );
        assert!(
            runtime_table(&d7, &d8)
                == include_str!("../../akita-params/src/sis/sigma_binding/generated.rs"),
            "generated.rs is stale: rerun this example with --from-csv"
        );
    }

    #[test]
    fn contiguous_rank_check_accepts_certified_csvs_and_rejects_duplicate_replacing_missing() {
        let d7_csv = include_str!("../data/sigma_binding_infinity_width_d7.csv");
        let d8_csv = include_str!("../data/sigma_binding_infinity_width_d8.csv");
        let d7_radius = u64::try_from(sigma_binding_radius(7).unwrap()).unwrap();
        let d8_radius = u64::try_from(sigma_binding_radius(8).unwrap()).unwrap();

        let d7_rows = parse_csv(d7_csv, 7, d7_radius).unwrap();
        let d8_rows = parse_csv(d8_csv, 8, d8_radius).unwrap();
        assert!(validate_contiguous_ranks(&d7_rows, 7).is_ok());
        assert!(validate_contiguous_ranks(&d8_rows, 8).is_ok());

        // Replace d=64, rank=1 with a duplicate of d=64, rank=2.
        let mut tampered = d7_rows.clone();
        let rank2 = tampered
            .iter()
            .find(|row| row.d == 64 && row.rank == 2)
            .cloned()
            .unwrap();
        let rank1_slot = tampered
            .iter_mut()
            .find(|row| row.d == 64 && row.rank == 1)
            .unwrap();
        *rank1_slot = rank2;

        // `validate_infinity_width_rows` alone allows the duplicate-for-missing swap,
        // so `validate_contiguous_ranks` must reject it before positional emission.
        assert!(validate_infinity_width_rows(&tampered).is_ok());
        assert!(validate_contiguous_ranks(&tampered, 7).is_err());
    }

    #[test]
    fn csv_import_rejects_comparison_profile_before_overwriting_generated_rust() {
        let root = env::temp_dir().join(format!("akita-sigma-csv-import-{}", process::id()));
        fs::create_dir(&root).unwrap();
        let args = Args {
            csv_d7: root.join(CSV_NAME_D7),
            csv_d8: root.join(CSV_NAME_D8),
            rust_output: root.join("generated.rs"),
            from_csv: true,
            dims: vec![],
        };
        let d7_csv = include_str!("../data/sigma_binding_infinity_width_d7.csv");
        let d8_csv = include_str!("../data/sigma_binding_infinity_width_d8.csv");
        let (earlier_rows, last_row) = d8_csv.trim_end().rsplit_once('\n').unwrap();
        let last_row = last_row.replace(
            InfinityWidthProfile::LocalMinimum.label(),
            "lattice-estimator-local-minimum",
        );
        fs::write(&args.csv_d7, d7_csv).unwrap();
        fs::write(&args.csv_d8, format!("{earlier_rows}\n{last_row}\n")).unwrap();
        let original_output = b"// existing generated table\n";
        fs::write(&args.rust_output, original_output).unwrap();

        let result = import_from_csv(&args, checked_radius(7), checked_radius(8));
        let output = fs::read(&args.rust_output);
        fs::remove_dir_all(root).unwrap();

        assert!(result
            .unwrap_err()
            .contains("CSV row uses profile lattice-estimator-local-minimum"));
        assert_eq!(output.unwrap(), original_output);
    }
}
