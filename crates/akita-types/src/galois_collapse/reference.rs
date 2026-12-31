//! Dense oracle for a fold. All ring elements are coefficient lists in
//! increasing degree. Frobenius uses Jolt exponentiation throughout.

use akita_error::{checked, AkitaError};
use akita_params::{basis_weights, BasisMode};
use jolt_field::{ExtField, Field};

use super::check_len;
use crate::FpExtEncoding;

/// One (claim, block) pair. The rows of f run over (x,a), with a fastest.
pub struct Pair<F> {
    pub f: Vec<Vec<F>>,
    pub c: Vec<F>,
}

/// One packing group, in claim-major, block-minor order.
pub struct Group<F, E> {
    /// The four axes `[r_pack | r_tail | r_M | r_B]`.
    pub point: [Vec<E>; 4],
    pub gamma: Vec<E>,
    pub pairs: Vec<Pair<F>>,
}

/// Dense quantities for one group, with the common fold challenge tau.
pub struct GroupResult<F, E> {
    pub v: E,
    /// `M[r][r']` from the dense branch forms.
    pub matrix: Vec<Vec<E>>,
    /// The form `<lambda*, U*>` evaluated without interpolation.
    pub direct: E,
    pub lambda_star: Vec<E>,
    pub p: Vec<Vec<E>>,
    pub e: Vec<Vec<F>>,
    /// sum_j iota(T_kappa(p_(i,j))) Y^j, independently of lambda*.
    pub e_from_p: Vec<Vec<F>>,
    pub u: Vec<E>,
    /// omega_r(j) = P(V_r Y^j), in branch-major order.
    pub omega: Vec<Vec<E>>,
    /// Omega(i,j), in pair-major order.
    pub scalar_weights: Vec<Vec<E>>,
    pub z: Vec<Vec<F>>,
    /// Unreduced sum c_i e_i minus sum iota(lambda*) Z, padded to 2s.
    pub difference: Vec<F>,
    pub quotient: Vec<F>,
    /// W_z(x,a) by direct evaluation at alpha.
    pub w_z: Vec<E>,
}

/// A single collapse of the sum of the group forms.
pub struct Fold<F, E> {
    pub groups: Vec<GroupResult<F, E>>,
    pub v: E,
    /// `M[r][r']` from the dense branch forms.
    pub matrix: Vec<Vec<E>>,
    pub diagonal: Vec<E>,
    pub message: Vec<E>,
    pub kappa: Vec<E>,
    /// The form `<lambda*, U*>` evaluated without interpolation.
    pub direct: E,
}

fn invalid() -> AkitaError {
    AkitaError::InvalidInput("invalid dense collapse geometry".into())
}

fn add<F: Field>(out: &mut [F], term: &[F]) {
    for (y, &x) in out.iter_mut().zip(term) {
        *y += x;
    }
}

/// Ordinary polynomial convolution, with a trailing zero for the high half.
fn product<F: Field>(a: &[F], b: &[F]) -> Result<Vec<F>, AkitaError> {
    let mut out = vec![F::zero(); checked::sum([a.len(), b.len()]).ok_or_else(invalid)?];
    for (i, &x) in a.iter().enumerate() {
        for (slot, &y) in out.iter_mut().skip(i).zip(b) {
            *slot += x * y;
        }
    }
    Ok(out)
}

/// Negacyclic multiplication in dimension a.len().
pub(super) fn mul<F: Field>(a: &[F], b: &[F]) -> Result<Vec<F>, AkitaError> {
    check_len(b.len(), a.len())?;
    let p = product(a, b)?;
    Ok(p.iter()
        .zip(p.iter().skip(a.len()))
        .map(|(&lo, &hi)| lo - hi)
        .collect())
}

pub(super) fn eval<F: Field, E: ExtField<F>>(p: &[F], alpha: E) -> E {
    p.iter()
        .rev()
        .fold(E::zero(), |y, &x| y * alpha + E::lift_base(x))
}

/// Dense theta images in S and trace-dual basis in E.
pub(super) struct Ring<F, E> {
    s: usize,
    pub(super) theta: Vec<Vec<F>>,
    pub(super) dual: Vec<E>,
}

impl<F: Field, E: FpExtEncoding<F>> Ring<F, E> {
    pub(super) fn new(s: usize) -> Result<Self, AkitaError> {
        let k = E::DEGREE;
        let two_k = checked::product([2, k]).ok_or_else(invalid)?;
        let m = checked::exact_div(s, two_k)
            .filter(|_| s.is_power_of_two() && k > 1 && k.is_power_of_two())
            .ok_or_else(invalid)?;
        let mut theta = Vec::new();
        let mut dual = Vec::new();
        for b in 0..k {
            let offset = b * m;
            theta.push(
                (0..s)
                    .map(|j| F::from_bool(j == offset) - F::from_bool(j == s - offset))
                    .collect(),
            );
            let norm = if b == 0 { k } else { two_k };
            let basis = E::from_base_fn(|i| F::from_bool(i == b));
            dual.push(basis.mul_base(F::from_u64(norm as u64).inverse().ok_or_else(invalid)?));
        }
        Ok(Self { s, theta, dual })
    }

    pub(super) fn iota(&self, x: E) -> Vec<F> {
        let mut out = vec![F::zero(); self.s];
        for (&c, theta) in x.ext_coords().iter().zip(&self.theta) {
            for (y, &t) in out.iter_mut().zip(theta) {
                *y += c * t;
            }
        }
        out
    }

    /// P(y) = sum_b ct(iota(theta_b) y) theta*_b.
    pub(super) fn project(&self, y: &[F]) -> Result<E, AkitaError> {
        let mut out = E::zero();
        for (theta, &dual) in self.theta.iter().zip(&self.dual) {
            let p = mul(theta, y)?;
            out += dual.mul_base(*p.first().ok_or_else(invalid)?);
        }
        Ok(out)
    }

    pub(super) fn monomial(&self, j: usize, inverse: bool) -> Result<Vec<F>, AkitaError> {
        let mut out = vec![F::zero(); self.s];
        let negative = inverse && j != 0;
        let exponent = if negative {
            self.s.checked_sub(j).ok_or_else(invalid)?
        } else {
            j
        };
        *out.get_mut(exponent).ok_or_else(invalid)? = if negative { -F::one() } else { F::one() };
        Ok(out)
    }

    /// The inner sum in the form, one element of S per pair.
    fn openings(&self, lambda: &[E], pairs: &[Pair<F>]) -> Result<Vec<Vec<F>>, AkitaError> {
        pairs
            .iter()
            .map(|pair| {
                let mut out = vec![F::zero(); self.s];
                for (&weight, f) in lambda.iter().zip(&pair.f) {
                    add(&mut out, &mul(&self.iota(weight), f)?);
                }
                Ok(out)
            })
            .collect()
    }

    /// `<lambda,U>` using the dense inner sums from openings.
    fn form(&self, inner: &[Vec<F>], outer: &[Vec<F>]) -> Result<E, AkitaError> {
        let mut total = vec![F::zero(); self.s];
        for (e, u) in inner.iter().zip(outer) {
            add(&mut total, &mul(u, e)?);
        }
        self.project(&total)
    }
}

/// Evaluate the basis polynomials by multiplying individual ratios in E.
pub(super) fn lagrange<E: Field>(count: usize, t: E) -> Result<Vec<E>, AkitaError> {
    (0..count)
        .map(|i| {
            let mut result = E::one();
            for j in (0..count).filter(|&j| j != i) {
                let other = E::from_u64(j as u64);
                let denominator = E::from_u64(i as u64) - other;
                result *= (t - other) * denominator.inverse().ok_or_else(invalid)?;
            }
            Ok(result)
        })
        .collect()
}

/// H(t) = L(t)^T M L(t).
pub(super) fn h<E: Field>(matrix: &[Vec<E>], t: E) -> Result<E, AkitaError> {
    let weights = lagrange(matrix.len(), t)?;
    Ok(matrix
        .iter()
        .zip(&weights)
        .map(|(row, &l)| l * row.iter().zip(&weights).map(|(&m, &r)| m * r).sum::<E>())
        .sum())
}

pub(super) fn t_kappa<F: Field, E: ExtField<F>>(x: E, kappa: &[E]) -> E {
    kappa
        .iter()
        .enumerate()
        .map(|(r, &w)| w * x.frobenius_inv_pow(r))
        .sum()
}

/// Multiply c_i(X^rho) F_(i,x)(X) in the full A ring, then read out
/// the planes a + rho j of the folded source Z.
fn folded_source<F: Field>(
    pairs: &[Pair<F>],
    positions: usize,
    rho: usize,
    s: usize,
) -> Result<Vec<Vec<F>>, AkitaError> {
    let dimension = checked::product([rho, s]).ok_or_else(invalid)?;
    let mut z = vec![vec![F::zero(); dimension]; positions];
    for pair in pairs {
        let mut embedded = vec![F::zero(); dimension];
        for (slot, &c) in embedded.iter_mut().step_by(rho).zip(&pair.c) {
            *slot = c;
        }
        for (row, planes) in z.iter_mut().zip(pair.f.chunks_exact(rho)) {
            let mut source = vec![F::zero(); dimension];
            for (a, plane) in planes.iter().enumerate() {
                for (slot, &f) in source.iter_mut().skip(a).step_by(rho).zip(plane) {
                    *slot = f;
                }
            }
            add(row, &mul(&embedded, &source)?);
        }
    }
    Ok(z.iter()
        .flat_map(|row| (0..rho).map(move |a| row.iter().skip(a).step_by(rho).copied().collect()))
        .collect())
}

impl<F: Field, E: FpExtEncoding<F>> Group<F, E> {
    fn evaluate(
        &self,
        mode: BasisMode,
        kappa: &[E],
        alpha: E,
    ) -> Result<GroupResult<F, E>, AkitaError> {
        let [pack, tail, position, block] = &self.point;
        let wp = basis_weights(pack, mode)?;
        let wt = basis_weights(tail, mode)?;
        let wm = basis_weights(position, mode)?;
        let wb = basis_weights(block, mode)?;
        let s = wt.len();
        let width = checked::product([wp.len(), wm.len()]).ok_or_else(invalid)?;
        if self.gamma.is_empty() {
            return Err(invalid());
        }
        check_len(
            self.pairs.len(),
            checked::product([self.gamma.len(), wb.len()]).ok_or_else(invalid)?,
        )?;
        for pair in &self.pairs {
            check_len(pair.c.len(), s)?;
            check_len(pair.f.len(), width)?;
            for row in &pair.f {
                check_len(row.len(), s)?;
            }
        }
        let ring = Ring::<F, E>::new(s)?;
        let weights: Vec<_> = wm
            .iter()
            .flat_map(|&x| wp.iter().map(move |&a| x * a))
            .collect();
        let u: Vec<_> = self
            .gamma
            .iter()
            .flat_map(|&g| wb.iter().map(move |&b| g * b))
            .collect();
        let mut v = E::zero();
        let mut p = Vec::new();
        for (pair, &batch) in self.pairs.iter().zip(&u) {
            let mut partial = vec![E::zero(); s];
            for (row, &w) in pair.f.iter().zip(&weights) {
                for ((slot, &f), &tail_weight) in partial.iter_mut().zip(row).zip(&wt) {
                    *slot += w.mul_base(f);
                    v += (batch * w * tail_weight).mul_base(f);
                }
            }
            p.push(partial);
        }

        let mut inners = Vec::new();
        let mut outers = Vec::new();
        let mut omega = Vec::new();
        let mut lambda_star = vec![E::zero(); width];
        let mut u_star = vec![vec![F::zero(); s]; u.len()];
        let mut scalar_weights = vec![vec![E::zero(); s]; u.len()];
        for (r, &coefficient) in kappa.iter().enumerate() {
            let lambda: Vec<_> = weights.iter().map(|&w| w.frobenius_inv_pow(r)).collect();
            for (star, &l) in lambda_star.iter_mut().zip(&lambda) {
                *star += coefficient * l;
            }
            inners.push(ring.openings(&lambda, &self.pairs)?);
            let mut tail_form = vec![F::zero(); s];
            for (j, &w) in wt.iter().enumerate() {
                add(
                    &mut tail_form,
                    &mul(&ring.iota(w.frobenius_inv_pow(r)), &ring.monomial(j, true)?)?,
                );
            }
            let mut taps = Vec::new();
            for j in 0..s {
                taps.push(ring.project(&mul(&tail_form, &ring.monomial(j, false)?)?)?);
            }
            let mut outer = Vec::new();
            for ((&batch, star), row) in u.iter().zip(&mut u_star).zip(&mut scalar_weights) {
                let conjugate = batch.frobenius_inv_pow(r);
                let branch = mul(&ring.iota(conjugate), &tail_form)?;
                add(star, &mul(&ring.iota(coefficient), &branch)?);
                outer.push(branch);
                for (slot, &tap) in row.iter_mut().zip(&taps) {
                    *slot += coefficient * conjugate * tap;
                }
            }
            omega.push(taps);
            outers.push(outer);
        }
        let mut matrix = Vec::new();
        for inner in &inners {
            matrix.push(
                outers
                    .iter()
                    .map(|outer| ring.form(inner, outer))
                    .collect::<Result<_, _>>()?,
            );
        }
        let e = ring.openings(&lambda_star, &self.pairs)?;
        let direct = ring.form(&e, &u_star)?;
        let mut e_from_p = Vec::new();
        for partial in &p {
            let mut collapsed = vec![F::zero(); s];
            for (j, &x) in partial.iter().enumerate() {
                let term = ring.iota(t_kappa::<F, E>(x, kappa));
                add(&mut collapsed, &mul(&term, &ring.monomial(j, false)?)?);
            }
            e_from_p.push(collapsed);
        }
        let z = folded_source(&self.pairs, wm.len(), wp.len(), s)?;
        let mut difference = vec![F::zero(); checked::product([2, s]).ok_or_else(invalid)?];
        for (pair, opening) in self.pairs.iter().zip(&e) {
            add(&mut difference, &product(&pair.c, opening)?);
        }
        let mut w_z = Vec::new();
        for (&weight, plane) in lambda_star.iter().zip(&z) {
            let embedded = ring.iota(weight);
            w_z.push(eval(&embedded, alpha));
            for (slot, x) in difference.iter_mut().zip(product(&embedded, plane)?) {
                *slot -= x;
            }
        }
        let quotient = difference.iter().skip(s).copied().collect();
        Ok(GroupResult {
            v,
            matrix,
            direct,
            lambda_star,
            p,
            e,
            e_from_p,
            u,
            omega,
            scalar_weights,
            z,
            difference,
            quotient,
            w_z,
        })
    }
}

impl<F: Field, E: FpExtEncoding<F>> Fold<F, E> {
    /// Derive the omitted diagonal entry and interpolate v* from a message.
    pub fn verify_message(&self, message: &[E], tau: E) -> Result<(E, E), AkitaError> {
        let k = E::DEGREE;
        let sent = k.checked_sub(1).filter(|&n| n > 0).ok_or_else(invalid)?;
        check_len(
            message.len(),
            checked::product([2, sent]).ok_or_else(invalid)?,
        )?;
        let (diagonal, extra) = message.split_at_checked(sent).ok_or_else(invalid)?;
        let known: E = diagonal
            .iter()
            .enumerate()
            .map(|(r, &a)| a.frobenius_pow(r))
            .sum();
        let last = (self.v - known).frobenius_inv_pow(sent);
        let values = diagonal
            .iter()
            .copied()
            .chain([last])
            .chain(extra.iter().copied());
        let weights = lagrange(checked::sum([message.len(), 1]).ok_or_else(invalid)?, tau)?;
        Ok((last, values.zip(weights).map(|(y, w)| y * w).sum()))
    }

    /// Sum the group forms before evaluating H or constructing the message.
    pub fn evaluate(
        inputs: &[Group<F, E>],
        mode: BasisMode,
        tau: E,
        alpha: E,
    ) -> Result<Self, AkitaError> {
        let k = E::DEGREE;
        if inputs.is_empty() || k <= 1 || !k.is_power_of_two() {
            return Err(invalid());
        }
        let count = checked::product([2, k]).ok_or_else(invalid)? - 1;
        let kappa = lagrange(k, tau)?;
        let mut matrix = vec![vec![E::zero(); k]; k];
        let mut groups = Vec::new();
        let mut v = E::zero();
        let mut direct = E::zero();
        for input in inputs {
            let group = input.evaluate(mode, &kappa, alpha)?;
            v += group.v;
            direct += group.direct;
            for (row, term) in matrix.iter_mut().zip(&group.matrix) {
                add(row, term);
            }
            groups.push(group);
        }
        let diagonal = matrix
            .iter()
            .enumerate()
            .map(|(r, row)| row.get(r).copied().ok_or_else(invalid))
            .collect::<Result<Vec<_>, _>>()?;
        let mut message: Vec<_> = diagonal.iter().take(k - 1).copied().collect();
        for n in k..count {
            message.push(h(&matrix, E::from_u64(n as u64))?);
        }
        Ok(Self {
            groups,
            v,
            matrix,
            diagonal,
            message,
            kappa,
            direct,
        })
    }
}
