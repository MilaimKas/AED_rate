# Review findings and handover

Review of `aed_rate` at commit `4d7eb90` (December 2026), covering code, theory
and usability. **Nothing described here has been fixed yet.**

This is written for the next agent, who has access to the source papers. The
reviewers did not: every statement below about what a paper says comes from
this repository's own docs and comments, and needs checking.

**Main conclusion.** No absolute σ or k(T) from the package can be trusted yet.
The v' distribution is also not stable with diffuse basis sets.

## 1. What to do with this file

1. Answer the questions in section 2 from the papers. Give equation, table or
   page numbers, and quote the relevant definition.
2. Check the derivations in section 3 against the papers. If a paper disagrees
   with a derivation, explain the difference in convention. Do not simply adopt
   either one.
3. Record the answers in this file, then discuss the fixes with the
   maintainer before changing code. They want to go one step and one file at a
   time (see section 8).

Evidence labels:

- **[run]**: reproduced numerically during the review.
- **[derived]**: shown by algebra, not tested numerically.
- **[read]**: seen in the source code.
- **[reported]**: found by one reviewer and not checked a second time.

Papers, numbered as in `docs/theory.md`, plus Čížek:

- **[1]** Acharya, Kendall, Simons, *J. Am. Chem. Soc.* 106, 3402 (1984)
- **[2]** Acharya, Das, Simons, *J. Chem. Phys.* 83, 3888 (1985)
- **[3]** Simons, *J. Phys. Chem. A* 102, 6035 (1998)
- **[4]** Čížek, Horáček, Thiel, Hotop, *J. Phys. B* 34, 983 (2001)

## 2. Questions for the papers

**Q1. Čížek Eq. 2.7: how is the scattering state normalized?** [4]
The code uses σ = (2π²/E)(2J+1)ρ|V|² with F → sin(kR − Jπ/2 + δ), and cites
Eq. 2.7. That combination has units of length (finding A1). Find the exact
asymptotic form of their nuclear wavefunction and the definition of their
discrete–continuum coupling. Is there a statistical weight in the formula?

**Q2. What do the ΔJ = −1, 0, +1 columns mean in Tables II and III?** [2]
As transcribed in `scripts/validate_acharya.py`, the column ratios barely
depend on v':

| Table | ΔJ=−1 : 0 : +1 |
|---|---|
| II (J=1) | about 1.78 : 1 : 0.41 |
| III (J=2) | about 3.46 : 1 : 0.31 |

Independent radial (F') and rotational (F/R) integrals would not give constant
ratios. Do all columns share one nuclear integral multiplied by angular
factors? Do they include both radial and rotational coupling?

**Q3. What is the exact rotational coupling?** [2], near p. 3890
Find the angular integrals, their M dependence, and whether the electron's
orbital angular momentum is coupled to the rotor. Table I (J=0) is transcribed
with ΔJ=0 only. Is that because the rotational coupling vanishes at J=0? The
code gives a nonzero 0→1 coupling.

**Q4. Is the rate averaged over the ejected electron's direction?** [1, 2]
If so, where does the factor go? If not, comparisons need a factor of 3 for the
p-wave (finding A3).

**Q5. Which orbitals is the plane wave orthogonalized to?** [1, Eq. 4]
`theory.md` §6.1 says the anion's occupied orbitals, without the HOMO. Comments
in `coupling.py` cite the same equation for the neutral's orbitals. Also check
whether the low-k forms (k_x·x, k_z·z) are used with or without
orthogonalization.

**Q6. How was ∂φ/∂R computed?** [1, p. 3404]
`theory.md` §5.2 says LCAO coefficients were fitted to polynomials in R and
differentiated. Confirm this, and find the basis set, the polynomial order and
range, and whether AO motion was included.

**Q7. How is the state F_{E,J} normalized, and what are the rate units?** [2]
`theory.md` §7.3 says no source states the normalization. Check that. A
state-to-state rate in s⁻¹ needs a stated time or box convention.

**Q8. Are the parameters and tables transcribed correctly?** [1, 2]
Check these OH⁻/OH values and Tables I–III in `scripts/validate_acharya.py`:

| | D_e (Ha) | β (Bohr⁻¹) | R_e (Bohr) |
|---|---|---|---|
| OH⁻ | 0.1830 | 1.152 | 1.822 |
| OH | 0.1698 | 1.214 | 1.834 |

Also check the EA (the code uses 1.8276 eV), and look closely at the v'=8
entry of Table I (0.113, against 68.8 for v'=7).

**Q9. How do they treat degeneracy and k(T)?** [2, Eqs. 3–6]
Look for factors for the four π electrons and for the O⁻ + H entrance channels
(finding A4), for the definition of J_M, and for the units of k(T).

## 3. Formula errors

### A1. σ is missing a factor 2/k — [derived] twice independently, [run]
`aed_rate/rate/state_to_state.py:531`

Here k = √(2μE) is the nuclear wavenumber. For unit-amplitude F:

- The incoming part of sin(kR) has amplitude 1/2, so its radial flux is v/4,
  with v = k/μ.
- The reaction probability is P = 2πρ|V|² / (v/4) = 8πμρ|V|²/k.
- σ = (π/k²)(2J+1)P = 8π²μ(2J+1)ρ|V|²/k³

Using k² = 2μE:

```
σ = (4π² / (k E)) (2J+1) ρ |V|²        code: (2π² / E) (2J+1) ρ |V|²
```

The energy-normalized form, (4π³/k²)(2J+1)ρ|V_E|² with F_E = √(2μ/πk) sin(…),
gives the same result.

- The solver's amplitude is 1.000 at 66, 256 and 732 cm⁻¹, so it does not
  absorb the factor.
- 2/k for OH⁻ is 1.96, 1.00 and 0.59 at those energies, so the energy
  dependence is wrong too.
- As E → 0 the coded σ (J=0) levels off. The corrected σ goes as 1/k, as
  Wigner's law requires. `scripts/sigma_anatomy.py:16` describes the flat
  behaviour as physical.

### A2. The rotational coefficient is ⟨cos θ⟩ — [run]
`aed_rate/rate/state_to_state.py:79`, `docs/theory.md` §4.4

By quadrature, `angular_coupling_coefficient` equals ⟨Y_J'0|cos θ|Y_J0⟩, not
the documented ⟨Y_J'0|∂/∂θ|Y_J0⟩:

| J → J' | code | ⟨cos θ⟩ | ⟨∂/∂θ⟩ |
|---|---|---|---|
| 0 → 1 | 0.577 | 0.577 | 0 |
| 1 → 0 | 0.577 | 0.577 | −1.360 |
| 1 → 2 | 0.516 | 0.516 | 0.380 |
| 2 → 1 | 0.516 | 0.516 | −2.281 |

The body-frame coupling is −(J₊L₋ + J₋L₊)/(2μR²) [derived]. Its amplitude goes
as √(J(J+1)): zero at J=0, then growing. The coded coefficient tends to 1/2.

Replacing it with ⟨∂/∂θ⟩ is probably not the right fix. A proper treatment
couples the electron's l and the product rotation J' to a conserved total J.
The channel rules then change: an s-wave gives J'=J, and a p-wave gives J'=J
and J±1. Settle Q2 and Q3 first.

`TestAngularCouplingCoefficient` in `tests/test_rates.py` asserts the current
formula, so it has to change with it.

### A3. The p-wave is 3 times too large — [derived]
`aed_rate/electronic/coupling.py:1005-1006`, and `:279` (low-k form)

ρ = k/(2π²) already counts all directions of the ejected electron, so |m|² must
be averaged over direction. The code uses 3j₁(kr)·x/r, which is k along x. The
average of k̂ₓ² is 1/3. The s-wave term is correct, so the s:p ratio is also
wrong.

### A4. Electronic degeneracy is missing — [derived]
Absent from the code, README and `theory.md`.

- Final states: a π⁴ HOMO has four equivalent spin-orbitals, giving ×4. LiH⁻
  has one σ electron, giving ×1.
- Entrance channel: O⁻(²P) + H(²S) has 12 states, of which one is ¹Σ⁺, giving
  ×1/12 if fine structure is ignored.

### A5. Pekeris closes partial waves too early — [run]
`aed_rate/nuclear/morse_solver.py:432`,
`aed_rate/rate/state_to_state.py:572`

The Pekeris form of 1/R² tends to a constant at large R, not to 0. That adds a
false threshold and shifts k for every J > 0.

| E (cm⁻¹) | highest J in the code | highest J, true barrier |
|---|---|---|
| 66 | 3 | 9 |
| 256 | 6 | 17 |
| 732 | 11 | 26 |

With the exact centrifugal term, σ_AD rose by 8.2, 7.8 and 5.6 times. **These
factors are provisional**, because they still used the coefficient from A2.
Numerov does not need Pekeris, so scattering states can use the exact term.
The Morse curve also lacks the −α/2R⁴ tail, which opens still more partial
waves [reported].

### A6. `thermal_rate` returns 0 or crashes — [run]
`aed_rate/rate/thermal.py:88, 166`

- k(100 K) = k(300 K) = 0. The barrier is measured from the anion minimum
  (at least 0.183 Ha) but compared with the collision energy (about 1e-3 Ha).
- At 1000 K it raises `ValueError: State v=19 not bound at J=11`.
- Correcting the energy zero is not enough. The underlying rate depends on the
  box size, and the prefactor does not give volume/time [derived]. Rebuild it
  from the corrected σ:

```
k(T) = √(8/(πμ)) (k_B T)^(-3/2) ∫ σ(E) E exp(−E/k_B T) dE
```

## 4. Coupling problems

### B1. The plane wave uses unconverged neutral orbitals — [run]
`aed_rate/electronic/coupling.py:972-978`

- The neutral ROHF does not converge at 26 (6-31G), 28 (6-311+G**) and 78
  (aug-cc-pVDZ) of 78 geometries. Nothing checks this.
- CPSCF fixes the occupied–occupied block by convention, not as the true
  response. That is harmless only if the plane wave is orthogonalized to the
  same anion orbitals.

`m_rot` at k = 0.07, compared with a rigid rotation of the HOMO ("full"):

| Basis, R (Bohr) | neutral: code / full | anion: code / full |
|---|---|---|
| 6-31G, 1.82 | 0.180 / 0.052 | 0.182 / 0.182 |
| 6-31G, 2.5 | 0.355 / 0.217 | 0.307 / 0.307 |
| 6-311+G**, 1.82 | −0.262 / −0.457 | −0.227 / −0.198 |
| 6-311+G**, 2.5 | 0.151 / −0.084 | 0.150 / 0.167 |

Using the anion's orbitals would also remove the neutral SCF. This run included
the HOMO in the anion set; the Acharya convention (Q5) may exclude it.

### B2. AO motion is not negligible in polarized basis sets — [run]
`docs/theory.md` §5.2. The symmetry argument holds only for s functions on H.
In 6-31G the coefficient-only `m_rad` is exact. In 6-311+G** at k = 0.07 it is
−0.0083 against +0.0124 (R = 1.5), −0.125 against −0.111 (R = 1.82), and
within about 1% at R = 2.5. These used the neutral orbitals from B1.

### B3. RHF fails for the stretched anion — [run]
RHF lies above UHF by 0.4 eV at 2.8 Bohr, 1.0 eV at 3.2 and 3.4 eV at 7.4
(6-311+G**). It separates toward O + H⁻ (Mulliken charge on H −0.81) instead of
O⁻ + H.

### B4. `ElectronicCoupling` is unreliable — [run]
`InterpolatedCoupling` does not share these faults.

- The degenerate π HOMO has an arbitrary orientation. At R = 3.0 Bohr `m_rad`
  is 1e-15 instead of −0.62.
- The high-k branch does not orthogonalize: `continuum.py:197` ignores the
  grid weights. The low-k branch does not orthogonalize at all [read].
- `wavefunctions.py:291` returns the wrong HOMO for LiH⁻ (1, not 2), because
  UHF occupations are a 2-D array, not a tuple.

## 5. The disagreement with Acharya Table I

J=0 → J'=0 at 66 cm⁻¹, relative to v'=6 [run]:

| v' | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|
| Acharya (transcribed) | 0.10 | 0.49 | 1 | 0.55 | 0.001 |
| 6-31G | 0.009 | 0.09 | 1 | 2.20 | 0.65 |
| 6-311+G** | 0.11 | 0.61 | 1 | 0.25 | 2.16 |
| aug-cc-pVDZ | 0.40 | 0.74 | 1 | 0.12 | 0.15 |

- **What we know.** The coupling integral is a small remainder of large
  cancelling parts. With 1% random noise on each R point of `m_rad` (300
  draws), the peak landed on v'=3 to 8 for 6-311+G** and 3 to 7 for
  aug-cc-pVDZ. 6-31G stayed at v'=7 in 298 draws. Independent noise at every
  point is a harsh test.
- **What does not explain it.** Full derivatives with anion orthogonalization
  (HOMO excluded) do not restore Acharya's shape. Findings A1–A4 cannot affect
  it: at fixed E and J they are constant factors on this radial channel.
- **Unproven hypothesis.** B3 distorts `m_rad` at large R. To test it,
  recompute `m_rad` with a method that dissociates to O⁻ + H, such as CASSCF or
  EOM-IP Dyson orbitals, then repeat the noise test.

Q6 matters most here: a smooth polynomial fit could give a very different
derivative from CPSCF. One reviewer's low-order fits did not recover v'=6
[reported].

## 6. Silent wrong numbers, tests and docs

**Inputs and defaults** [run]

- E = 66.0 (cm⁻¹ passed as Hartree) gives a σ about 10⁷ times too large. E < 0
  gives 0, and J = −1 gives `nan`.
- An OH coupling file runs on LiH without complaint, because the `.npz` stores
  no atoms, basis, charge or spin.
- An `EA` that disagrees with `neutral.V_0` by 0.5 eV changes σ about 100
  times, with no check.
- The default `n_grid=500` gives σ_AD 27% below the 6000-point value.
- For LiH at 0.5 meV, the default `r_max=15` gives 0.27 of the converged σ
  (J=0, model coupling). It is stable from 25 Bohr.
- D_e(AB) + EA − D_e(AB⁻) should equal the fragment's EA. It is 1.728 eV in
  `create_oh_system` (should be 1.461) and 1.135 in `create_lih_system` (should
  be 0.754). The Acharya set gives 1.468.
- The reported scattering phase shift is always 0. σ does not use it.

**Tests and scripts**

- `scripts/precompute_coupling.py:95` writes `…_631g.npz` by default, but the
  tests look for `…_6-31g.npz`, so 16 tests stay skipped [read, run].
- `tests/test_coupling.py:193` (`test_matches_finite_difference`) compares
  nothing [read]. No test covers k(T) or an absolute σ.
- `tests/conftest.py` has its own coupling class without the s-wave [read].
- `scripts/plot_coupling_integrand.py:107` crashes: it unpacks two values from
  a function that returns three [run].
- `scripts/plot_morse_wavefunctions.py` needs an existing `plots/` folder
  [run].

**Documentation**

- `theory.md` never mentions the cross section. §7.3 says 6-311+G** reproduces
  Acharya's peak at v'=6. It peaks at v'=8, as the README says [run].
- README snippet 2 is a template that fails as written [run]. Snippet 3 uses
  undefined names and runs thousands of CPSCF calculations [reported].
- There is no licence file.

## 7. Checked and found correct

- The golden rule 2πρ|V|² with 1/μ, and ρ = k/(2π²) with the L³ cancellation.
- Using dF/dR with no extra −F/R term [reported].
- A single net 1/R in the rotational integral. The code is right; `theory.md`
  §4.2–4.3 and the comment at `coupling.py:1019` are misleading [reported].
- The CPSCF radial coefficient response, against finite differences [run].
- σ(J=0) is converged at 6000 radial points for OH⁻ at 66 cm⁻¹ [run].
- For OH⁻ at J=0, moving the coupling cutoff from 4.4 to 10 Bohr does not
  change the v' distribution [run].

## 8. Suggested order of work

1. Answer section 2, starting with Q1–Q4.
2. A1, with a test that σ·k becomes constant as E → 0 for J=0.
3. A5, using the exact centrifugal term for scattering states.
4. A2 and A3 together, after the angular momentum coupling is re-derived. Test
   that the rotational coupling is zero at J=0.
5. A4, then A6 rebuilt from σ.
6. B1, then the inputs, tests and docs in section 6.
7. The section 5 test with a better electronic structure method.

`CLAUDE.md`-style rules from the maintainer: discuss each step before acting,
change one file at a time, use type hints and short NumPy-style docstrings, do
not add dependencies or edit `pyproject.toml` without asking, and run Python
through `uv run`.

**To reproduce:** `uv sync --extra pyscf --group dev`, then generate the grid
under the name the tests expect (this takes seconds):

```bash
uv run python scripts/precompute_coupling.py --basis 6-31g \
    --out oh_minus_coupling_6-31g.npz
uv run pytest
```

The review's own check scripts were temporary and are not in the repository.
