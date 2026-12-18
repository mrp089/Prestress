# Why the cylinder behaves differently from the heart

Overnight debugging, 17-18 December 2026. Question: why do the AIM residual
and the G&R equilibration converge so differently on Latorre's cylinder than
on the heart, and can the three cases run with the same settings and inputs?

## Short answer

Three separate things were mixed together; the fourth point answers the
settings question.

1. **The AIM is slower on the cylinder because of its parameters, not its
   settings.** The AIM rebuilds every fibre's deposition stretch from the
   current reference, so at the image only elastin depends on X. The forward
   solve that turns that imbalance into a displacement carries the fibres'
   stiffness as well. One AIM step therefore corrects X by roughly
   k_e / (k_e + k_f) of what it should, and that ratio is 0.05-0.17 on the
   cylinder, 0.72 on the heart and 0.94-0.99 on the aorta (table below). The
   same ratio predicts how far each iterate sits from the converged reference
   relative to its residual, and it matches all three ladders.
2. **The G&R test amplifies the cylinder's error for the same reason, and
   its sigma_h state is unstable.** With every family held at sigma_h the
   fibres lose their stiffness and add the softening of a constant stress
   (the soap-bubble effect). The cylinder's wall misses the thin-wall
   stability bound 2 mu lam_r^2 > sum phi sigma_h n_theta^4 by 13x; the heart
   clears it by about 50x and the aorta by 120x or more. Hold-and-release still
   finds the equilibrium nearest the image, because Newton does not care
   whether an equilibrium is stable, but the displacement it measures is
   about 50x the AIM residual instead of about 1x.
3. **The mass-balance runs failed for a reason unrelated to either: a wrong
   tangent in the plugin.** FEBio's three-field domain takes the material's
   deviatoric tangent as a major-symmetric tensor. The mass-balance factor
   (1 - phi_e J_o/J)/phi_c0 has no potential, so its true tangent is not
   symmetric, and the plugin's `supersymm()` dropped the antisymmetric part.
   Newton then converged linearly with a zigzag (or diverged) at a rate set by
   fibre stress over matrix stiffness: harmless on the heart (0.04), fatal on
   the cylinder (4). What I reported yesterday as "a round-off stall" was this.
   Fixed mass does have a potential (W = phi sigma_h J_o ln lambda-bar), which
   is why every fixed-mass run converged quadratically.
4. **One set of settings now runs all three.** AIM: Anderson 15,
   beta_max 2, 10 load steps, FEBio etol 1e-16, rtol 1e-15,
   min_residual 1e-16, max_ups 0. Equilibration: hold at the forward
   solution, fade, release floor 1e-15, full tangent, the hold's free node
   inside the wall. The FEBio tolerances and load steps made no difference.
   The AIM settings mattered only in one combination: the heart's and
   aorta's old Anderson 5 with beta_max 8 makes the cylinder 20x slower.
   With the common settings the cylinder's AIM is unchanged, the aorta
   reaches its floor 4 iterates sooner, and the heart stays within 13% of
   its Fig. 2 run at every iterate and reaches the same 1e-10 mm floor at
   iterate 14. The one setting that cannot be shared is the cylinder's
   start: from the image its AIM fails under every variant tried, because
   its reference lies about half the radius away.
5. **The cylinder's G&R test has a second equilibrium, at its loaded free
   end.** Four of the cylinder's roughly 180 converged releases (two runs,
   two laws) end with a wrinkle of four or six circumferential waves at the
   end that carries the dead axial load; every other release is
   axisymmetric to 1e-8 mm. The same iterate, released twice, landed once
   on each branch, and only the wrinkled one sits far above the trend
   (iterate 10: 3.6e-3 against 1.8e-3 mm). The heart and aorta have no free
   edge: their openings are clamped. Section 4.

With the tangent fixed, Fig. 2's cylinder column now shows the same test
as the aorta and heart, under the same law (mass balance): 42 of 45
equilibrations converge, at 16-235x the AIM residual (fixed mass: all 45,
7-157x). Iterates 1-3 still fail under mass balance. The figure and caption
are committed (9e2e40f); the Methods sentence saying the test is not
possible for the cylinder is not changed and now contradicts the figure.

![](cylinder_vs_heart.png)

(a) Distance of each AIM iterate from the ladder's last iterate, per unit
residual, for iterates whose residual is at least 100x the last one (beyond
that X* is no longer much closer to the answer than X_k). Dashed: the
prediction (k_e + k_f)/k_e. (b) Displacement of the G&R test over the AIM
residual for every iterate tested. First column: Fig. 2's cylinder (96x6x16,
all 45 iterates, full tangent). Second and third: the 48x3x8 cylinder with
its elastin 10x and 100x stiffer, run before the tangent fix. Heart and
aorta: the Fig. 2 ladders. Below each column the
thin-wall stability margin 2 mu lam_r^2 / sum phi sigma_h n_t^4.

## 1. AIM convergence

| | k_elastin [kPa] | k_fibres [kPa] | k_e/(k_e+k_f) | predicted \|X_k - X*\| / U_k | measured |
|---|---|---|---|---|---|
| cylinder, hoop | 227 | 1122 | 0.17 | 6 | 4-40, typically 10 |
| cylinder, axial | 167 | 3051 | 0.05 | 19 | |
| heart, myocyte direction | 181 | 70 | 0.72 | 1.4 | 1.0-1.7 |
| aorta, axial-ish | 4800 | 284 | 0.94 | 1.06 | 0.9-1.8 after iterate 10 |

k_e = 4 c_1e (lam_t^2 + lam_r^2) at the image's elastin stretch;
k_f = sum phi_k lam dsigma_k/dlam n_k^4 at each family's deposition stretch,
from the plugin's own fibre law. The cylinder's elastin carries 0.34 of the
mass with c_e = 44.9 kPa against collagen at lam = 1.25 with c_2 = 4.08; the
heart's elastin is 84 kPa against myocytes barely past slack (1.05) and
collagen at 1.01; the aorta's elastin is 1000 kPa.

What does not explain it: making the cylinder's elastin 10x or 100x stiffer
(same mesh, same settings) made its AIM worse, not better, stalling near
1e-4 mm. That run changes the pressure and puts a neo-Hookean wall at
lam_theta = 1.9, past the inflation limit point of a neo-Hookean tube, so it
tests something else; it is in the log below for completeness.

## 2. The G&R test on the cylinder

With every family at sigma_h a fibre carries a constant Cauchy stress, like
the surface tension of a soap film, and a pressurised membrane of that kind
loses pressure as it inflates. Only elastin pushes back. At fixed axial
stretch the thin-wall pressure is

    p ~ sigma_f / lam_t^2 + mu (1 - lam_r^2 / lam_t^2),

which rises with lam_t only while 2 mu lam_r^2 > sigma_f, the criterion
already in `scripts/mouse_dta.py`. The cylinder has 2 mu lam_r^2 = 6.4 kPa
against sum phi sigma_h n_t^4 = 85 kPa: unstable by 13x. The heart has
91 kPa against 1.7 (stable by about 50x), the aorta about 1900 against 2-16
(stable by 120x or more).

The same stiffness numbers predict the amplification U_G&R / U_AIM, which is
(k_e + k_f) / (k_e - softening): 1.4 for the heart (measured 1.0-1.7) and
1.06 for the aorta (1.06-1.25). For the cylinder the denominator is near zero
or negative, and the measured ratio is about 50 under fixed mass.

The test that settles it is the cylinder itself with stiffer elastin, same
mesh (48x3x8), same settings, same AIM and equilibration code (old symmetric
tangent):

| elastin | 2 mu lam_r^2 vs 85 kPa | U_G&R/U_AIM, fixed mass | mass balance |
|---|---|---|---|
| Table 1 | 6.4, unstable 13x | 5-23 | fails on 7 of 11 iterates |
| 10x | 64, marginal | 7-92 | converges, 7-144 |
| 100x | 644, stable 8x | 1.3-3.5 | converges everywhere, 0.7-2.4 |

At 100x the cylinder looks like the heart: both laws converge and the
equilibrated state sits within 1-3x the AIM residual of the image. So the
size of the cylinder's G&R ratio is a property of Eq. 3 applied to a
fibre-dominated wall, not of the cylinder's mesh, boundary conditions or
solver settings. Clamping the length instead of the dead end load does not
change the criterion.

## 3. The plugin's tangent

Evidence, cylinder iterate 20, the same release step under the two laws
(FEBio squared residual norms):

    fixed mass                   1.3e-7  1.5e-7  1.3e-20                quadratic
    mass balance, symmetrised    5.4e-7  3.3e-6  1.3e-9  1.4e-8  3.3e-11  4.0e-10  9.4e-13 ...
    mass balance, full tangent   5.4e-7  2.4e-8  1.0e-19                quadratic

With the full tangent iterate 20 converges through the whole release with no
floor, to 8.86e-4 mm (126x its AIM residual; fixed mass 3.61e-4, 51x).
Across all 45 iterates of Fig. 2's run (`output/cyl_fig2_ft`, hold at the
forward solution, fade, release floor 1e-15 relative): fixed mass converges
on all 45 with the same values as before to seven digits; mass balance on
42, against 31 before the fix with the same floor and 3 with the old
default. The mass-balance ratio is about 2.5x the fixed-mass one
(16-235 against 7-157).
Fixed mass is identical with either domain (3.6126e-4 and 1.9562e-2 mm at
iterates 20 and 3), as it has to be.

Iterate 3 still fails under mass balance with the full tangent: its first
Newton step after releasing 10% of the holding force is large and inverts
elements, at every retry down to 1%. Its AIM residual is 1e-3 mm against a
radial element size of about 7e-3 mm, so J/J_o is off by up to 9% and the
state is far from any equilibrium of the unstable sigma_h problem; there is
no reason to expect Newton to find one from there.

The fix is a three-field domain in the plugin, `prestress-mbe-solid`, that
assembles the material part of the element matrix from the unsymmetrised
tangent over both triangles (`febio_plugin/FEPrestressMBEDomain.cpp`). It
reuses FEBio's geometric and dilatational parts and changes no stress, so
converged states are unchanged; `write_mbe_feb(full_tangent=True)` and
`--full-tangent` on all three drivers select it.

## 4. A second equilibrium at the cylinder's free end

The common-settings rerun (`cyl_u_a15b2`) reproduces Fig. 2's cylinder
ladder (`cyl_fig2_ft`): AIM residuals to three or four digits through
iterate 30, fixed-mass rows to 0.5% at every iterate through 30 but one.
After iterate 30 the two AIM runs themselves drift apart (up to 2x in the
residual) and so do the rows. Mass balance disagrees at four: iterates 1 and 2 (both runs fail), 4 (Fig. 2:
2.04e-2, rerun 9.64e-3 mm), 10 (1.82e-3 against 3.65e-3) and 14 (1.04e-3
against 1.73e-3). Fixed mass disagrees at iterate 1 (2.53e-2 against
3.81e-2). The two runs' iterates differ in the fourth digit, so the
disagreement is not in what is being released.

Splitting each release, x(t = 2) - x(t = 1), into its average over every
ring of nodes (the axisymmetric part) and the rest
(`scratch_modes.py` in `~/repos/Prestress-l2`, all 48 + 45 iterates, both laws):

| iterate, law | run | max \|release\| [mm] | axisymmetric rms | rest, rms | waves |
|---|---|---|---|---|---|
| 1, fixed mass | Fig. 2 | 2.32e-2 | 1.31e-2 | 1.4e-8 | |
| | rerun | 3.60e-2 | 1.30e-2 | 5.1e-3 | 4 |
| 4, mass balance | Fig. 2 | 2.04e-2 | 5.20e-3 | 2.6e-3 | 6 |
| | rerun | 9.60e-3 | 5.05e-3 | 1.1e-9 | |
| 10, mass balance | Fig. 2 | 1.77e-3 | 9.92e-4 | 4.4e-9 | |
| | rerun | 3.60e-3 | 1.02e-3 | 3.8e-4 | 6 |
| 14, mass balance | Fig. 2 | 1.06e-3 | 7.38e-4 | 4.4e-8 | |
| | rerun | 1.75e-3 | 7.23e-4 | 2.5e-4 | 6 |

Every other converged release, in either run, has a non-axisymmetric part
below 1e-6 mm, mostly 1e-9 to 1e-8. Where the two runs disagree, one of
them carries a wrinkle with four or six circumferential waves and the
other does not, and the axisymmetric parts agree to 3%. The mass-balance
releases that fail at iterates 1 and 2 were growing four- and eight-wave
modes when they stopped, though at 1-3% of the axisymmetric motion.

Iterate 10 shows how a release picks its branch. The six-wave amplitude
of the axial displacement stays between 1e-11 and 2e-10 mm up to t = 1.8,
is 5e-9 at t = 1.9 and 2.3e-5 at t = 2. In that last step, where the last
10% of the holding force goes, Newton needed 27 iterations, with the
residual rising to three times its initial value before converging
quadratically. In Fig. 2's run the same step stalled near 5e-8 (squared
norm) for nine iterations, then converged and stayed axisymmetric. Both
end below the release floor (1.3e-12 and 5.2e-12 against 6.1e-12,
squared), so both are equilibria. A stall like that is what Newton does
near a singular tangent, and two equilibria this close to each other, one
reached from round-off, put a branch point near the end of the release.

The wrinkle sits at the end that carries the dead axial load. At
iterate 10 its circumferential amplitude is about 1e-3 mm for z >= 0.94,
1e-5 mm at mid-length and 1e-7 mm at the symmetry plane z = 0. It is
mostly in-surface (circumferential 1.0e-3, axial 1.7e-3, radial 6e-4 mm at
the end) and grows from the lumen to the outer wall (6.6e-4 to 9.8e-4 mm).
That fits section 2: with every family at sigma_h the fibres resist
in-plane shear only through their stress, and the cylinder's elastin is
13x too soft to make up for it. A free edge has nothing else holding it.
The heart and aorta have no free edge; their openings are clamped.

The AIM iterates themselves stay axisymmetric (`scratch_aim_modes.py`, same place).
Since X* is axisymmetric, any non-axisymmetric part of X_k is error. That
part is below 2% of the residual through iterate 30 (1e-15 mm at
iterate 1, 2e-8 mm at iterate 30) and reaches 10-35% only near the floor
(1.5e-7 mm at iterate 34). The wrinkle belongs to the G&R test, not to the
AIM.

What this means for Fig. 2: at the wrinkled iterates the plotted maximum
is the wrinkle plus the axisymmetric response, which is what Latorre's
model and the thin-wall analysis describe. The common-settings draft shows
it as measured, so iterates 10 and 14 sit 2x and 1.7x above their
neighbours' trend.

Two set-ups would remove the branch, neither tried: keep the loaded end
planar (every end node with the same axial displacement, which FEBio can
impose as linear constraints, the plane-sections assumption of the
thick-wall solution) or clamp the end ring in its plane. Both change the
cylinder's input file, and the second also changes the AIM's answer near
the end.

## Settings that differed

| | cylinder (Fig. 2 run `cyl_fig2_r06`) | aorta, heart (`launch_tight.sh stiff`) |
|---|---|---|
| driver | `mouse_dta.py --recover` | `run_aorta_equilibrated.py`, `run_heart_equilibrated.py` |
| FEBio tolerances, AIM | writer defaults: etol 1e-8, rtol 1e-6, min_residual 1e-10 | etol 1e-16, rtol 1e-15, min_residual 1e-16, max_ups 0 |
| load steps | 40 | 10 |
| Anderson window | 15 | 5 |
| beta_max | 2 | 8 |
| start | thin-wall estimate | imaged geometry |
| residual | scaled by the prestretch (`--scale prestretch`) | absolute |
| fibre directions | pulled back from the image at every iterate | one fixed field |
| boundary conditions | dead end loads, symmetry planes | clamped rings; aorta adds a 1 kPa/mm Robin support, heart an elastic support at the great vessels and a pericardium |
| equilibration | hold at the forward solution, release (the ramp collapses) | ramp |

The input files themselves already come from one writer (`write_mbe_feb`)
and one material (`prestress_mbe`); a structural diff of one AIM input per
case differs only in material parameters, element type (hex8, penta6,
tet10), boundary conditions and loads. One difference worth knowing: the
heart's bulk modulus is 150 kPa, 3.3x its matrix shear modulus, against
1470x on the cylinder and 830x on the aorta.

Clamping the cylinder's ends like the aorta's rings would not stabilise its
G&R test: at fixed axial stretch the thin-wall criterion is the same
2 mu lam_r^2 > sigma_f. The Robin support is anchored at the reference
configuration, not the image, so on the cylinder it would carry load and
move X_e away from Latorre's answer.

## Can the three run with the same settings?

Yes, except for the cylinder's start, which cannot be the image. The
heart and aorta move to the cylinder's Anderson 15 with beta_max 2 and
everything else is shared.

AIM. Fig. 2's cylinder mesh (96x6x16), from the thin-wall estimate,
max|U_k| in mm. Every run but the first uses the heart's FEBio tolerances
(etol 1e-16, rtol 1e-15, min_residual 1e-16, max_ups 0):

| run | load steps | Anderson | beta_max | k = 20 | 30 | 40 | 48 |
|---|---|---|---|---|---|---|---|
| Fig. 2 (`cyl_fig2_r06`, writer's tolerances) | 40 | 15 | 2 | 7.0e-6 | 1.1e-6 | 3.9e-8 | 2.1e-8 at 45 |
| `cyl_u_tol` | 40 | 15 | 2 | 7.0e-6 | 1.1e-6 | 5.2e-8 | 1.1e-8 |
| `cyl_u_a15b2` | 10 | 15 | 2 | 7.0e-6 | 1.1e-6 | 5.2e-8 | 1.7e-8 |
| `cyl_u_a15` | 10 | 15 | 8 | 7.0e-6 | 1.1e-6 | 5.0e-8 | 1.0e-8 |
| `cyl_u_b2` | 10 | 5 | 2 | 1.1e-5 | 3.2e-7 | 7.5e-8 | 2.3e-8 |
| `cyl_u_seed` (the heart's AIM settings) | 10 | 5 | 8 | 1.2e-5 | 7.8e-6 | 1.0e-6 | 2.4e-7 |

The FEBio tolerances and the number of load steps change nothing. Neither
does beta_max on its own, nor the Anderson window on its own: the cylinder
slows down only with both the short window and the large cap, Anderson 5
with beta_max 8, which is what the heart and aorta used. The logs show one
event behind it. With a window of 5, the Aitken factor (the relaxation of
the part of the residual the window cannot explain) reaches 3.10 at
iterate 13 and the residual jumps from 4.7e-5 to 7.1e-5 mm. The next
Aitken update then drops the factor to its floor of 0.05, where it stays
for iterates 14 to 17 and again 25 to 31, and the residual sits at
7.7e-6 mm from iterate 23 to 31. Capped at 2, the same step overshoots
less (4.9e-5 mm), the factor falls only to 0.11 and is back above 1 by
iterate 19. With a window of 15 the factor never exceeds 1.5, so the cap
never binds; it also sits at its floor for iterates 15 to 28, but the
window alone keeps the residual falling.

The aorta tolerates the cylinder's settings and gains from them. With
Anderson 15 and beta_max 2 (`aorta_a15b2`, 48 iterates, the heart's FEBio
tolerances) its residual is the same as before through iterate 7, 6.6e-6
against 2.2e-5 mm at iterate 20 and 1.7e-8 against 1.9e-7 mm at iterate
30, and it reaches its floor of 2.2e-9 mm at iterate 34 instead of 38. The
floor itself does not move. The heart with the same settings
(`heart_a15b2`) matches its Fig. 2 run to four digits through iterate 8,
differs by at most 13% after that (2.11e-7 against 1.86e-7 mm at
iterate 9, 3.61e-8 against 3.65e-8 at 10, 1.68e-9 against 1.56e-9 at 12)
and reaches the same floor, 2.0e-10 mm at iterate 13 and 1.0e-10 at 14.
Anderson 15 with beta_max 2 is therefore the common AIM setting: it
costs the heart nothing, saves the aorta four iterates and saves the
cylinder a factor of 20.

The residual scale (`--scale prestretch` on the cylinder only) is not a
difference in the iteration: it divides the residual for the stopping
tests and the printout, and with a fixed number of iterates it changes no
iterate.

It cannot use their start. From the image, with those settings, the
cylinder's AIM fails within five iterates on both meshes: the first
multisecant step divides a 4.5e-2 mm residual by a sensitivity of about 0.1
and inverts elements. Capping each update at 2x or 4x the first residual
stops the immediate inversion but not the wandering: capped at 2x, the
residual stays between 1.5e-2 and 7.3e-2 mm for all 40 iterates (38 capped
steps, 20 backtracks); capped at 4x, it stops at iterate 16 with no solvable
step. Plain Aitken (Anderson off, Algorithm 1 as
published) survives the first iterates, reaches 9.4e-3 mm at iterate 7, then
its step estimate turns negative, is clipped to beta_min = 0.05 and the
residual creeps down by 0.3% per iterate (1.25e-2 mm at iterate 23). The 96x6x16
runs on the cluster fail the same way as the local 48x3x8 ones (no solvable
step at iterate 5, residual 1.1e-1 mm), with 10 or 40 load steps. The image is a poor
start here for a physical reason: Latorre's vessel is inflated to
lam_theta = 1.9, so its reference is roughly half the image's radius away
from it, against a few per cent on the heart. The thin-wall estimate is the
natural first iterate for a vessel whose closed-form solution exists, and it
is the only setting in which the cylinder differs.

Equilibration. Hold at the forward solution, release with the fade, release
floor 1e-15 relative to the hold's first residual, full tangent. On the
aorta this reproduces the ramp rows to all seven printed digits under both
laws, at iterates 10, 30 and 40 (for example 2.741698e-9 and 2.736820e-9 mm
at iterate 40, fixed mass and mass balance), each release step converging in
one Newton iteration. On the heart, hold and fade with the old tangent
reproduce the ramp's fixed-mass rows exactly at iterates 8 and 14; under mass
balance they give 2.044353e-6 against the ramp's 2.044406e-6 at iterate 8,
and 1.73e-10 against 2.24e-10 at iterate 14, where the ramp's value was the
one that sat above the line in Fig. 2 (ratio 2.24). With the full tangent
(FEBio's `secant_tangent` on the tet10 mesh) hold and fade reproduce the
ramp at iterate 3 under both laws to all seven digits (3.238803e-2 and
3.223920e-2 mm) and the fixed-mass rows at iterates 8 and 14; under mass
balance they give the same 2.044353e-6 and 1.732164e-10 mm as with the old
tangent, every release converging (one Newton iteration per release step at
iterates 8 and 14, two at iterate 3). At iterate 14 mass balance and fixed
mass now agree to seven digits, as they must at a converged reference where
J = J_o. The ramp's 2.24e-10 was therefore the ramp stopping short, not the
law, and the heart's point above the line in Fig. 2 goes away with the
common equilibration. A first attempt at this check (moved aside to
`output/heart_check_3field_tet10` on the cluster) started 14 s before the
tetrahedron branch of `_full_tangent_domain` reached the cluster and gave
the heart's tet10 mesh the three-field `prestress-mbe-solid` domain. That
element moves the heart 0.12 mm from the displacement element's solution at
every iterate (0.134, 0.123 and 0.123 mm at iterates 3, 8 and 14, against
the ramp's 3.2e-2, 2.0e-6 and 1.7e-10 mm), so it measured the change of
formulation, not the equilibrium, and is why the tet10 mesh keeps FEBio's
plain domain. With these, the cylinder's
fixed-mass test converges on all 45 iterates and its mass-balance test on 42.

The cylinder's iterates 1-3 under mass balance. Two further set-ups, on the
Fig. 2 ladder (`cyl_fig2_ft`), full tangent, scratch scripts
`scratch_mb_from_fm.py` and `scratch_mb_interior.py` in
`~/repos/Prestress-l2`:

| iterate | Fig. 2 (forward start) | from the fixed-mass equilibrium | forward start, interior free node | fixed-mass start, interior free node |
|---|---|---|---|---|
| 1 | fails at t = 1.011 | hold fails | fails at 1.022 | fails at 1.011 |
| 2 | fails at 1.000 | hold fails | fails at 1.139 | fails at 1.079 |
| 3 | fails at 1.000 | hold fails | fails at 1.000 | fails at 1.094 |
| 4 | 2.040e-2 | 9.635e-3 | 9.635e-3 | 9.635e-3 |
| 7 | 7.168e-3 | 1.364e-2 | 7.168e-3 | 7.168e-3 |
| 10 | 1.8222e-3 | 1.8223e-3 | 1.8223e-3 | 1.8227e-3 |

(t = 1 is the end of the hold, 2 the end of the release.) Starting from the
fixed-mass equilibrium agrees with Fig. 2 at iterates 5, 6, 8, 9, 12, 15,
20, 30 and 45 to four digits or better, and differs at 4 and 7. Each of
those disagreements traced back to the one node the hold leaves free (FEBio
needs one free equation), which `_lone_node` took as the middle free node by
number: node 6049, on the lumen. There the follower pressure acts on it
alone among held neighbours. In the fixed-mass start at iterates 1-3 the
hold's first Newton step inverted four elements, the number around that
node, and with an interior node the same holds pass; at iterates 4 and 7
it sent the release to another equilibrium. With the free
node inside the wall (the node shared by the most elements, as
`_lone_node` now chooses, commit 3d029c8) both starts agree at iterates 4,
7 and 10. Iterate 4 of Fig. 2's cylinder column (ratio 43.8) was therefore
on the wrinkled branch of section 4; with an interior node its ratio is
20.7. The interior node does not remove that branch, it only stops seeding
it from one node: in the common-settings rerun, which uses it, iterates 10
and 14 land on the branch instead.

Iterates 1-3 still fail with every start, after at most 14% of the release.
Their fixed-mass equilibria lie 2.0-2.5e-2 mm from the image and shrink
some elements to 0.91-0.93 of their reference volume, and a mass-balance
equilibrium near them may not exist; with the cylinder 13x past the thin-wall stability bound nothing
requires one. Nothing set up differently made them converge.

What stays different, by construction: material parameters, element type
(hex8, penta6, tet10) and the boundary conditions each geometry needs. The
heart's tet10 mesh runs FEBio's plain displacement element, the others the
three-field element; with the full tangent the heart gets FEBio's own
`secant_tangent` (a numerical, unsymmetrised tangent of the full stress) and
the others the plugin's `prestress-mbe-solid` domain.
