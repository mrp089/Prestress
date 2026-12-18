# Why the cylinder behaves differently from the heart

Overnight debugging, 17-18 December 2026. Question: why do the AIM residual
and the G&R equilibration converge so differently on Latorre's cylinder than
on the heart, and can the three cases run with the same settings and inputs?

## Short answer

Three separate things were mixed together.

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

Everything except the starting configuration, as far as tested.

AIM. On Fig. 2's cylinder mesh (96x6x16), the heart's settings (FEBio
tolerances etol 1e-16, rtol 1e-15, min_residual 1e-16, max_ups 0; 10 load
steps; Anderson 5; beta_max 8; absolute residual) follow the Fig. 2 run
iterate for iterate for seven iterations and stay within a factor of two of
it after that (1.2e-5 mm at iterate 20 against about 7e-6). The cylinder's
own looser FEBio tolerances made no difference either. So the cylinder can
use the heart's and aorta's AIM settings.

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
one Newton iteration; on the heart PENDING. With these, the cylinder's
fixed-mass test converges on all 45 iterates and its mass-balance test on 42.

What stays different, by construction: material parameters, element type
(hex8, penta6, tet10) and the boundary conditions each geometry needs. The
heart's tet10 mesh runs FEBio's plain displacement element, the others the
three-field element; with the full tangent the heart gets FEBio's own
`secant_tangent` (a numerical, unsymmetrised tangent of the full stress) and
the others the plugin's `prestress-mbe-solid` domain.
