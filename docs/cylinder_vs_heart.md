# Why the cylinder behaves differently from the heart

Overnight debugging, 17-18 December 2026. Question: why do the AIM residual
and the G&R equilibration converge so differently on Latorre's cylinder than
on the heart, and can the three cases run with the same settings and inputs?

Figure numbers in this note are those of 18 December 2026. The verification
figure has since become Fig. 2, so Fig. 2 here is Fig. 3 in the manuscript,
and Figs. 3, 4 and 5 here are Figs. 4, 5 and 6.

## Short answer

Updated in the morning of 18 December after the planar-end runs (section 5);
sections 1-4 keep the night's reasoning as it was found.

1. **Most of the difference was the cylinder's free loaded end.** Tying
   every node of the loaded end to one axial displacement (FEBio linear
   constraints, `--end-load planar`, the plane-sections condition of the
   thin- and thick-wall solutions) and changing nothing else, on Fig. 2's
   mesh with the common settings:
   - the AIM reaches 2.0e-12 mm at iterate 21, against 1.7e-8 mm after 48
     with the free end. It falls 0.39 decades per iterate, against 0.11
     with the free end, 0.26 on the aorta and 0.83 on the heart, so it is
     no longer the slow one;
   - every G&R release converges under both laws, iterates 1-3 included,
     and none is wrinkled;
   - the G&R displacement over the AIM residual falls from a median of
     51 (fixed mass) and 92 (mass balance) to 5 and 7, over the iterates
     above the floors (ranges 7-156 and 16-232 before, 2-19 and 1-49
     after);
   - the stretch field no longer varies along the axis, and the recovered
     det G_e is 1.003 instead of 1.026 (Table 1: 1.000).
2. **What remains of the difference is the parameters.** The cylinder's
   G&R ratio is still about 5x the heart's (1.06-1.73). That is the AIM's
   sensitivity: one AIM step corrects X by about k_e / (k_e + k_f) of what
   it should, 0.05-0.17 on the cylinder against 0.72 on the heart and
   0.94-0.99 on the aorta, so an iterate's reference sits about 6x its
   residual from the answer, and the G&R test measures that distance
   (section 1).
3. **The cylinder's sigma_h equilibrium at the image is unstable; the
   heart's and aorta's are not.** Scaling the release's pressure by 0.99
   and 1.01 at the converged iterate moves the lumen out by 6e-4 mm and in
   by 6e-4 mm, under both laws: the radius falls as the pressure rises, as
   the thin-wall criterion (missed by 13x) predicts. The same test on the
   aorta goes the other way (lumen out by 4.7e-3 mm at 1.01p). Ramping the
   load from zero lands 0.63 mm from the image at every iterate, on the
   stable branch, while the heart's and aorta's ramps reach the image.
   Hold-and-release finds the unstable equilibrium because Newton
   converges to the nearest root whether it is stable or not. The Methods
   sentence is therefore right that the state is unstable, but the test is
   possible; on the cylinder it measures the distance to an equilibrium
   that a G&R simulation would leave.
4. **The mass-balance runs failed for a reason unrelated to either: a wrong
   tangent in the plugin.** FEBio's three-field domain takes the material's
   deviatoric tangent as a major-symmetric tensor. The mass-balance factor
   (1 - phi_e J_o/J)/phi_c0 has no potential, so its true tangent is not
   symmetric, and the plugin's `supersymm()` dropped the antisymmetric part.
   Newton then converged linearly with a zigzag (or diverged) at a rate set by
   fibre stress over matrix stiffness: harmless on the heart (0.04), fatal on
   the cylinder (4). What I reported yesterday as "a round-off stall" was this.
   Fixed mass does have a potential (W = phi sigma_h J_o ln lambda-bar), which
   is why every fixed-mass run converged quadratically.
5. **One set of settings runs all three.** AIM: Anderson 15, beta_max 2,
   10 load steps, FEBio etol 1e-16, rtol 1e-15, min_residual 1e-16,
   max_ups 0. Equilibration: hold at the forward solution, fade, release
   floor 1e-15, full tangent, the hold's free node inside the wall. With
   them the aorta reaches its floor 4 iterates sooner, and the heart stays
   within 13% of its Fig. 2 AIM and reaches the same 1e-10 mm floor; its
   16 releases all converge, with fixed mass and mass balance within 1% of
   each other and 1.06-1.73x the AIM residual. Its iterate-14 point, which
   sat above the line in Fig. 2 (2.24), is 1.73 now, both residuals at
   their floors (1.7e-10 against 1.0e-10 mm). The
   inputs differ only where the geometry needs it: material, element type
   and boundary conditions (the aorta's and heart's clamped openings, the
   cylinder's symmetry planes and, if adopted, its planar end). The one
   setting that cannot be shared is the cylinder's start, the thin-wall
   estimate: from the image its AIM fails, because its reference lies
   about half the radius away.

Adopted on 18 December: the planar end is the default of
`cylinder_model` and `mouse_dta.py`; Fig. 2 is redrawn from the three
common-settings ladders; the Methods describe the planar end, the common
AIM settings (beta in [0.05, 2], up to 15 Anderson iterates), the hold and
release, and why the cylinder's U_G&R measures the distance to an unstable
equilibrium. Figs. 3A, 4 (top) and 5 (top) now show iterate 23 of the same
planar run, where the floor criterion stops; until then they showed the older
c_e = 260 kPa cylinder, not Latorre's vessel. The derivations
(`docs/derivations/cylinder.tex`, "Results for the vessel") carry the
planar run's unloaded wall against the thin and thick solutions, and the
mesh study's planar rows. The Results and the Discussion were rewritten for Latorre's vessel the
same day. The n_r = 12 planar level finished the same day and is in the
Results' mesh orders (n_r = 3 to 12). The figure and the numbers are in section 5.

With the tangent fixed and the free end, Fig. 2's committed cylinder column
(9e2e40f) shows 42 of 45 mass-balance equilibrations converging, at 16-235x
the AIM residual (fixed mass: all 45, 7-157x); iterates 1-3 fail, and
iterate 4 sat on the wrinkled branch of section 4.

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
equilibrated state sits within 1-3x the AIM residual of the image. I concluded
from this that the size of the cylinder's G&R ratio is a property of Eq. 3
applied to a fibre-dominated wall, not of the cylinder's mesh, boundary
conditions or solver settings. Section 5 corrects the boundary-condition
part: the free loaded end accounted for about 8x of the ratio, and with the
end kept planar the ratio is about what the AIM's sensitivity predicts. The
instability itself is real (section 5, pressure test).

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

Two set-ups would remove the branch: keep the loaded end planar (every
end node with the same axial displacement, which FEBio can impose as
linear constraints, the plane-sections assumption of the thick-wall
solution) or clamp the end ring in its plane. The first was tried and does
(section 5); the second would also change the AIM's answer near the end
and was not tried.

## 5. A planar loaded end

Set-up. Every node of the loaded end (z = l) is tied in z to one leader
node by FEBio 4 `linear constraint` BCs, which FEBio imposes exactly by
elimination. Radial and circumferential motion of the end stay free, so
the end still expands; only its axial warping is removed. FEBio drops a
nodal load on an eliminated dof: the first attempt left the end unloaded,
and the AIM's first iterate shortened the cylinder from 1.0 to 0.59 mm.
The whole end force (41.866 mN) therefore acts on the leader, which through
the constraints is the same load on a planar end. A hold leaves the tied
dofs to equilibrium. The runs below used a scratch wrapper
(`scratch_planar_end.py` in `~/repos/Prestress-l2`); the same thing is now
`cylinder_model(end_load="planar")` and `mouse_dta.py --end-load planar`,
which reproduces the wrapper's 48x3x8 AIM to every printed digit
(8.760189e-5 mm at iterate 4) and its fixed-mass release (6.5856e-3 mm).
The default is still the free end.

AIM, Fig. 2's mesh (96x6x16) and the common settings, max|U_k| in mm
(`cyl_planar_deep`, 30 iterates; the aorta and heart are the
common-settings runs of section "Can the three run with the same
settings?"):

| k | cylinder, free end | cylinder, planar end | aorta | heart |
|---|---|---|---|---|
| 1 | 1.8e-3 | 1.2e-3 | 1.19 | 1.15 |
| 5 | 1.1e-4 | 2.2e-5 | 7.5e-2 | 6.1e-4 |
| 10 | 4.8e-5 | 6.0e-8 | 3.3e-3 | 3.6e-8 |
| 15 | 1.6e-5 | 2.5e-9 | 1.7e-4 | floor |
| 20 | 7.0e-6 | 2.3e-12 | 6.6e-6 | |
| 30 | 1.1e-6 | 2.0e-12 | 1.7e-8 | |
| floor | 1.7-4.5e-8 over 41-48 | 2.0e-12 from 21 | 2.2e-9 from 34 | 1.0e-10 from 14 |

From iterate 1 to 17 the planar cylinder falls 0.39 decades per iterate
(0.44 to its floor at 21), against 0.11 with the free end (1 to 48), 0.26
on the aorta (1 to 34) and 0.83 on the heart (1 to 10).
Iterate 18 rises to 1.2e-9 mm and iterate 19 falls to 5.4e-12 mm, after
which the residual stays between 2.0e-12 and 2.1e-12 mm. A second run,
with the default stopping tolerance (`cyl_planar`, stopped at iterate 17
below 1e-9 mm), matches it to four or five digits through iterate 8 and
by 6% or better after that, the kind of run-to-run drift two free-end runs
showed after iterate 30.

The recovered medians of G_e (circumferential, axial, radial, det) are
1.8735, 1.6225, 0.3300, 1.0032 against 1.8775, 1.6225, 0.3368, 1.0259 with
the free end and Table 1's 1.90, 1.62, 0.3249, 1.000. The circumferential
stretch per element, sorted by radius, is the same at all 16 axial
stations to 8e-10. With the free end it differs from the station next to
z = 0 by 1e-4 at z < l/4, 1e-3 at mid-length, 4e-3 at z = 0.75 l and 2e-2
at the end ring: the end's disturbance reaches the symmetry plane.

G&R test, the same ladder, hold at the forward solution, fade, full
tangent, interior free node. Every release of all 30 iterates converges
under both laws, iterates 1-3 included:

| iterates | fixed mass / AIM | mass balance / AIM |
|---|---|---|
| free end (`cyl_u_a15b2`), 1-48 | 7-156, median 51 | 16-232, median 92; 1-3 fail |
| planar end, 1-18 | 2.2-19, median 5.2 | 0.9-49, median 7.1 |
| planar end, 19-30 | 30-78 | 25-58 |
| heart (common settings) | 1.06-1.73 | 1.06-1.73 |
| aorta (common settings) | 1.0-1.4 | 1.0-1.4 |

From iterate 19 the AIM residual is at its floor of 2e-12 mm and every
release ends at 1.2-1.6e-10 mm, the equilibration's own floor (the heart's
is 1.7e-10), so those ratios compare two floors rather than an iterate
with its equilibrium. No release is wrinkled: the largest
non-axisymmetric part in the ladder is 3.3e-8 mm (iterate 3, fixed mass,
on 1.6e-3 mm of axisymmetric motion), and below 1e-8 mm in all but four of
the 60 releases (`output/modes_cyl_planar_deep.txt`).

The remaining ratio of about 5 is what section 1 predicts from the AIM's
sensitivity (6 for the hoop direction, 19 axially): the planar end removed
the amplification the free end added, not the cylinder's own.

Is the sigma_h state stable? Two tests, both with the planar end:

- Ramp instead of hold (`--equil-start ramp`, iterates 1, 2, 3, 4, 8, 12
  and 17). Every ramp converges, under both laws, to a state 0.63 mm from
  the image (fixed mass 0.633-0.641 mm, mass balance 0.629-0.632 mm),
  including at iterate 17, whose AIM residual is 7e-10 mm. The heart's and
  aorta's ramps reach the image.
- Pressure scaled by 0.99 and 1.01 in the hold and the release
  (`scratch_ptest.py`, iterates 8 and 17, both laws converge):

  | | lumen, p x 0.99 | lumen, p x 1.01 | outer wall, 0.99 | outer wall, 1.01 |
  |---|---|---|---|---|
  | fixed mass | +5.7e-4 mm | -5.8e-4 mm | +2.6e-4 | -2.7e-4 |
  | mass balance | +6.0e-4 mm | -6.1e-4 mm | +2.9e-4 | -3.0e-4 |

  (mean radial change against p x 1, the same at both iterates to the
  digits shown). The aorta, same test at its iterate 34
  (`scratch_ptest_any.py` in `~/repos/Prestress-stiff`), moves its lumen
  out by 4.67e-3 mm on average at 1.01p and in by 4.67e-3 mm at 0.99p,
  under both laws (lumen volume +0.88% and -0.88% of the volume the
  pressure inflates). On the cylinder the radius falls as the pressure
  rises: the image's
  sigma_h equilibrium is on the falling branch of the pressure-radius
  curve, which under a prescribed pressure is unstable. The ramp, which
  follows the rising branch from zero load, ends on the stable equilibrium
  0.63 mm away.

So the thin-wall criterion of section 2 (missed by 13x) holds in 3D.
Hold-and-release finds the unstable equilibrium because Newton converges
to the nearest root whatever its stability. That makes the test
well-defined on the cylinder, but what it measures there is the distance
to a state that a G&R simulation with every family held at sigma_h would
leave. This is a property of that model with Latorre's parameters (elastin
too soft for its fibres at lambda_theta = 1.9), not of the numerics.
Whether Latorre and Humphrey's own stability analysis, with a finite
stress-mediated gain instead of every family held at sigma_h, gives the
same answer for these parameters I have not checked.

One more equilibrium, near an early iterate. On the coarse 48x3x8 mesh the
wrapper's and the code's iterate-1 inputs differ only by round-off (1e-17
in the holding forces), yet the mass-balance releases ended 3.28e-2 and
4.47e-3 mm from the image. The first carries a non-axisymmetric part of
1.5e-2 mm rms, an n = 2 axial mode along the whole length (half-wave
l/4, symmetric about mid-length), larger than its axisymmetric part. It is
not an end effect and the planar end does not remove it. Its iterate is
far from converged (1.3e-3 mm); none of the 60 releases on Fig. 2's mesh
found such a branch.

Mesh study. The planar end was also run on the five meshes of the L2 study
(`cyl_l2p_r03` to `r12`, the study's own settings: 40 load steps,
Anderson 15, 30 iterates, no restart). Over z < l/4, which is where
`l2_convergence.py` measures, it changes the errors in the third digit:

| n_r | e_X, free | e_X, planar | e_G, free | e_G, planar | AIM, free | AIM, planar | det G_e, free | det G_e, planar |
|---|---|---|---|---|---|---|---|---|
| 3 | 0.795% | 0.800% | 4.777% | 4.778% | 2.5e-10 (45 it.) | 6.9e-11 (30) | 1.007 | 1.005 |
| 4 | 0.446% | 0.450% | 3.549% | 3.550% | 1.2e-10 (restart) | 1.9e-11 (30) | 1.026 | 1.003 |
| 6 | 0.197% | 0.200% | 2.350% | 2.350% | 2.2e-8 (45) | 1.5e-11 (30) | 1.026 | 1.003 |
| 8 | 0.110% | 0.113% | 1.758% | 1.758% | 5e-9 (55, restarts) | 9.4e-12 (30) | | 1.003 |
| 12 | 0.048% | 0.050% | 1.170% | 1.170% | 6e-7 (60, restart) | 9.7e-12 (30) | 1.018 | 1.003 |

Orders with the planar end: 2.00 and 1.03 from n_r = 3 to 4, 2.00 and
1.02 from 4 to 6, 2.00 and 1.01 from 6 to 8, 2.00 and 1.00 from 8 to 12, as before. The AIM converges further on every level,
and the recovered det G_e, which with the free end moves between 1.007 and
1.026 from mesh to mesh (1.018 at n_r = 12), stays at 1.003-1.005. The
n_r = 12 level (`cyl_l2p_r12`, job 37611248, done 18 December at 11:41)
stopped at 9.7e-12 mm after 30 iterations (lowest 6.4e-12 at 26), with no
drift between its kept iterates. Its e_X is 1.085 times that of the exact
positions sampled at the nodes, as on every planar level; with the free
end the ratio had fallen to 1.04 at n_r = 12. The manuscript's verification figure
(Fig. 2B) and Table 2 now draw these five planar levels; until then they
showed the free-end runs at n_r = 3 to 8.

Adopted (18 December): `planar` is the default end load of
`cylinder_model` and `mouse_dta.py` (`nodal` and `pressure` remain for old
runs, and `_as_model` and the unloaded model in `cylinder_axial.py` keep a
free end because they carry no axial load). `launch_cylinder.sh fig2`
reproduces the ladder below. The Methods now describe the planar end, the
hold and release for all three, and the cylinder's unstable equilibrium.

![](fig2_draft_planar.png)

Fig. 2 with the common settings, as adopted on 18 December
(`manuscript/figures/figure2.pdf`, recipe in `manuscript/README.md`):
cylinder with the planar end (`data/ladders/cylinder_planar.json`, from
`cyl_planar_deep`, all 30 iterates), aorta `aorta_common.json` (40), heart
`heart_common.json` (15). Every marker is a converged release.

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
everything else is shared. The inputs differ where the geometry needs it;
for the cylinder that should include the planar end of section 5.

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
