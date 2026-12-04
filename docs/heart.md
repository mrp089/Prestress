# Four-chamber heart: what the test case needs

The geometry is `eva.vtu` from Pfaller et al. (BMMB 2019), *The importance of
the pericardium for cardiac biomechanics*. Everything below is read off the
original BACI inputs in
`~/work/dissertation/simulations_2_remark_prestress_left_vs_right/`, so the
test case can be set up to match what the model was built for.

## Mesh

168,028 cells / 282,288 points: **167,232 ten-noded tetrahedra** plus 796
triangles that only exist to carry surface conditions (materials 6-17, shear
modulus zero, density 1e-16). Point data carries `node-fiber1` and
`node-fiber2` — the myofibre and sheet directions — and 75 `dsurf*` markers.

| material | cells | volume [mm³] | what |
|---|---|---|---|
| 1 | 59,801 | 104,231 | active myocardium (the only one with `ELAST_AnisoActiveStress_Evolution`) |
| 2 | 29,620 | 33,055 | passive myocardium |
| 3 | 16,611 | 10,919 | passive myocardium |
| 4 | 11,210 | 5,455 | passive myocardium |
| 5 | 49,990 | 59,235 | great vessels (soft isotropic neo-Hookean, `MUE 1.0`) |

## The four chambers

The `DESIGN SURFACE VOLUME MONITOR 3D` section names them, which resolves what
the `dsurf` markers in the `.vtu` mean:

| surface | marker in `eva.vtu` | nodes | chamber |
|---|---|---|---|
| E 2  | `dsurf2`  | 14,449 | **LV** |
| E 5  | `dsurf5`  | 15,795 | **RV** |
| E 44 | `dsurf44` | 8,716  | **LA** |
| E 59 | `dsurf59` | 8,778  | **RA** |

So prestressing all four chambers is possible with what is already in the file.
In the dissertation runs only the LV and RV carried pressure.

## Boundary conditions

| surface | marker | condition |
|---|---|---|
| E 19 | `dsurf19` | cut-offs, Dirichlet, all three components fixed |
| E 20 | `dsurf20` | great vessels, springs `1e3` N/mm in x, y, z |
| E 8  | `dsurf8`  | epicardium, spring `2.0` along the **reference surface normal** — the pericardium of Pfaller 2019 |

The epicardial normal spring is the part that matters: it is what the paper is
about, and leaving it out changes the prestressed state.

## Material

```
MAT 100  ELAST_IsoMooneyRivlin  C1 7.0  C2 0.04      [kPa]
MAT 102  ELAST_VolSussmanBathe  KAPPA 1e3            [kPa]
MAT 110  ELAST_IsoNeoHooke      MUE 1.0              great vessels
MAT 103  active stress — SIGMA 0.0 while prestressing
```

The passive myocardium is an isochoric Mooney-Rivlin plus a volumetric penalty,
which maps one-to-one onto FEBio's `Mooney-Rivlin` with `c1 = 7.0`,
`c2 = 0.04`, `k = 1e3`. The active stress is switched off during prestressing,
so the prestress problem is **purely elastic** — the constrained mixture
machinery is not needed, only the AIM itself.

## Loading

`VAL -0.133322` kPa (= 1 mmHg) scaled by a load curve, applied as
`orthopressure`, i.e. a follower pressure. The dissertation swept
LV/RV combinations of 10 and 0 mmHg — the directory names `pre_l10_r00`,
`pre_l00_r10`, `pre_l10_r10`, `pre_l00_r00` are exactly that study.

For a four-chamber end-diastolic prestress the natural choice is LV 10, RV 10,
LA 10, RA 5 mmHg, but the atrial values are a modelling decision rather than
something the original inputs fix.

## How this differs from the cylinder and the aorta

* **Purely elastic.** No constrained mixture, no fibre prestretch to account
  for. The AIM reduces to its original form (Rausch et al. 2017) and none of
  the effective-load machinery is needed.
* **Four pressure surfaces instead of one**, each a follower load.
* **Springs, not just Dirichlet.** FEBio has to reproduce the `1e3` xyz springs
  on the great vessels and the `2.0` reference-normal spring on the epicardium.
* **Quadratic tetrahedra** (`tet10`), with `tri6` pressure facets.

## A comparison worth making

The dissertation prestressed this model with BACI's **MULF** algorithm
(`PRESTRESS MULF`, `PRESTRESSTIME 0.8001`) — a different family from the
fixed-point iteration the AIM belongs to. Running the AIM on the same geometry
with the same loads and boundary conditions gives a direct comparison between
the two on a problem where an accepted answer already exists.

## What is built and checked

`src/prestress/heart.py` turns `eva.vtu` into an `FEModel`. Running it:

```
nodes 282288  tet10 167232                    (846,864 displacement dof)
  LV         7181 tri6 facets,  14449 nodes
  RV         7851 tri6 facets,  15795 nodes
  LA         4299 tri6 facets,   8716 nodes
  RA         4335 tri6 facets,   8778 nodes
  vessels    5766 tri6 facets,  11706 nodes
  epi       19594 tri6 facets,  39481 nodes
  base        445 tri6 facets,   1327 nodes
```

Every node carrying a `dsurfN` mask ends up in a facet of that surface, on all
seven surfaces — so the masks and the extracted boundary agree exactly.

Three checks pin the pieces that fail silently rather than loudly:

* **Node ordering.** VTK's `VTK_QUADRATIC_TETRA` and FEBio's `FETet10` number
  the ten nodes identically — corners `0-3`, then the edges `(0,1) (1,2) (2,0)
  (0,3) (1,3) (2,3)` — so the connectivity passes through unchanged. Verified
  against `FECore/FESolidElementShape.cpp`.
* **Quadrature.** FEBio's default for tet10 is the 8-point `FETet10G8`
  (`FEModelBuilder.cpp` sets `m_ntet10 = FE_TET10G8`), *not* the 4-point
  `FETet10G4` that a reader of the element list would reach for first.
* **Face orientation and closure.** The volume from the closed tri6 boundary
  (divergence theorem) and the volume from the tet10 quadrature agree to
  better than `1e-10` relative: `2.128941e+05 mm^3` both ways. No inverted
  elements — `min det(dx/dxi) = 6.04e-2` over all 1,337,856 integration
  points, which is a far better conditioned mesh than the extruded aorta wall.

`tests/test_basics.py::test_tet10_matches_febio` and
`::test_heart_surfaces_are_outward` keep all three honest.

## Writing the input

`febio.py` now emits several named surfaces, several follower pressures and
FEBio's `Robin BC` — which is exactly BACI's `ROBIN SPRING DASHPOT`:

| BACI | FEBio |
|---|---|
| spring to ground, `1e3` in xyz, `dsurf20` | `Robin BC`, `normal_stiffness = tangential_stiffness = 1e3` |
| reference-normal spring, `2.0`, `dsurf8` | `Robin BC`, `normal_stiffness = 2.0`, `tangential_stiffness = 0` |

The whole path — tet10 elements, tri6 facets, several named surfaces, follower
pressure and the Robin BC — was run end to end by FEBio 4.13 on an 8,731
element patch cut out of the apex before committing to the full model.

## The loading state, settled

This mesh is at **diastasis** -- mid diastole, after rapid filling and before
atrial contraction -- which is the reference configuration of the Pfaller
et al. (2019) simulation it comes from, not end diastole. Their Table 2 gives
the pressures that state carries, and `DIASTASIS_PRESSURE_MMHG` now uses them
verbatim:

| | left | right |
|---|---|---|
| ventricle | **8.0** | **6.0** mmHg |
| atrium | **6.0** | **4.0** mmHg |

This replaces an earlier guess of LV 10, RV 10, LA 10, RA 5, which had no
source for the atria and put the right ventricle 4 mmHg too high.

## The heart as a constrained mixture (Gebauer et al. 2023)

The heart above is purely elastic, which makes its bottom panel in
`fig_convergence` degenerate: reloading the same reference configuration
reproduces the same deformation, so the AIM residual **is** the spurious
displacement and there is nothing to equilibrate. To put the heart on the
same footing as the cylinder and the aorta it needs a mixture, and
`scripts/run_heart_equilibrated.py` gives it the myocardium of

> Gebauer, Pfaller, Braeu, Cyron & Wall, *A homogenized constrained mixture
> model of cardiac growth and remodeling: analyzing mechanobiological
> stability and reversal*, Biomech Model Mechanobiol **22**:1983-2002 (2023).

### Their Table 1, transcribed

`prestress.params.GEBAUER23` carries it verbatim. The one trap is that
Gebauer et al. write the mixture energy **per unit mass** (their Eq. 4,
`Psi = sum_i rho0^i W^i`), so every stiffness in their table is in J/kg and
is not a stress until multiplied by a reference density. Getting that step
wrong rescales every fibre stress by a factor of ~1000 and still runs, so
`test_gebauer23_parameters` pins the conversion against hand-worked values.

| constituent | xi | a [J/kg] | b | lam_h | families | rho_0^i [kg/m^3] | sigma_h [kPa] |
|---|---|---|---|---|---|---|---|
| myocytes | 0.6 | 7.6 | 11.4 | 1.1 | 1 | 630.0 | 4.023 |
| collagen | 0.1 | 568 | 11.2 | 1.062 | 4 | 26.25 each | 5.163 each |
| elastin | 0.3 | 72 | - | - | 1 | 315.0 | - (isotropic) |

with `rho_0 = 1050 kg/m^3` and `kappa = 150 kPa`. Elastin is the only
constituent FEBio sees as a material: `c1 = rho_0^e a^e = 22.68 kPa`,
`c2 = 0`, `k = 150 kPa`. The myocyte and four collagen families enter as
nodal forces, exactly as on the aorta, so the solver still sees nothing but
an isotropic solid, follower pressures and nodal loads. Total fibre stress
is 24.68 kPa.

The four collagen families lie in the plane of the cardiomyocytes at 0, 90
and +/-45 degrees to the fibre direction (their Fig. 4), built from the
mesh's own `fiber1` and `fiber2`. About 1 % of nodes -- in the great vessels,
where no myocardial architecture is defined -- carry a sheet direction
*parallel* to the fibre direction, which makes Gram-Schmidt singular;
`cmm_fiber_families` falls back to an arbitrary perpendicular there, which is
harmless because those nodes carry no myocardium.

### Two deliberate departures

Their parameters were calibrated on a **systolic prolate-spheroid left
ventricle** at 120 mmHg; they are used here on an **end-diastolic
four-chamber** mesh. So:

* the **active muscle tone** of their Eq. (8) is off, as it is in Pfaller
  et al. (2019) during prestressing. At `lam_h = 1.1` it would add 26.73 kPa
  along the fibre -- more than the entire passive mixture -- so this is not a
  detail. `--active` turns it on.
* the **loading** is diastatic (LV 8, RV 6, LA 6, RA 4 mmHg), not 120 mmHg.

This is therefore their constitutive model on our geometry and loading, not a
reproduction of their simulation, and the numbers should not be read as such.

### How far off are their values here, and what would fix it

`scripts/diastolic_sigma_h.py`. Measured on `eva.vtu`: the LV cavity is
125.5 mL, an equivalent sphere radius of 31.1 mm, and the median wall
thickness from endocardium to the nearest epicardial node is 6.2 mm. At the
diastatic LV pressure of 8 mmHg (1.067 kPa) a thin shell of that shape needs

| | wall stress |
|---|---|
| spherical | 2.68 kPa |
| cylindrical | 5.35 kPa |
| **prescribed fibre stress** | **24.68 kPa** |

so the prescribed homeostatic stress is **4.6 to 9.2 times** what equilibrium
at this state requires -- and that is with the active tone off, which would
add another 26.73 kPa. The fibres cannot carry more than the wall needs
without leaving elastin in compression, and that is what the equilibration
floor of 5.4e-1 mm is measuring.

The natural lever is the deposition stretch, since sigma_h depends on it
through `(lam^2 - 1) exp(b (lam^2 - 1)^2)` and so very steeply. For the
fibres to carry half the cylindrical estimate every sigma_h has to come down
by a factor of 9.2, which means

| | Gebauer | needed here |
|---|---|---|
| myocyte lam_h | 1.1000 | **1.0212** |
| collagen lam_h | 1.0620 | **1.0091** |

and those are not credible deposition stretches -- Bellini et al. (2014), the
source the manuscript cites for 1.1, give a collagen deposition stretch of
1.25. Dividing the stiffnesses `a` or the mass fractions `xi` by 9.2 instead
is worse: it changes the tissue rather than the state it is homeostatic in.

So there is no Gebauer parameter that can be retuned to make this mixture
homeostatic at diastasis while staying physiological. That is the honest
conclusion, and it is not a criticism of their values: a mixture is
homeostatic **at one loading state**, theirs is a systolic left ventricle at
120 mmHg with active tone on, and we are asking it about a diastatic
four-chamber heart at 8 mmHg. The floor measures exactly that distance.

Three ways forward, none of them free:

1. **Load at systole with the active tone on** (`--active`, 120 mmHg). Their
   values then sit within about 2x of the Laplace estimate instead of 4-9x.
   The geometry is still diastatic, so it is their constitutive state on the
   wrong shape, but it is much the closest of the three.
2. **Calibrate sigma_h to the image**: treat the scale factor as unknown and
   choose the one that minimises the equilibration floor. Principled, and it
   turns the floor into a measurement rather than an error -- but the result
   is no longer Gebauer's mixture.
3. **Keep it and report the gap**, which is what this document does.

### A myocardium homeostatic at diastasis

`params.MYOCARDIUM_DIASTASIS`, selected with `--homeostasis diastasis`,
which is now the default. It keeps Gebauer's Fung constants `a` and `b` --
there is still no cardiac alternative for those -- and changes only what the
literature does constrain for a myocardium at this state:

| | Gebauer (arterial) | here | why |
|---|---|---|---|
| myocyte xi | 0.60 | **0.70** | myocytes are ~70 % of normal ventricular myocardium by volume |
| collagen xi | 0.10 | **0.03** | collagen volume fraction in a normal human LV is under 3 % |
| myocyte lam_h | 1.10 | **1.05** | slack sarcomere length is 1.9-2.0 um and passive force appears only past ~2.15 um, so at diastasis the myocyte sits just above slack |
| collagen lam_h | 1.062 | **1.01** | myocardial collagen is crimped and limits *end* diastolic filling; at diastasis it is barely engaged |
| **total fibre sigma_h** | **24.68 kPa** | **2.16 kPa** | |

| check | value |
|---|---|
| reported normal human end-diastolic myofiber stress | 2.21 +/- 0.58 kPa |
| Laplace for this geometry at 8 mmHg | 2.68 (spherical) - 5.35 (cylindrical) kPa |
| **this set** | **2.16 kPa**, myocyte 66 %, collagen 34 % |

The myocyte carrying two thirds is the right ordering for diastasis, where
titin dominates and collagen is still crimped; Gebauer's set has it the other
way round, with collagen at five sixths, which is an artery.

**What this is and is not.** It is an estimate assembled from physiology and
reported stresses, not a calibration: `a` and `b` are still arterial, and no
one has fitted a constrained mixture to myocardium. Three of the four changes
rest on histology and sarcomere mechanics rather than on any mixture model,
which is the best available footing but is not the same as a fit. The honest
claim is that it is the right order of magnitude for the state we load,
where Gebauer's is out by 4.6-9.2x.

### Their own ladder, for comparison

Section 3.1 of Gebauer et al. runs exactly the experiment this repository
runs: prestress to a threshold, then switch on G&R and see where it settles.

| eps_pre [mm] | their iterations | deviation from homeostasis | after G&R [mm] | ratio |
|---|---|---|---|---|
| 0.1 | 136 | 2 % | 0.4 | 4.0 |
| 0.01 | 393 | 0.4 % | 0.03 | 3.0 |
| 0.001 | 745 | 0.04 % | 0.003 | 3.0 |

Two things stand out, and both are worth the manuscript's attention.

**Their ratio is constant at 3-4x over three decades** -- "around half an
order of magnitude", as they put it -- with no floor, while the ladders here
reach a floor and stop improving. That was the open question the heart ladder
was built to settle, since it runs *their* material through *our* operator.

**Their prestressing takes 136 to 745 iterations where the AIM takes 3 to 8.**
That is not a small constant factor, and it is the clearest argument for the
AIM in the paper.

### What the heart ladder measured

`output/heart_equil/summary.json`, six thresholds, equilibration converged to
`move < 1e-6 mm` in 17 iterations every time (cap 40, no truncation warning):

| threshold [mm] | AIM iterations | AIM residual [mm] | equilibrated max [mm] | ratio |
|---|---|---|---|---|
| 3e-1 | 3 | 2.755e-1 | 4.442e-1 | 1.6 |
| 1e-1 | 5 | 3.203e-2 | 5.336e-1 | 16.7 |
| 3e-2 | 6 | 9.731e-3 | 5.286e-1 | 54.3 |
| 1e-2 | 6 | 9.731e-3 | 5.286e-1 | 54.3 |
| 3e-3 | 7 | 2.695e-3 | 5.317e-1 | 197 |
| 1e-3 | 8 | 5.072e-4 | 5.329e-1 | 1051 |

(The 3e-2 and 1e-2 rows are identical because the residual sequence crosses
both thresholds at the same iteration -- five distinct configurations, not
six.)

The AIM residual falls by 543x. The spurious displacement does not move: it
sits at 5.3e-1 mm throughout. The growing ratio is the same artefact flagged in
`docs/aorta.md` -- a constant numerator over a shrinking denominator -- and
must not be read as amplification.

The heart is the strongest version of the result because it is **already on
its floor at the loosest stop sampled here**. Stopping at 3e-1 mm and
stopping at 1e-3 mm give the same answer to within 20 %, for 3 iterations
instead of 8.

### The same ladder on the shared material

`output/heart_deep/summary.json`. Rerun against `prestress_mbe` -- the one
material all three geometries now use -- with every AIM iterate equilibrated
rather than only the ones a threshold lands on, and the AIM carried to 40
iterations so the plateau is demonstrated rather than assumed. Displacements
are the myocardial measure, since the great vessels carry no prescribed
fibre stress and a whole-mesh max would be reporting a region the
prestressing never addressed.

| AIM iteration | AIM residual [mm] | equilibrated [mm] | after G&R [mm] | ratio |
|---|---|---|---|---|
| 1 | 1.356e+00 | 1.356e+00 | 1.355e+00 | 1.0 |
| 2 | 7.146e-01 | 6.984e-01 | 6.973e-01 | 1.0 |
| 3 | 1.363e-02 | 4.157e-02 | 4.159e-02 | 3.0 |
| 4 | 2.036e-03 | 3.146e-02 | 3.146e-02 | 15.5 |
| 5 | 2.379e-04 | 3.213e-02 | 3.213e-02 | 135 |
| 8 | 1.814e-07 | 3.202e-02 | 3.202e-02 | 1.77e5 |
| 40 | 9.000e-11 | 3.202e-02 | 3.202e-02 | 3.56e8 |

Two things change against the table above, and one does not.

**The floor is 17x lower: 3.202e-2 mm, not 5.33e-1 mm.** That is a property
of the material, not of the AIM -- the AIM iterates are the same ones. It
also moves the heart from a decade and a half above the aorta to a factor of
2.5 above it.

**The heart does have a regime where tightening pays**, which the six-rung
ladder above could not see because its loosest stop was already iterate 3.
Sampling every iterate shows the knee: iterates 1 and 2 sit on the identity
line, iterate 3 is 3x above it, and from iterate 4 on the curve is flat.
Three iterations buy everything there is to buy, which is still the claim --
but "no regime at all" was an artefact of where the old ladder started.

**The plateau is unchanged in kind.** From iterate 4 to iterate 40 the AIM
residual falls by seven more decades and the spurious displacement does not
move at all. The growing ratio is the same artefact flagged in
`docs/aorta.md` -- a constant numerator over a shrinking denominator -- and
must not be read as amplification.

### So the floor is the fixed-mass approximation, not the AIM

With the material difference removed, only the operator is left -- and the
repository had already measured that, on the cylinder, in `docs/growth.md`:

| equilibration operator | mass | behaviour |
|---|---|---|
| `embedded` (exact mixture, full transient) | evolves | tracks the AIM residual one for one, ratio ~3, **no floor** |
| fibre nodal forces (the black box used here) | **fixed** | floors at 1.995e-6 mm |
| effective pressure (Eq. 9) | **fixed** | floors at 2.403e-3 mm |

Gebauer et al. integrate the full G&R evolution, so their mixture can change
mass until it *is* homeostatic near the image; their ratio of 3-4x with no
floor is the `embedded` row, and the cylinder's exact-mixture ratio of ~3
reproduces it. `equilibrated_forces_residual` instead prescribes sigma_h and
holds mass fixed, and then asks where the wall comes to rest. If the
prescribed homeostatic state is not consistent with the imaged geometry under
the given loads and boundary conditions, no amount of AIM convergence can
close that gap, because the AIM is not what is wrong.

That reading also predicts the ordering of the three floors, and it holds:

| case | floor [mm] | how much freedom the prescribed state has |
|---|---|---|
| cylinder | 8.99e-5 | analytic, sigma_h constructed consistent with the geometry |
| aorta | 1.30e-2 | patient-specific geometry, one uniform sigma_h per family |
| heart | 3.20e-2 | four chambers, springs, five families, parameters calibrated on a *systolic LV* and used at *end diastole* |

(Floors measured with the `prestress_mbe` material, which is what
`fig_convergence` now draws. The forces-route numbers this section was
originally written against -- 1.99e-6, 2.52e-2, 5.33e-1 -- are kept below
where the mechanism is analysed, because that analysis has not been redone.
The ordering survives the change of material; the *spread* does not. The
aorta and the heart are now a factor of 2.5 apart rather than a decade and a
half, so "it grows as the model is asked to do more" is supported by the
ordering alone and no longer by the magnitudes.)

So the floor is not an error bar on the AIM. It measures how far the
prescribed homeostatic state is from the imaged one -- a statement about the
model, which is why it grows as the model is asked to do more.

Those three floors are what `fig_convergence` now shows in a single shared
frame. Getting them into one frame meant rerunning the cylinder: its ladder
was hardcoded `1e-1 ... 1e-11` and spanned 9.7 decades against the other
two's 2.5, which is a choice of threshold list and not a property of the
method. It now runs `1e-1 ... 1e-7`, overlapping the aorta and heart in
absolute mm and still reaching its own plateau at 1.99e-6 mm. The cylinder
drops 1-2 decades per AIM iteration, so most rungs of a 3-1 ladder land on a
configuration already taken and are skipped: 13 thresholds give 8 stops.

The caveat that used to sit here -- that the cylinder was equilibrated with
the embedded CMM material while the aorta and heart used the nodal-force
fixed point, so the three were not like-for-like -- no longer applies. All
three go through the one `prestress_mbe` material (`prestress.growth.
mbe_residual`), so the floors differ because the geometries do.

**What would test this, run.** The prediction was that letting mass adapt in
the equilibration step would collapse the floor towards the `embedded`
behaviour. It does not. Each stop is now solved twice, once at fixed fibre
mass and once with mass free to follow the volume change, and the two land
on top of each other:

| case | grown / equilibrated, over the whole ladder | at the floor |
|---|---|---|
| cylinder | 0.9999 - 1.1432 | 1.0000 |
| aorta, 97 mmHg | 0.9867 - 1.0070 | 1.0000 |
| aorta, 130 mmHg | 0.9692 - 1.0169 | 1.0000 |
| heart | 0.9984 - 1.0007 | 1.0001 |

The reason is structural rather than numerical. Elastin does not turn over,
so the two mass laws differ only through `J_o/J` and are identical at
`J = J_o`; a nearly incompressible wall holds `J` close to `J_o` whatever the
prestress error, so freeing the mass has almost nothing to act on. The
largest excursion in the table, the cylinder's 1.14, sits at the *loose* end
of its ladder where the prestress is poor, not at the floor.

So fixed mass is not what sets the floor, and the explanation above is now
one measurement short of where it was: the operator difference between
`embedded` and the prescribed-sigma_h routes is real on the cylinder
(`docs/growth.md`), but mass adaptation is not the part of it that matters.
This is also the result that makes the prestressing claim worth stating --
a G&R simulation started from an AIM iterate does not grow away from the
image, it rests where the equilibrated mixture rests.

### What sets the floor, measured

> Measured on the **nodal-force route**, against its floors of 2.52e-2 mm
> (aorta) and 5.33e-1 mm (heart). Those are not the floors
> `fig_convergence` now plots. The *region split* below has since been
> re-measured on `prestress_mbe` and holds -- see the table at the end of
> this section -- but the fibre-rotation correlations have not been redone,
> so treat those magnitudes as belonging to the older measurement.

`scripts/diagnose_floor.py`. The mechanism is the same in both cases and is
not a mystery: the AIM integrates its fibre forces **once**, on the imaged
geometry, with the fibre directions as given. The equilibrated solve
**convects** those directions with F and re-integrates. At the AIM's fixed
point the two configurations coincide, so the only thing left between the two
force fields is the rotation of the fibres between the stress-free reference
and the image.

| | aorta | heart |
|---|---|---|
| floor | 2.52e-2 mm | 5.33e-1 mm |
| floor / model diagonal | 1.02e-4 | 2.42e-3 |
| fibre rotation X -> image, median | 3.02 deg | 4.32 deg |
| \|F-I\| principal, median | 0.0266 | 0.0617 |
| \|f_follower - f_dead\| / max\|f_dead\|, median | 2.45e-3 | 1.02e-2 |
| resultant of that difference | 1.3e-11 mN | 4.9e-12 mN |

The force difference is **self-equilibrated** to roundoff. It is an internal
redistribution, not a net load, which is why the floor is bounded and does not
grow with iteration.

**On the aorta this mechanism dominates.** The equilibrated displacement
correlates with the local fibre rotation at +0.61 in log-log, and the elements
in the top decile of rotation move 4.4x those in the bottom half.

**On the heart it does not.** The correlation is +0.33 and the contrast only
2.7x, and splitting the floor by material says why:

| region | elements | median \|u\| | max \|u\| |
|---|---|---|---|
| active myocardium | 59,801 | 5.81e-2 | 4.36e-1 |
| passive myocardium 2-4 | 57,441 | 3.8e-3 to 4.9e-2 | 5.38e-1 |
| **great vessels (no fibres at all)** | 49,990 | **4.65e-2** | **5.36e-1** |

The great vessels carry no myocardium and so no prescribed fibre stress
whatever, and they still move 0.96x as much as the fibred myocardium, with a
maximum that is essentially the whole model's floor. So on the heart the floor
is a **global structural response** -- the soft, spring-supported great vessels
take up a redistribution that originates elsewhere -- rather than the local
fibre effect it is on the aorta. The magnitude follows from the perturbation
being 4.2x larger *and* landing on a far more compliant structure (great
vessels at `MUE 1.0` kPa, held by springs, against a clamped aortic wall).

This is consistent with the cylinder, measured independently and by a different
code path: `docs/corrections.md` §5 attributes **2.0e-6 mm** of its error budget
to the "fibre-direction reference configuration", against a measured cylinder
floor of **1.99e-6 mm**. Same mechanism, three-digit agreement, and small there
because an axisymmetric inflation barely rotates the fibres.

A caveat on what this does and does not show: a self-equilibrated perturbation
anywhere displaces a compliant structure everywhere, so the weak spatial
correlation on the heart does not by itself rule the convection mechanism out
there -- it shows the response is global. Isolating the heart's budget the way
`docs/corrections.md` §5 isolates the cylinder's has not been done.

**The region split re-measured on the shared material.** `prestress_mbe`,
AIM iterate 40, from `output/heart_deep/equilibrated_it40.vtk`:

| region | elements | median \|u\| [mm] | max \|u\| [mm] |
|---|---|---|---|
| active myocardium (1) | 59,801 | 3.28e-3 | 2.59e-2 |
| passive myocardium (2-4) | 57,441 | 5.2e-5 to 1.3e-3 | 3.20e-2 |
| **great vessels (no fibres at all)** | 49,990 | **2.04e-3** | **3.19e-2** |

Every magnitude is down by a factor of about 17, and the *shape* is
unchanged: the great vessels carry no prescribed fibre stress whatever and
still reach 3.19e-2 mm against the myocardium's 3.20e-2 mm. So the reading
above survives the change of material -- on the heart the floor is a global
structural response taken up by the soft, spring-supported great vessels,
not the local fibre effect it is on the aorta. What changed is only how big
that response is.

### The volumetric mismatch: it is matching that matters, not which

`scripts/predict_floor.py` predicted the cylinder floor as `|K^-1 df|`, the
response to the fibre-force difference alone. The response was exactly linear
in `df` -- `max|u|/alpha` constant to 0.00 % over a 16x range -- but the
magnitude came out 33x too small: 2.73e-6 mm predicted against 8.99e-5 mm
measured. A prediction that gets the mechanism right and the size wrong by
that much is reporting a second mechanism, and it was this: the AIM's forward
solve and the equilibration were enforcing incompressibility differently.
`write_elastin_feb` defaults to `laugon=True`, `write_mbe_feb` to
`laugon=False`, and **`scripts/run_thresholds.py` passed `laugon` to the
equilibration but not to `make_solver`** -- so the cylinder AIM used an
augmented Lagrangian while the state it was measured against used only the
bulk penalty. The two solves differ by O(sigma/K) in `J`, and that difference
has nothing to do with prestress.

Five cylinder ladders, 18 iterates each, `nodal` route:

| AIM solve | equilibration | floor [mm] |
|---|---|---|
| augmented Lagrangian | **bulk penalty** | 8.990e-5 |
| augmented Lagrangian | augmented Lagrangian | 2.822e-6 |
| bulk penalty | bulk penalty | 2.751e-6 |
| AIM-E, augmented Lagrangian | augmented Lagrangian | none (4.59e-11) |
| AIM-E, bulk penalty | bulk penalty | none (7.20e-12) |

Two things follow. First, **the choice does not matter; the match does.** The
two matched elastin rows agree to 2.6 %, and both agree with `predict_floor.py`
to 3 %, so once the volumetric treatment is common to both solves the floor is
the fibre-convection gap and nothing else. Second, the AIM-E result does not
depend on the augmented Lagrangian either: iterating the AIM on the mixture
removes the floor under the bulk penalty just as well, tracking the AIM
residual at ratio 1.00 to 7.2e-12 mm. That matters practically -- the
augmented Lagrangian costs 30+ augmentations per time step on the `prestress_mbe`
material, which is not affordable on the aorta or the heart.

**This was a cylinder-only defect.** `run_aorta_equilibrated.py` and
`run_heart_equilibrated.py` build one `feb_kw` dict and hand it to both the AIM
solver and `mbe_residual`, so those two always had `laugon=False` on both sides.
Their floors -- 1.296e-2 mm (aorta 97), 1.641e-2 mm (aorta 130), 3.202e-2 mm
(heart) -- were measured matched and stand unchanged. Only the cylinder's
8.99e-5 mm was inflated, by 33x.

### Cost: the two forward models are the same price

The AIM-E variant replaces the elastin black box with a full `prestress_mbe`
solve, which sounds expensive. Measured on one node (`a1132u09n01`, 8 cores,
`OMP_NUM_THREADS=8`), one AIM iterate each, bulk penalty throughout:

| | aorta elastin | aorta mixture | heart elastin | heart mixture |
|---|---|---|---|---|
| equations | 110,745 | 110,745 | 842,883 | 842,883 |
| time steps | 11 | 11 | 10 | 10 |
| equilibrium (Newton) iterations | 147 | 151 | 31 | 30 |
| stiffness reformations | 22 | 23 | 10 | 10 |
| calls to linear solver | 147 | 151 | 31 | 30 |
| time in linear solver | 0:17 | 0:17 | 3:50 | 3:36 |
| **elapsed** | **0:29** | **0:36** | **4:19** | **4:18** |

On the heart the two are indistinguishable; on the aorta the mixture costs
24 % more, from assembly rather than from the solve -- the linear solver time
is identical and the Newton count differs by four. The plugin does more work
per integration point, but that is a small share wherever the factorization
dominates, which on the heart is 89 % of the run.

**Do not compare timings across jobs.** The same heart elastin solve took
13:22 in the `heart_deep` production run and 4:19 here, a 3.1x spread on
identical input, and the production cadence was erratic (9:43 to 17:01 per
iterate) where a clean node is metronomic. Every cross-run ratio quoted from
Slurm elapsed times is measuring which node the job landed on. The per-iterate
figures that matter -- 9.4 min for the elastin AIM against 5.7 min for AIM-E
on the heart -- are node variance, not a property of either model.

A real difference the table does show: the aorta needs about 13.6 Newton
iterations per time step against the heart's 3.1, despite being 7.6x smaller.
The heart is dominated by the direct factorization, the aorta by Newton.

### AIM-E on all three geometries: the floor is gone

Iterating the AIM on the mixture itself -- `make_mbe_solver`, the same
`prestress_mbe` material with `growth=1` that the equilibration uses, with
`J_ref` and `lam_o` rebuilt from `F_o` each iteration -- makes the AIM's fixed
point an equilibrium *as a mixture*. There is then no operator gap left for
the equilibrated residual to floor out on, and there isn't one:

| case | black box floor [mm] | AIM-E, last iterate | ratio equil/AIM, AIM-E |
|---|---|---|---|
| cylinder | 2.751e-6 | 7.199e-12 | 1.00 |
| aorta 97 mmHg | 1.296e-2 | 2.240e-9 | 1.07 |
| aorta 130 mmHg | 1.641e-2 | 1.917e-7 | 1.01 |
| heart | 3.202e-2 | 1.225e-10 | 1.22 |

The ratio column is the claim. Across every iterate of every geometry the
equilibrated displacement stays within 1.0-1.44x of the AIM residual, where
the black box ends at a ratio of 1.2e7 on the aorta and 3.6e8 on the heart --
it converges beautifully in its own norm while the state it returns still
moves by 1.3e-2 mm under equilibrated G&R. AIM-E stops only where the AIM
itself reaches solver precision, which on the heart is 1.0e-10 mm from
iterate 12 on.

So the plateau is not a property of the algorithm, and not an error bar on the
AIM. It is the distance between the operator the AIM inverts and the operator
that defines equilibrium, and it closes to nothing when they are the same
operator. The price is that the forward solve is no longer a black box: it
needs the fibre architecture and the two per-integration-point maps that
depend on the current iterate. It is not a price in run time -- see the
benchmark above, where the two models cost the same.

### The mass-balance floor is the same mistake, one level down

Under AIM-E the fixed-mass curve rides the identity line, but the
mass-balance curve (`grown`, open squares in `fig_aim_e`) still flattens --
7.2e-9 mm on the cylinder, 2e-7 mm on the heart. That looks like a leftover
model gap. It is not.

The plugin's two mass factors are

    fixed mass    chi = J_o / J
    mass balance  chi = (1 - phi_e J_o/J) / phi_c0 ,   phi_e + phi_c0 = 1

and `MaterialInit` refuses to grow a mixture that is not space-filling, so
the constraint always holds. At `J = J_o` the second is
`(1 - phi_e)/phi_c0 = 1`: both are exactly 1. And `J_o = det F_o` is cached
from the reference-to-image map, so at AIM-E's fixed point -- where the solve
lands on the image -- `F = F_o` and `J = J_o` **pointwise**. The two mixtures
then carry identical Cauchy stress. The image is an exact equilibrium of
both, and there is no gap to remove.

What floors it is the solver. `write_mbe_feb` runs at `etol` 1e-8, `rtol`
1e-6, `min_residual` 1e-10 with BFGS, where `write_elastin_feb` runs at 1e-16
with full Newton. Re-solving AIM-E's fixed point with a tight full-Newton
solver moves it by 9e-8 mm, and moves the fixed-mass and mass-balance answers
to within 0.1 % of each other (8.9626e-8 against 8.9514e-8) -- one operator,
one fixed point, measured properly.

Tightening the solver *throughout* -- the AIM's forward solve and both
equilibrations -- removes it completely. Cylinder, `etol = rtol =
min_residual = 1e-16`, `max_ups = 0`:

| AIM iterate | AIM residual | equilibrated | grown (mass balance) |
|---|---|---|---|
| 6 | 2.2511e-06 | 3.1414e-06 | 2.9040e-06 |
| 10 | 2.1800e-09 | 2.1838e-09 | 2.2758e-09 |
| 14 | 7.1427e-12 | 7.1948e-12 | 7.2313e-12 |

Both curves now track the AIM residual, and the mass-balance one agrees with
the fixed-mass one to 0.5 % at the bottom. The 9e-8 was not an accuracy
limit; it was buyable in full.

**The general statement.** Every floor in this document is one thing: a
difference between the operator the AIM inverts and the operator it is
measured against. Three instances, three scales --

| mismatch | cylinder floor |
|---|---|
| constitutive (elastin black box vs mixture) | 2.75e-6 mm |
| incompressibility (augmented Lagrangian vs bulk penalty) | 8.99e-5 mm |
| solver tolerance (BFGS 1e-8 vs Newton 1e-16) | 7.2e-9 mm |

-- and each closes to nothing when the two operators are made the same.
AIM-E removes the first by construction; matching the incompressibility
treatment across both solves removes the second; matching tolerances removes
the third. None of them is a property of the AIM.

(The second row is historical. The augmented Lagrangian has since been
removed outright -- FEBio 4.13 rejects `<laugon>` inside the `SolidDomain`
that carries `prestress_mbe`, and only says so several hundred MB into
reading the heart's 641 MB file -- so incompressibility is the bulk penalty
in both solves everywhere, and the mismatch cannot arise. See
`docs/corrections.md`.)

**This is no longer where the figures stand.** The production AIM-E ladders
were rerun at the matched tolerance -- `etol 1e-16`, `rtol 1e-15`,
`min_residual 1e-16`, full Newton (`scripts/launch_tight.sh`; `rtol` is the
one of the four that has to clear double precision's relative residual floor
of about 6e-16 of R0, so it moves one decade). The `grown` curve in
`fig_aim_e` now carries no solver mismatch on any of the three geometries:

| | AIM residual | fixed mass | mass balance | balance / AIM |
|---|---|---|---|---|
| cylinder, loose | 7.1427e-12 | 7.1993e-12 | 7.2354e-09 | 1013 |
| cylinder, matched | 7.1427e-12 | 7.2124e-12 | 7.2124e-12 | 1.01 |
| aorta, loose | 1.5419e-09 | 2.0765e-09 | 6.4977e-09 | 4.21 |
| aorta, matched | 2.5938e-09 | 2.9530e-09 | 2.9905e-09 | 1.15 |
| heart, loose | 1.0000e-10 | 1.2248e-10 | 2.2247e-07 | 2225 |
| heart, matched | 1.0000e-10 | 1.1843e-10 | 2.0248e-10 | 2.02 |

Mass balance is the law a G&R simulation run after the prestressing obeys --
elastin does not turn over, so it keeps `phi_e J_o/J` and the turning-over
families take the rest -- which is why it is the curve the figures carry and
why it had to be measured at a tolerance that can resolve it. The two laws
share a fixed point exactly, so the whole of the old gap was measurement.

### The cylinder's tolerances, matched

`run_thresholds.py` called `make_solver` with no tolerances at all, so the
elastin AIM ran at `write_elastin_feb`'s 1e-16 full Newton while the
equilibration ran at `write_mbe_feb`'s 1e-8 BFGS -- the third operator
mismatch in the same line that carried the first two. The driver now builds
one `feb_kw` and hands it to the AIM, the equilibration and the grown solve
alike, defaulting to the values `run_aorta_equilibrated.py` and
`run_heart_equilibrated.py` already use, so all three geometries are measured
the same way.

Cylinder black-box floor, 18 iterates, `nodal`:

| AIM solve | equilibration | floor [mm] | grown [mm] |
|---|---|---|---|
| 1e-16 Newton | 1e-8 BFGS (as run) | 2.7510e-6 | 2.7564e-6 |
| 1e-8 BFGS | 1e-8 BFGS | 2.8140e-6 | 2.8191e-6 |
| 1e-16 Newton | 1e-16 Newton | 2.8232e-6 | 2.8231e-6 |
| augmented Lagrangian, matched | " | 2.822e-6 | -- |

The mismatch was worth **2.6 %**. What matters more is where the matched rows
land: 2.814e-6, 2.823e-6 and 2.822e-6, agreeing to 0.3 % across both
incompressibility treatments and both tolerance settings, and all within 3 %
of `predict_floor.py`'s 2.73e-6. **The cylinder black-box floor is
2.82e-6 mm**, and it does not depend on any numerical setting once the two
solves agree. In the tight row the fixed-mass and mass-balance floors agree
to four digits, which is the same statement one level down.

So matching matters and tightening does not. That is the argument for leaving
the aorta and the heart alone: they build one `feb_kw` for both solves and
have always been matched, their floors sit 2 to 5 decades above any solver
effect, and a tight rerun cannot reuse the AIM phase -- tightening only the
measurement *creates* the mismatch, which is what the 9e-8 result was.

One caveat belongs in the paper rather than in a rerun. Because those two
drivers run their AIM at the loose tolerances as well, their deep residuals
(1.09e-9 on the aorta, 9.0e-11 on the heart) are self-consistency with the
forward model as implemented, not absolute accuracy. That is the right
quantity -- the prestress is for use with that same model -- but it should be
said rather than left to read as 1e-10 mm of absolute error.
