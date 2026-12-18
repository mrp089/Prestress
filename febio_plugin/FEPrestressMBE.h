//=============================================================================
// FEBio plugin: mechanobiologically equilibrated constrained mixture (MBE).
//
// One material for all three geometries of the manuscript -- the idealised
// cylinder, the patient-specific aorta and the four-chamber heart.  They
// differ only in parameters and in how many fibre families they carry.
//
// After Latorre & Humphrey (2018); the Yale implementation
// (yale-humphrey-lab/FEMBE_Plugin) is hard-wired to an idealised cylinder,
// computes its fibre basis analytically from the nodal coordinates and fixes
// every material constant in the source.  Here the basis, the deposition
// stretches and the reference state all arrive as per-integration-point maps,
// so the same material runs on an arbitrary mesh.
//
// WHAT THIS IS FOR
// ----------------
// The AIM produces a stress-free elastin configuration X_k.  The claim it
// makes is that loading X_k by the in vivo pressure lands on the imaged
// geometry x with every fibre family at its deposition stretch, hence at its
// homeostatic stress sigma_h.  Three runs of this material test that claim,
// each a single monotone pressure ramp:
//
//   growth = 0            Every family is carried constitutively, a Fung
//                         fibre at its elastic stretch, so a prestress that
//                         is off shows up as a fibre stress that is not
//                         sigma_h.  This is the embedded constrained
//                         mixture, and where it rests is the equilibrated
//                         state.
//
//   growth = 1            Every family is at its deposition stretch by
//   mass_balance = 0      definition and carries sigma_h along its current
//                         direction.  Mass is held fixed, which is the
//                         mechanobiologically equilibrated state the ladder
//                         has always reported.
//
//   growth = 1            The same, with mass free to follow the volume
//   mass_balance = 1      change.  This is where a G&R simulation started
//                         from X_k comes to rest, so the distance between it
//                         and the run above is how much that iterate grows.
//
// The finite element model is built on X_k, so F is measured from the AIM
// iterate and no prestretch tensor has to be passed in.  What does have to be
// passed in is where the *homeostatic* state sits relative to X_k:
//
//     J_ref    = det(F_o)        F_o = dx_imaged / dX_k
//     lam_o[f] = |F_o M_f|       referential stretch of family f at x_imaged
//
// so that the elastic fibre stretch is lam_e = G_f |F M_f| / lam_o[f], which
// is exactly G_f when the solve sits on the imaged geometry.
//
// MASS BALANCE
// ------------
// Elastin does not turn over, so its mass per unit reference volume is fixed.
// The turning-over families take up whatever volume change the elastin does
// not, which keeps the constituents space-filling without a production gain,
// a decay rate or a horizon:
//
//     phi_e^cur = phi_e0 J_o/J,   phi_c^cur = 1 - phi_e0 J_o/J
//
// At J = J_o this returns phi_c0, so the two stages agree exactly when the
// prestress is exact.  The grown mass of the fibre families, relative to
// homeostatic, is reported per point as m = (J/J_o - phi_e0) / phi_c0.
//
// ELASTIN
// -------
// The uncoupled Mooney-Rivlin of prestress.febio.write_elastin_feb, with
// c1 = phi_e c_e and c2 = mr_c2, so that stage one of this material and the
// black-box AIM solve see the identical ground substance.
//=============================================================================
#pragma once

#include "FEBioMech/FEUncoupledMaterial.h"
#include <FECore/FEModelParam.h>

//! Most fibre families any of the three geometries needs: the aorta has
//! two diagonal ones, the heart of Gebauer et al. (2023) five -- one
//! myocyte family and four collagen families in the myocyte plane.
#define MBE_MAX_FAMILIES 6

class FEPrestressMBE;

//-----------------------------------------------------------------------------
class FEMBEPoint : public FEMaterialPointData
{
public:
    FEMBEPoint(FEMaterialPointData* pt, FEPrestressMBE* mat)
        : FEMaterialPointData(pt), m_mat(mat) {}

    FEMaterialPointData* Copy() override;
    void Init() override;
    void Serialize(DumpStream& ar) override;

public:
    FEPrestressMBE* m_mat = nullptr;

    // per-point reference state, read once from the mapped parameters
    double m_Jo = 1.0;                          //!< det(F_o)
    double m_lamo[MBE_MAX_FAMILIES] = {1, 1, 1, 1, 1, 1};  //!< |F_o M_f|
    vec3d  m_M[MBE_MAX_FAMILIES];               //!< fibre directions on X_k
    bool   m_cached = false;

    // reporting, written by DevStress only (the perturbed evaluations inside
    // the numerical tangent must not be allowed to overwrite it)
    double m_mass = 1.0;   //!< fibre mass relative to homeostatic
    double m_lame = 1.0;   //!< elastic stretch of the first family
    double m_sigr = 1.0;   //!< sigma_c / sigma_h of the first family
};

//-----------------------------------------------------------------------------
class FEPrestressMBE : public FEUncoupledMaterial
{
public:
    FEPrestressMBE(FEModel* pfem);

    FEMaterialPointData* CreateMaterialPointData() override;
    bool Init() override;

    mat3ds DevStress(FEMaterialPoint& mp) override;
    tens4ds DevTangent(FEMaterialPoint& mp) override;

    //! deviatoric spatial tangent before symmetrisation; DevTangent is its
    //! symmetric part (see FEPrestressMBEDomain)
    tens4dmm DevTangentFull(FEMaterialPoint& mp);
    double DevStrainEnergyDensity(FEMaterialPoint& mp) override;

    //! deviatoric Cauchy stress of the mixture
    mat3ds DevStressCore(FEMaterialPoint& mp);

    //! 2nd PK stress associated with DevStress, for the numerical tangent
    mat3ds DevPK2Stress(FEMaterialPoint& mp, const mat3ds E);

    //! constituent-level fibre stress of family f at elastic stretch lam_e
    double FiberStress(int f, double lam_e) const;
    double FiberStress2PK(int f, double lam_e) const;

    //! true once the G&R stage has started
    bool Growing() const;

    //! fill the cached per-point reference state
    void CachePoint(FEMaterialPoint& mp, FEMBEPoint& pt);

public:
    // elastin
    double m_ce = 1000.0;     //!< stiffness-like parameter c_e [kPa]
    double m_phie = 0.67;     //!< elastin mass fraction
    double m_mrc2 = 0.0;      //!< second Mooney-Rivlin parameter [kPa]

    // fibre families
    int    m_nfam = 1;
    double m_c1[MBE_MAX_FAMILIES]   = {235.0, 235.0, 235.0, 235.0, 235.0, 235.0};
    double m_c2[MBE_MAX_FAMILIES]   = {4.08, 4.08, 4.08, 4.08, 4.08, 4.08};
    double m_G[MBE_MAX_FAMILIES]    = {1.1, 1.1, 1.1, 1.1, 1.1, 1.1};
    double m_phif[MBE_MAX_FAMILIES] = {0.33, 0.0, 0.0, 0.0, 0.0, 0.0};

    // per-integration-point maps
    FEParamDouble m_Jref;
    FEParamDouble m_lamo[MBE_MAX_FAMILIES];
    //! Fibre directions, as three scalar per-integration-point maps rather
    //! than one vec3 map.  FEBio has no way to read a vec3 map at a material
    //! point: FEDomainMap::valueVec3d has no FMT_MATPOINTS branch and returns
    //! the zero vector, while FENodeDataMap::valueVec3d indexes the nodal
    //! array by the integration-point number, so a NodeData map silently
    //! hands every element the directions stored at nodes 1..ngauss.  The
    //! scalar path (FEDomainMap::value) does handle FMT_MATPOINTS, which is
    //! how J_ref and lam_o get here, so the directions go the same way.
    FEParamDouble m_fibx[MBE_MAX_FAMILIES];
    FEParamDouble m_fiby[MBE_MAX_FAMILIES];
    FEParamDouble m_fibz[MBE_MAX_FAMILIES];

    //! 0: the mixture carries every family constitutively, a Fung fibre at
    //! its elastic stretch.  This is the embedded constrained mixture, and
    //! where it comes to rest is the equilibrated state.
    //! 1: every family is at its deposition stretch and so carries sigma_h
    //! along its current direction, which is what mechanobiological
    //! equilibrium means.  With mass_balance on, that is the grown state.
    int    m_gr = 0;
    int    m_mb = 1;          //!< 1: let mass follow the volume change.
                              //!< 0 holds the fibre mass fixed, which is the
                              //!< approximation prestress.growth makes and is
                              //!< here so the two can be compared directly.

    double m_sigh[MBE_MAX_FAMILIES] = {0, 0, 0, 0, 0, 0};  //!< homeostatic stresses
    double m_phic0 = 0.0;     //!< sum of the family mass fractions

    //! Load-curve handle on the fibre contribution, so that it can be
    //! brought up together with the pressure.
    //!
    //! Unlike elastin, a family carries stress at F = I: constitutively
    //! because its elastic stretch is G |M| / lam_o, and under growth
    //! because it is simply prescribed sigma_h.  A ramp that raises the
    //! pressure from zero while the fibres pull at full strength squeezes
    //! the wall before anything holds it open, and on the 130 mmHg aorta
    //! that inverted 516 elements in the first step.  The nodal-force route
    //! never had this problem because its loads ride the same curve as the
    //! pressure; this is that, for the material.  It is 1 at t = 1, so the
    //! converged state is untouched.
    double m_scale = 1.0;

    DECLARE_FECORE_CLASS();
};
