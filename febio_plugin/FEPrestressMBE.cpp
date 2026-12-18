#include "FEPrestressMBE.h"
#include <FECore/FEModel.h>
#include <FECore/log.h>
#include <cmath>
#include <limits>

//=============================================================================
BEGIN_FECORE_CLASS(FEPrestressMBE, FEUncoupledMaterial)
    ADD_PARAMETER(m_ce   , FE_RANGE_GREATER(0.0)             , "c_e"       );
    ADD_PARAMETER(m_phie , FE_RANGE_CLOSED(0.0, 1.0)         , "phi_e"     );
    ADD_PARAMETER(m_mrc2 , FE_RANGE_GREATER_OR_EQUAL(0.0)    , "mr_c2"     );
    ADD_PARAMETER(m_nfam , FE_RANGE_CLOSED(1, MBE_MAX_FAMILIES), "n_families");
    ADD_PARAMETER(m_c1   , MBE_MAX_FAMILIES                  , "c1"        );
    ADD_PARAMETER(m_c2   , MBE_MAX_FAMILIES                  , "c2"        );
    ADD_PARAMETER(m_G    , MBE_MAX_FAMILIES                  , "lam_dep"   );
    ADD_PARAMETER(m_phif , MBE_MAX_FAMILIES                  , "phi_f"     );
    ADD_PARAMETER(m_Jref ,                                     "J_ref"     );
    ADD_PARAMETER(m_lamo[0],                                   "lam_o1"    );
    ADD_PARAMETER(m_lamo[1],                                   "lam_o2"    );
    ADD_PARAMETER(m_lamo[2],                                   "lam_o3"    );
    ADD_PARAMETER(m_lamo[3],                                   "lam_o4"    );
    ADD_PARAMETER(m_lamo[4],                                   "lam_o5"    );
    ADD_PARAMETER(m_lamo[5],                                   "lam_o6"    );
    ADD_PARAMETER(m_fibx[0], "fiber1_x"); ADD_PARAMETER(m_fiby[0], "fiber1_y"); ADD_PARAMETER(m_fibz[0], "fiber1_z");
    ADD_PARAMETER(m_fibx[1], "fiber2_x"); ADD_PARAMETER(m_fiby[1], "fiber2_y"); ADD_PARAMETER(m_fibz[1], "fiber2_z");
    ADD_PARAMETER(m_fibx[2], "fiber3_x"); ADD_PARAMETER(m_fiby[2], "fiber3_y"); ADD_PARAMETER(m_fibz[2], "fiber3_z");
    ADD_PARAMETER(m_fibx[3], "fiber4_x"); ADD_PARAMETER(m_fiby[3], "fiber4_y"); ADD_PARAMETER(m_fibz[3], "fiber4_z");
    ADD_PARAMETER(m_fibx[4], "fiber5_x"); ADD_PARAMETER(m_fiby[4], "fiber5_y"); ADD_PARAMETER(m_fibz[4], "fiber5_z");
    ADD_PARAMETER(m_fibx[5], "fiber6_x"); ADD_PARAMETER(m_fiby[5], "fiber6_y"); ADD_PARAMETER(m_fibz[5], "fiber6_z");
    ADD_PARAMETER(m_gr   , FE_RANGE_CLOSED(0, 1)             , "growth"    );
    ADD_PARAMETER(m_mb   , FE_RANGE_CLOSED(0, 1)             , "mass_balance");
    ADD_PARAMETER(m_scale,                                     "scale"     );
END_FECORE_CLASS();

//=============================================================================
// material point
//=============================================================================
FEMaterialPointData* FEMBEPoint::Copy()
{
    FEMBEPoint* pt = new FEMBEPoint(*this);
    if (m_pNext) pt->m_pNext = m_pNext->Copy();
    return pt;
}

void FEMBEPoint::Init()
{
    FEMaterialPointData::Init();
    m_Jo = 1.0;
    for (int f = 0; f < MBE_MAX_FAMILIES; ++f)
    {
        m_lamo[f] = 1.0;
        m_M[f] = vec3d(0, 1, 0);
    }
    m_cached = false;
    m_mass = 1.0;
    m_lame = 1.0;
    m_sigr = 1.0;
}

void FEMBEPoint::Serialize(DumpStream& ar)
{
    FEMaterialPointData::Serialize(ar);
    ar & m_Jo & m_cached & m_mass & m_lame & m_sigr;
    for (int f = 0; f < MBE_MAX_FAMILIES; ++f) ar & m_lamo[f] & m_M[f];
}

//=============================================================================
// material
//=============================================================================
FEPrestressMBE::FEPrestressMBE(FEModel* pfem) : FEUncoupledMaterial(pfem)
{
    m_Jref = 1.0;
    for (int f = 0; f < MBE_MAX_FAMILIES; ++f)
    {
        m_lamo[f] = 1.0;
        m_fibx[f] = 0.0; m_fiby[f] = 1.0; m_fibz[f] = 0.0;
    }
}

FEMaterialPointData* FEPrestressMBE::CreateMaterialPointData()
{
    return new FEMBEPoint(new FEElasticMaterialPoint, this);
}

bool FEPrestressMBE::Init()
{
    if (FEUncoupledMaterial::Init() == false) return false;

    m_phic0 = 0.0;
    for (int f = 0; f < m_nfam; ++f)
    {
        m_sigh[f] = FiberStress(f, m_G[f]);
        m_phic0 += m_phif[f];
        if (m_phif[f] > 0.0 && m_sigh[f] <= 0.0)
        {
            feLogError("prestress_mbe: family %d has a non-positive homeostatic "
                       "stress; its lam_dep has to exceed 1.", f + 1);
            return false;
        }
    }
    // The equilibrated branch divides by phi_c0 to convert a mixture-level volume
    // fraction into a per-family mass factor, and splits the grown mass among
    // the families in proportion to phi_f.  Neither is defined without fibres.
    if (m_gr && m_phic0 <= 0.0)
    {
        feLogError("prestress_mbe: growth needs at least one fibre family "
                   "with a positive mass fraction.");
        return false;
    }
    // phi_e + sum(phi_f) = 1 is what makes the mass balance close; a mixture
    // that is not space-filling would grow (or shrink) even with a
    // perfect prestress, which would be read as prestress error.
    const double tot = m_phie + m_phic0;
    if (m_gr && fabs(tot - 1.0) > 1e-8)
    {
        feLogError("prestress_mbe: phi_e + sum(phi_f) = %g, not 1; the "
                   "constituents would not be space-filling.", tot);
        return false;
    }
    return true;
}

//! Which mixture this is, decided once rather than part way through a solve.
//!
//! This used to switch at t_h: constitutive up to it, equilibrated after.
//! That is a step change in the fibre stress of (sigma_c - sigma_h), which on
//! an iterate that is off by a tenth of a millimetre is not small, and Newton
//! cannot cross it -- the cylinder failed to converge at t = 1.0 every time.
//! The two are different mixtures answering different questions, so they are
//! now different runs, each with a monotone pressure ramp.
bool FEPrestressMBE::Growing() const
{
    return m_gr != 0;
}

//-----------------------------------------------------------------------------
double FEPrestressMBE::FiberStress2PK(int f, double lam_e) const
{
    const double i4 = lam_e * lam_e;
    return m_c1[f] * (i4 - 1.0) * exp(m_c2[f] * (i4 - 1.0) * (i4 - 1.0));
}

double FEPrestressMBE::FiberStress(int f, double lam_e) const
{
    return lam_e * lam_e * FiberStress2PK(f, lam_e);
}

//-----------------------------------------------------------------------------
void FEPrestressMBE::CachePoint(FEMaterialPoint& mp, FEMBEPoint& pt)
{
    pt.m_Jo = m_Jref(mp);
    for (int f = 0; f < m_nfam; ++f)
    {
        pt.m_lamo[f] = m_lamo[f](mp);
        vec3d M(m_fibx[f](mp), m_fiby[f](mp), m_fibz[f](mp));
        M.unit();
        pt.m_M[f] = M;
    }
    pt.m_cached = true;
}

//-----------------------------------------------------------------------------
mat3ds FEPrestressMBE::DevStress(FEMaterialPoint& mp)
{
    mat3ds s = DevStressCore(mp);
    // report through the (unused) velocity field, here only, so that the
    // perturbed evaluations inside DevTangent do not overwrite it
    FEElasticMaterialPoint& et = *mp.ExtractData<FEElasticMaterialPoint>();
    FEMBEPoint& pt = *mp.ExtractData<FEMBEPoint>();
    et.m_v = vec3d(pt.m_mass, pt.m_lame, pt.m_sigr);
    return s;
}

//-----------------------------------------------------------------------------
//! Deviatoric Cauchy stress of the mixture.
//!
//! Stage one carries each family constitutively, so the stress it produces at
//! the imaged geometry is sigma_h only if the AIM iterate really does put the
//! family at its deposition stretch there.  Stage two replaces that by
//! sigma_h along the current fibre direction, which is the definition of a
//! mechanobiologically equilibrated constituent, and lets the mass follow the
//! volume change.  The gap between the two is the prestress error, and what
//! the mesh does when it is closed is growth.
mat3ds FEPrestressMBE::DevStressCore(FEMaterialPoint& mp)
{
    FEElasticMaterialPoint& et = *mp.ExtractData<FEElasticMaterialPoint>();
    FEMBEPoint& pt = *mp.ExtractData<FEMBEPoint>();

    const mat3d& F = et.m_F;
    const double J = et.m_J;

    if (!pt.m_cached) CachePoint(mp, pt);

    const bool grow = Growing();
    const double Jo = pt.m_Jo;

    // Current volume fraction of a fibre family, over its homeostatic one.
    //
    // The families' mass is referred to the imaged configuration while the
    // model is built on X_k, so a family whose mass is held fixed occupies
    // phi_f J_o / J of the current volume.  With mass free to follow the
    // volume change, the families take up whatever elastin -- which does not
    // turn over -- leaves them, which is what keeps the mixture
    // space-filling.  Both are 1 at J = J_o, as they have to be.
    const double fscale = (grow && m_mb)
        ? (1.0 - m_phie * Jo / J) / m_phic0
        : Jo / J;

    // --- elastin: the uncoupled Mooney-Rivlin of write_elastin_feb
    const double c1e = m_phie * m_ce;
    const double c2e = m_mrc2;
    mat3ds b = (F * F.transpose()).sym();
    mat3ds bbar = b * pow(J, -2.0 / 3.0);
    const double I1bar = bbar.tr();
    mat3ds b2bar = (bbar * bbar).sym();
    mat3ds s = (bbar * (c1e + c2e * I1bar) - b2bar * c2e) * (2.0 / J);
    s = s.dev();

    // --- fibre families
    for (int f = 0; f < m_nfam; ++f)
    {
        if (m_phif[f] <= 0.0) continue;
        const vec3d fv = F * pt.m_M[f];
        const double lam = fv.norm();
        if (lam <= 0.0) continue;
        const double lam_e = m_G[f] * lam / pt.m_lamo[f];
        const double sig = grow ? m_sigh[f] : FiberStress(f, lam_e);
        mat3ds nn = dyad(fv / lam);
        // phi_f^cur * sigma_f: the push-forward of the family's 2nd PK
        // stress already turned sigma into a Cauchy stress, so there is no
        // second division by J here.  (sigma = J^-1 F S F^T with
        // S = 2 psi' (G/lam_o)^2 M(x)M gives lam_e^2 S_2PK / J, which is
        // what FiberStress returns over J, and the J cancels against the
        // reference-volume weight J_o.)
        s += (nn * (m_scale * fscale * m_phif[f] * sig)).dev();
        if (f == 0)
        {
            pt.m_lame = lam_e;
            pt.m_sigr = (m_sigh[0] > 0.0 ? FiberStress(0, lam_e) / m_sigh[0] : 1.0);
        }
    }
    // mass of the turning-over families relative to homeostatic
    pt.m_mass = fscale * J / Jo;
    return s;
}

//-----------------------------------------------------------------------------
//! 2nd Piola-Kirchhoff stress associated with DevStress, evaluated for a
//! prescribed Lagrange strain (mirrors FESolidMaterial::PK2Stress).
mat3ds FEPrestressMBE::DevPK2Stress(FEMaterialPoint& mp, const mat3ds E)
{
    mat3ds C = mat3dd(1) + E * 2;

    vec3d v[3];
    double lam[3];
    C.eigen2(lam, v);
    lam[0] = sqrt(lam[0]); lam[1] = sqrt(lam[1]); lam[2] = sqrt(lam[2]);
    mat3ds U = dyad(v[0]) * lam[0] + dyad(v[1]) * lam[1] + dyad(v[2]) * lam[2];
    const double J = lam[0] * lam[1] * lam[2];

    FEElasticMaterialPoint& pt = *mp.ExtractData<FEElasticMaterialPoint>();
    mat3d Fsafe = pt.m_F;
    double Jsafe = pt.m_J;
    pt.m_F = U;
    pt.m_J = J;

    mat3ds s = DevStressCore(mp);

    pt.m_F = Fsafe;
    pt.m_J = Jsafe;

    mat3ds Ui = dyad(v[0]) / lam[0] + dyad(v[1]) / lam[1] + dyad(v[2]) / lam[2];
    return (Ui * s * Ui).sym() * J;
}

//-----------------------------------------------------------------------------
//! Numerical deviatoric spatial tangent (forward differences in the material
//! frame).  The fibre term of the G&R stage is a follower prestress whose
//! magnitude does not depend on the stretch, and the mass factor depends on J
//! alone, so there is no analytic term worth separating out here.
tens4ds FEPrestressMBE::DevTangent(FEMaterialPoint& mp)
{
    return DevTangentFull(mp).supersymm();
}

//-----------------------------------------------------------------------------
//! The same forward differences, unsymmetrised.  The derivative of a stress
//! that is not a gradient has no major symmetry; FEPrestressMBEDomain uses
//! this one, FEBio's three-field domain the symmetric part above.
tens4dmm FEPrestressMBE::DevTangentFull(FEMaterialPoint& mp)
{
    FEElasticMaterialPoint& pt = *mp.ExtractData<FEElasticMaterialPoint>();
    const mat3d F = pt.m_F;
    const double J = pt.m_J;
    const mat3ds E = pt.Strain();

    const mat3ds S = DevPK2Stress(mp, E);

    const double eps = 1e-9;
    vec3d e[3] = { vec3d(1, 0, 0), vec3d(0, 1, 0), vec3d(0, 0, 1) };

    tens4dmm C;
    for (int k = 0; k < 3; ++k)
        for (int l = k; l < 3; ++l)
        {
            mat3ds dE = dyads(e[k], e[l]) * (eps / 2);
            mat3ds dS = (DevPK2Stress(mp, E + dE) - S) / eps;

            C(0, 0, k, l) = C(0, 0, l, k) = dS.xx();
            C(1, 1, k, l) = C(1, 1, l, k) = dS.yy();
            C(2, 2, k, l) = C(2, 2, l, k) = dS.zz();
            C(0, 1, k, l) = C(1, 0, k, l) = C(0, 1, l, k) = C(1, 0, l, k) = dS.xy();
            C(1, 2, k, l) = C(2, 1, k, l) = C(1, 2, l, k) = C(2, 1, l, k) = dS.yz();
            C(2, 0, k, l) = C(0, 2, k, l) = C(2, 0, l, k) = C(0, 2, l, k) = dS.xz();
        }

    return C.pp(F) / J;
}

//-----------------------------------------------------------------------------
double FEPrestressMBE::DevStrainEnergyDensity(FEMaterialPoint& mp)
{
    FEElasticMaterialPoint& et = *mp.ExtractData<FEElasticMaterialPoint>();
    FEMBEPoint& pt = *mp.ExtractData<FEMBEPoint>();
    const double J = et.m_J;

    if (!pt.m_cached) CachePoint(mp, pt);

    mat3ds C = et.RightCauchyGreen();
    const double I1bar = C.tr() * pow(J, -2.0 / 3.0);
    const mat3ds Cbar = C * pow(J, -2.0 / 3.0);
    const double I2bar = 0.5 * (I1bar * I1bar - (Cbar * Cbar).sym().tr());

    double W = m_phie * m_ce * (I1bar - 3.0) + m_mrc2 * (I2bar - 3.0);

    // Only the constitutive branch has a fibre strain energy: once a family is
    // mechanobiologically equilibrated it carries a prescribed stress, which
    // is not the gradient of a stored energy.
    if (!Growing())
    {
        const double Jo = pt.m_Jo;
        for (int f = 0; f < m_nfam; ++f)
        {
            if (m_phif[f] <= 0.0) continue;
            const double lam = (et.m_F * pt.m_M[f]).norm();
            const double lam_e = m_G[f] * lam / pt.m_lamo[f];
            const double x = lam_e * lam_e - 1.0;
            // per unit reference volume, like the elastin term above:
            // the family's mass sits in J_o of this volume
            W += m_scale * m_phif[f] * Jo * m_c1[f] / (4.0 * m_c2[f])
               * (exp(m_c2[f] * x * x) - 1.0);
        }
    }
    return W;
}
