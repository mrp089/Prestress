#pragma once
#include <FEBioMech/FE3FieldElasticSolidDomain.h>

//-----------------------------------------------------------------------------
//! Three-field solid domain that keeps the whole tangent of prestress_mbe.
//!
//! FEBio's three-field domain asks an uncoupled material for its deviatoric
//! tangent as a tens4ds, which is major-symmetric by type, and fills only the
//! upper triangle of the element matrix.  That is exact for a material with a
//! strain energy, and prestress_mbe has one wherever its stress is a gradient:
//! elastin, the constitutive fibres, and families held at sigma_h with their
//! mass fixed (W = phi sigma_h J_o ln lambda-bar).  It has none for families
//! held at sigma_h whose mass follows the volume, (1 - phi_e J_o/J)/phi_c0:
//! that factor moves the deviatoric stress with J, and nothing moves the
//! pressure back with the deviatoric strain.  Symmetrising the tangent halves
//! the one block and invents the other.  Newton then converges linearly at a
//! rate set by the family stress over the matrix stiffness, which is 0.04 on
//! the heart and 4 on Latorre's cylinder, where it zigzags or diverges.
//!
//! This domain assembles the material part from the unsymmetrised tangent,
//! FEPrestressMBE::DevTangentFull, over the whole element matrix.  The
//! geometric and dilatational parts are the base class's.  The global matrix
//! must be stored unsymmetric (symmetric_stiffness 0).
class FEPrestressMBEDomain : public FE3FieldElasticSolidDomain
{
public:
    FEPrestressMBEDomain(FEModel* fem);

    void StiffnessMatrix(FELinearSystem& LS) override;

protected:
    //! material stiffness from the full tangent, both triangles
    void ElementFullMaterialStiffness(int iel, matrix& ke);
};
