#include "FEPrestressMBEDomain.h"
#include "FEPrestressMBE.h"
#include <FECore/FELinearSystem.h>
#include <FECore/FEModel.h>

FEPrestressMBEDomain::FEPrestressMBEDomain(FEModel* fem)
    : FE3FieldElasticSolidDomain(fem)
{
}

//-----------------------------------------------------------------------------
void FEPrestressMBEDomain::StiffnessMatrix(FELinearSystem& LS)
{
    if (dynamic_cast<FEPrestressMBE*>(m_pMat) == nullptr)
    {
        FE3FieldElasticSolidDomain::StiffnessMatrix(LS);
        return;
    }

    FEModel& fem = *GetFEModel();
    const int NE = (int)m_Elem.size();
    #pragma omp parallel for
    for (int iel = 0; iel < NE; ++iel)
    {
        FESolidElement& el = m_Elem[iel];
        FEElementMatrix ke(el);
        const int ndof = 3 * el.Nodes();
        ke.resize(ndof, ndof);
        ke.zero();

        // the symmetric parts, upper triangle, as the base class builds them
        ElementGeometricalStiffness(iel, ke);
        ElementDilatationalStiffness(fem, iel, ke);
        for (int i = 0; i < ndof; ++i)
            for (int j = i + 1; j < ndof; ++j)
                ke[j][i] = ke[i][j];

        // the material part, both triangles
        ElementFullMaterialStiffness(iel, ke);

        std::vector<int> lm;
        UnpackLM(el, lm);
        ke.SetIndices(lm);
        LS.Assemble(ke);
    }
}

//-----------------------------------------------------------------------------
//! K_ab = int B_a^T D B_b dv with D = Cp p + c_dev, c_dev unsymmetrised.  B in
//! FEBio's Voigt order xx, yy, zz, xy, yz, xz, as in
//! FE3FieldElasticSolidDomain::ElementMaterialStiffness.
void FEPrestressMBEDomain::ElementFullMaterialStiffness(int iel, matrix& ke)
{
    FESolidElement& el = m_Elem[iel];
    ELEM_DATA& ed = m_Data[iel];
    FEPrestressMBE& mat = *dynamic_cast<FEPrestressMBE*>(m_pMat);

    const int nint = el.GaussPoints();
    const int neln = el.Nodes();
    const double* gw = el.GaussWeights();
    vec3d G[FEElement::MAX_NODES];

    mat3dd I(1);
    tens4ds Cp = dyad1s(I) - dyad4s(I) * 2;

    for (int n = 0; n < nint; ++n)
    {
        const double dV = ShapeGradient(el, n, G, m_alphaf) * gw[n] * m_alphaf;
        FEMaterialPoint& mp = *el.GetMaterialPoint(n);

        tens4dmm C = mat.DevTangentFull(mp) + Cp * ed.ep;
        double D[6][6];
        C.extract(D);

        for (int a = 0; a < neln; ++a)
        {
            const double B_a[6][3] = {
                {G[a].x, 0, 0}, {0, G[a].y, 0}, {0, 0, G[a].z},
                {G[a].y, G[a].x, 0}, {0, G[a].z, G[a].y}, {G[a].z, 0, G[a].x}};
            for (int b = 0; b < neln; ++b)
            {
                const double B_b[6][3] = {
                    {G[b].x, 0, 0}, {0, G[b].y, 0}, {0, 0, G[b].z},
                    {G[b].y, G[b].x, 0}, {0, G[b].z, G[b].y}, {G[b].z, 0, G[b].x}};
                double DB[6][3] = {{0}};
                for (int I6 = 0; I6 < 6; ++I6)
                    for (int J6 = 0; J6 < 6; ++J6)
                    {
                        if (D[I6][J6] == 0.0) continue;
                        for (int q = 0; q < 3; ++q)
                            DB[I6][q] += D[I6][J6] * B_b[J6][q];
                    }
                for (int p = 0; p < 3; ++p)
                    for (int q = 0; q < 3; ++q)
                    {
                        double k = 0.0;
                        for (int I6 = 0; I6 < 6; ++I6)
                            k += B_a[I6][p] * DB[I6][q];
                        ke[3 * a + p][3 * b + q] += k * dV;
                    }
            }
        }
    }
}
