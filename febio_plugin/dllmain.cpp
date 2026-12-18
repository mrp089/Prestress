#include <FECore/FECoreKernel.h>
#include "FEPrestressCMM.h"
#include "FEPrestressMBE.h"
#include "FEPrestressMBEDomain.h"

FECORE_EXPORT unsigned int GetSDKVersion()
{
    return FE_SDK_VERSION;
}

FECORE_EXPORT void PluginInitialize(FECoreKernel& febio)
{
    FECoreKernel::SetInstance(&febio);
    REGISTER_FECORE_CLASS(FEPrestressCMM, "prestress_cmm");
    REGISTER_FECORE_CLASS(FEPrestressMBE, "prestress_mbe");
    REGISTER_FECORE_CLASS(FEPrestressMBEDomain, "prestress-mbe-solid");
}

FECORE_EXPORT void PluginCleanup()
{
}
