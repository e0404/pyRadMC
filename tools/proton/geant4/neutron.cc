// Evaluated neutron cross-sections (G4NDL, as in QGSP_BIC_HP) below 20 MeV.
//
// usage: neutron Z A > file
//
//   NX Z A T inelastic elastic    mb, averaged over ln T within +-15 % of T
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "G4Element.hh"
#include "G4Neutron.hh"
#include "G4ParticleHPElasticData.hh"
#include "G4ParticleHPInelasticData.hh"
#include "QGSP_BIC_HP.hh"
#define PROTON_TOOLS_PHYSICS QGSP_BIC_HP
#include "setup.hh"

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  const int Z = std::atoi(argv[1]), A = std::atoi(argv[2]);
  auto* manager = start_geant4();
  auto* neutron = G4Neutron::Definition();
  const G4Element* element = nullptr;
  for (const auto* candidate : *G4Material::GetMaterialTable())
    for (const auto* e : *candidate->GetElementVector())
      if (!element && e->GetZasInt() == Z) element = e;
  if (!element) return 1;
  G4ParticleHPElasticData elastic;
  G4ParticleHPInelasticData inelastic(neutron);
  elastic.BuildPhysicsTable(*neutron);
  inelastic.BuildPhysicsTable(*neutron);
  constexpr int kPoints = 400;
  for (double T : {0.2, 0.3, 0.5, 0.7, 1., 1.5, 2., 3., 4., 5., 7., 10., 14., 17.}) {
    double in = 0, el = 0;
    for (int i = 0; i < kPoints; i++) {
      const double energy = T * std::exp(0.15 * (2. * (i + 0.5) / kPoints - 1.)) * MeV;
      const G4DynamicParticle incident(neutron, G4ThreeVector(0, 0, 1), energy);
      el += elastic.GetCrossSection(&incident, element, 293.) / kPoints;
      if (Z > 1) in += inelastic.GetCrossSection(&incident, element, 293.) / kPoints;
    }
    std::printf("NX %d %d %g %.5g %.5g\n", Z, A, T, in / millibarn, el / millibarn);
  }
  delete manager;
}
