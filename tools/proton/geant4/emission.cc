// What a nucleon-nucleus reaction emits in Geant4's binary cascade (as in QGSP_BIC), and
// the Barashenkov-Glauber-Gribov cross-sections.
//
// usage: emission proton|neutron Z A events > file
//
//   XS Z A T inelastic elastic                  mb
//   Y  Z A T product multiplicity energy        per reaction, MeV
//   H  Z A T product 50 values                  multiplicity in equal bins of T_out / T
//   C  Z A T product 50 values                  mean direction cosine in those bins
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <string>

#include "G4BGGNucleonElasticXS.hh"
#include "G4BGGNucleonInelasticXS.hh"
#include "G4BinaryCascade.hh"
#include "G4HadProjectile.hh"
#include "G4Neutron.hh"
#include "G4Nucleus.hh"
#include "setup.hh"

constexpr int kBins = 50;

struct Tally {
  double count = 0, energy = 0, bins[kBins] = {0}, cosines[kBins] = {0};
};

int main(int argc, char** argv) {
  if (argc != 5) return 2;
  const std::string beam = argv[1];
  const int Z = std::atoi(argv[2]), A = std::atoi(argv[3]), events = std::atoi(argv[4]);
  auto* manager = start_geant4();
  const G4ParticleDefinition* projectile = beam == "neutron"
      ? static_cast<const G4ParticleDefinition*>(G4Neutron::Definition())
      : static_cast<const G4ParticleDefinition*>(G4Proton::Definition());
  G4BGGNucleonInelasticXS inelastic(projectile);
  G4BGGNucleonElasticXS elastic(projectile);
  inelastic.BuildPhysicsTable(*projectile);
  elastic.BuildPhysicsTable(*projectile);
  const auto* water = G4NistManager::Instance()->FindOrBuildMaterial("G4_WATER");
  const std::set<std::string> resolved = {"proton", "neutron", "deuteron", "alpha"};
  G4BinaryCascade cascade;
  for (double T : {10., 15., 20., 30., 40., 50., 70., 100., 125., 150., 175., 200., 225., 250.}) {
    const G4DynamicParticle incident(projectile, G4ThreeVector(0, 0, 1), T * MeV);
    const double in = Z > 1 ? inelastic.GetElementCrossSection(&incident, Z, water) : 0;
    const double el = Z > 1
        ? elastic.GetElementCrossSection(&incident, Z, water)
        : elastic.GetIsoCrossSection(&incident, 1, 1, nullptr, nullptr, water);
    std::printf("XS %d %d %g %.5g %.5g\n", Z, A, T, in / millibarn, el / millibarn);
    if (Z == 1) continue;
    std::map<std::string, Tally> tallies;
    for (int i = 0; i < events; i++) {
      G4HadProjectile hadron(incident);
      G4Nucleus nucleus(A, Z);
      auto* result = cascade.ApplyYourself(hadron, nucleus);
      if (!result) continue;
      if (result->GetStatusChange() != stopAndKill) {
        auto& leading = tallies["leading"];
        leading.count++;
        leading.energy += result->GetEnergyChange();
      }
      for (size_t k = 0; k < result->GetNumberOfSecondaries(); k++) {
        auto* particle = result->GetSecondary(k)->GetParticle();
        const auto* kind = particle->GetDefinition();
        const double energy = particle->GetKineticEnergy() / MeV;
        auto& tally = tallies[kind->GetBaryonNumber() > 4 ? "heavy" : kind->GetParticleName()];
        const int bin = std::min(static_cast<int>(energy / T * kBins), kBins - 1);
        tally.count++;
        tally.energy += energy;
        tally.bins[bin]++;
        tally.cosines[bin] += particle->GetMomentumDirection().z();
        delete particle;
      }
      result->Clear();
    }
    for (const auto& [name, tally] : tallies) {
      const auto head = [&](const char* tag) {
        std::printf("%s %d %d %g %s", tag, Z, A, T, name.c_str());
      };
      head("Y");
      std::printf(" %.5g %.5g\n", tally.count / events, tally.energy / events);
      if (!resolved.count(name)) continue;
      head("H");
      for (double n : tally.bins) std::printf(" %.4g", n / events);
      std::printf("\n");
      head("C");
      for (int b = 0; b < kBins; b++)
        std::printf(" %.3f", tally.bins[b] > 0 ? tally.cosines[b] / tally.bins[b] : 0.);
      std::printf("\n");
    }
    std::fflush(stdout);
  }
  delete manager;
}
