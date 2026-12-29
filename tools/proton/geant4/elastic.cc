// Momentum transfer of proton-nucleus elastic scattering in Geant4's CHIPS model.
//
// usage: elastic Z A samples > file
//
//   EL Z A T mean_t slope 60 values    mean |t| in MeV^2, 10^6 / mean |t|, and the share of
//                                      events in 10 MeV/c bins of the transfer |q|
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "G4ChipsElasticModel.hh"
#include "setup.hh"

int main(int argc, char** argv) {
  if (argc != 4) return 2;
  const int Z = std::atoi(argv[1]), A = std::atoi(argv[2]), samples = std::atoi(argv[3]);
  auto* manager = start_geant4();
  const auto* proton = G4Proton::Definition();
  G4ChipsElasticModel model;
  for (double T : {10., 20., 30., 50., 70., 100., 125., 150., 200., 250.}) {
    const G4DynamicParticle incident(proton, G4ThreeVector(0, 0, 1), T * MeV);
    const double momentum = incident.GetTotalMomentum();
    double bins[60] = {0}, sum = 0;
    int n = 0;
    for (int i = 0; i < samples; i++) {
      const double t = model.SampleInvariantT(proton, momentum, Z, A) / (MeV * MeV);
      if (t < 0) continue;
      n++;
      sum += t;
      const int bin = static_cast<int>(std::sqrt(t) / 10.);
      if (bin < 60) bins[bin]++;
    }
    std::printf("EL %d %d %g %.6g %.5g", Z, A, T, sum / n, 1e6 * n / sum);
    for (double count : bins) std::printf(" %.5g", count / n);
    std::printf("\n");
    std::fflush(stdout);
  }
  delete manager;
}
