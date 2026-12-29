// The smallest Geant4 application that builds QGSP_BIC and its cross-section tables.
#pragma once
#include "G4Box.hh"
#include "G4LogicalVolume.hh"
#include "G4NistManager.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4Proton.hh"
#include "G4RunManagerFactory.hh"
#include "G4SystemOfUnits.hh"
#include "G4VUserActionInitialization.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "QGSP_BIC.hh"

struct Detector : G4VUserDetectorConstruction {
  G4VPhysicalVolume* Construct() override {
    auto* nist = G4NistManager::Instance();
    auto* water = nist->FindOrBuildMaterial("G4_WATER");
    nist->FindOrBuildMaterial("G4_BONE_CORTICAL_ICRP");  // brings N, P and Ca
    auto* box = new G4LogicalVolume(new G4Box("world", 1 * m, 1 * m, 1 * m), water, "world");
    return new G4PVPlacement(nullptr, {}, box, "world", nullptr, false, 0);
  }
};

struct Gun : G4VUserPrimaryGeneratorAction {
  G4ParticleGun gun{1};
  void GeneratePrimaries(G4Event* event) override {
    gun.SetParticleDefinition(G4Proton::Definition());
    gun.SetParticleEnergy(1 * MeV);
    gun.GeneratePrimaryVertex(event);
  }
};

struct Actions : G4VUserActionInitialization {
  void Build() const override { SetUserAction(new Gun); }
};

// A program may ask for another physics list before including this file.
#ifndef PROTON_TOOLS_PHYSICS
#define PROTON_TOOLS_PHYSICS QGSP_BIC
#endif

inline G4RunManager* start_geant4() {
  auto* manager = G4RunManagerFactory::CreateRunManager(G4RunManagerType::Serial);
  manager->SetUserInitialization(new Detector);
  manager->SetUserInitialization(new PROTON_TOOLS_PHYSICS(0));
  manager->SetUserInitialization(new Actions);
  manager->Initialize();
  manager->BeamOn(1);
  return manager;
}
