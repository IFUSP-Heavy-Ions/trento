// TRENTO: Reduced Thickness Event-by-event Nuclear Topology
// Copyright 2015 Jonah E. Bernhard, J. Scott Moreland
// MIT License

#include "collider.h"

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include <boost/program_options/variables_map.hpp>

#include "fwd_decl.h"
#include "nucleus.h"

#include <iostream>


namespace trento {

namespace {

// Helper functions for Collider ctor.

// Create one nucleus from the configuration.
NucleusPtr create_nucleus(const VarMap& var_map, std::size_t index) {
  const auto& species = var_map["projectile"]
                        .as<std::vector<std::string>>().at(index);
  const auto& nucleon_dmin = var_map["nucleon-min-dist"].as<double>();
  return Nucleus::create(species, nucleon_dmin);
}

// Determine the maximum impact parameter.  If the configuration contains a
// non-negative value for bmax, use it; otherwise, fall back to the minimum-bias
// default.
double determine_bmax(const VarMap& var_map,
    const Nucleus& A, const Nucleus& B, const NucleonCommon& nc) {
  auto bmax = var_map["b-max"].as<double>();
  if (bmax < 0.)
    bmax = A.radius() + B.radius() + nc.max_impact();
  return bmax;
}

// Determine the asymmetry parameter (Collider::asymmetry_) for a pair of
// nuclei.  It's just rA/(rA+rB), falling back to 1/2 if both radii are zero
// (i.e. for proton-proton).
double asymmetry_of(double rA, double rB) {
  double sum = rA + rB;
  if (sum < 0.1)
    return 0.5;
  else
    return rA/sum;
}

double determine_asym(const Nucleus& A, const Nucleus& B) {
  return asymmetry_of(A.radius(), B.radius());
}

// Read the campaign key.  It selects the streams of explicit seeds, so it is
// an error to give one when the engines are seeded from the hardware device.
std::uint64_t determine_campaign_key(const VarMap& var_map) {
  const auto key = var_map["campaign-key"].as<int64_t>();
  if (key < 0)
    throw std::invalid_argument{"campaign-key must be non-negative"};
  if (key > 0 && var_map["random-seed"].as<int64_t>() <= 0 &&
      var_map["first-event-id"].as<int64_t>() < 0)
    throw std::invalid_argument{
      "campaign-key needs an explicit seed: give --random-seed or "
      "--first-event-id"};
  return static_cast<std::uint64_t>(key);
}

}  // unnamed namespace

// Lots of members to initialize...
// Several helper functions are defined above.
Collider::Collider(const VarMap& var_map)
    : nucleusA_(create_nucleus(var_map, 0)),
      nucleusB_(create_nucleus(var_map, 1)),
      nucleon_common_(var_map),
      nevents_(var_map["number-events"].as<int>()),
      first_event_id_(var_map["first-event-id"].as<int64_t>()),
      campaign_key_(determine_campaign_key(var_map)),
      calc_ncoll_(var_map["ncoll"].as<bool>()),
      bmin_(var_map["b-min"].as<double>()),
      bmax_(determine_bmax(var_map, *nucleusA_, *nucleusB_, nucleon_common_)),
      asymmetry_(determine_asym(*nucleusA_, *nucleusB_)),
      event_(var_map),
      output_(var_map) {
  // Constructor body begins here.
  // Set random seed if requested.
  // Both engines get their own stream (seeding scheme seed_seq_v1).
  auto seed = var_map["random-seed"].as<int64_t>();
  if (seed > 0)
    random::seed_engines(static_cast<std::uint64_t>(seed), campaign_key_);
}

// See header for explanation.
Collider::~Collider() = default;

void Collider::run_events() {
  // The main event loop.
  for (int n = 0; n < nevents_; ++n) {
    int num = n;
    if (first_event_id_ >= 0) {
      // Event-id mode.  Make this event exactly the one a separate run with
      // --random-seed=(id + 1) and the same campaign key would produce:
      // reseed both engines, drop any value a distribution cached from the
      // previous event, and read the n-th configuration of each nucleus file
      // instead of a random one.
      const auto id = first_event_id_ + n;
      const auto seed = id + 1;
      random::seed_engines(static_cast<std::uint64_t>(seed), campaign_key_);
      nucleon_common_.reset_distributions();
      nucleusA_->set_config_index(static_cast<std::size_t>(n));
      nucleusB_->set_config_index(static_cast<std::size_t>(n));
      // The offset of the two nuclei along x is rA/(rA + rB) of the impact
      // parameter, with the radii estimated from the file.  A one-event run
      // sees only its own configuration, so use that configuration's radius.
      asymmetry_ = asymmetry_of(
          nucleusA_->config_radius(static_cast<std::size_t>(n)),
          nucleusB_->config_radius(static_cast<std::size_t>(n)));
      num = static_cast<int>(id);
    }

    // Sampling the impact parameter also implicitly prepares the nuclei for
    // event computation, i.e. by sampling nucleon positions and participants.
    auto collision_attr = sample_collision();
    double b = std::get<0>(collision_attr);
    int ncoll = std::get<1>(collision_attr);

    // Pass the prepared nuclei to the Event.  It computes the entropy profile
    // (thickness grid) and other event observables.
    event_.compute(*nucleusA_, *nucleusB_, nucleon_common_);

    // Write event data.
    output_(num, b, ncoll, event_);
  }
}

std::tuple<double, int> Collider::sample_collision() {
  // Sample impact parameters until at least one nucleon-nucleon pair
  // participates.  The bool 'collision' keeps track -- it is effectively a
  // logical OR over all possible participant pairs.
  // Returns the sampled impact parameter b, and binary collision number ncoll.
  double b;
  int ncoll = 0;
  bool collision = false;


  // Sample b from P(b)db = 2*pi*b.
  b = std::sqrt(bmin_ * bmin_ + (bmax_ * bmax_ - bmin_ * bmin_) * random::canonical<double>());

  // Offset each nucleus depending on the asymmetry parameter (see header).
  nucleusA_->sample_nucleons(asymmetry_ * b);
  nucleusB_->sample_nucleons((asymmetry_ - 1.) * b);

  // Check each nucleon-nucleon pair.
  for (auto&& A : *nucleusA_) {
    for (auto&& B : *nucleusB_) {
      auto new_collision = nucleon_common_.participate(A, B);
      if (new_collision && calc_ncoll_) ++ncoll;
      collision = new_collision || collision;
    }
  }

  return std::make_tuple(b, ncoll);
}

}  // namespace trento
