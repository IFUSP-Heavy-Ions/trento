// TRENTO: Reduced Thickness Event-by-event Nuclear Topology
// Copyright 2015 Jonah E. Bernhard, J. Scott Moreland
// MIT License

#ifndef RANDOM_H
#define RANDOM_H

#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include <boost/math/constants/constants.hpp>
#include <boost/math/special_functions/erf.hpp>

#include "fwd_decl.h"
#include <iostream>

namespace trento { namespace random {

/// Mersenne Twister engine, 64-bit preset.
using Engine = std::mt19937_64;
using Engine2 = std::mt19937_64;

/// Global variable defined in \c random.cxx.
/// \c engine drives everything except the nucleon weights (impact parameter,
/// rotations, configuration index, positions, pair decisions); \c engine2
/// draws only the weights.
extern Engine engine;
extern Engine2 engine2;

/// Explicit seeds (--random-seed, and --first-event-id, which seeds event id
/// as --random-seed=(id + 1)) go through seeding scheme seed_seq_v1.  Each
/// engine is seeded from its own std::seed_seq of seven 32-bit words:
///
///   { seed_tag, seed_scheme_version,
///     campaign_key low, campaign_key high, seed low, seed high, stream }
///
/// so the two engines of an event, the engines of different events and the
/// engines of different campaigns all start from unrelated states.  The
/// standard specifies std::seed_seq::generate and the Mersenne Twister's
/// seed(seed_seq&) exactly, so the streams are the same on every conforming
/// implementation.  Change seed_scheme_version whenever the mapping changes.
constexpr std::uint32_t seed_tag = 0x5452454eu;  // "TREN"
constexpr std::uint32_t seed_scheme_version = 1;
constexpr const char* seed_scheme_name = "seed_seq_v1";

/// Stream ids of the two engines.
enum class Stream : std::uint32_t { geometry = 1, weights = 2 };

/// Seed one engine for the given stream.
void seed_stream(Engine& engine, std::uint64_t seed,
                 std::uint64_t campaign_key, Stream stream);

/// Seed both global engines, \c engine as Stream::geometry and \c engine2 as
/// Stream::weights.
void seed_engines(std::uint64_t seed, std::uint64_t campaign_key);

/// Helper function to easily generate random numbers in [0, 1).
template <typename RealType = double>
inline RealType canonical() {
  return std::generate_canonical
           <RealType, std::numeric_limits<RealType>::digits>
           (engine);
}

/// Sample a spherical polar angle cos(theta).
template <typename RealType = double>
inline double cos_theta() {
  return 2 * canonical<RealType>() - 1;
}

/// Sample a spherical azimuthal angle phi.
template <typename RealType = double>
inline double phi() {
  return math::constants::two_pi<RealType>() * canonical<RealType>();
}

/// Generates and cycles through uniform samples from a normal distribution
template <typename RealType = double>
class CyclicNormal {
 public:
  CyclicNormal(
      RealType mean = 0.0, RealType stddev = 1.0,
      std::size_t cache_size = 1000, std::size_t n_loops = 10
      );

  const RealType& operator()() {
    if (loop_count > n_loops_) {
      std::shuffle(cache_.begin(), cache_.end(), random::engine); 
      loop_count = 0;
    }
    if (iter_ == cache_.end()) {
      iter_ = cache_.begin();
      ++loop_count;
    }

    return *iter_++;
  }

  template <class Generator>
    const RealType& operator()(Generator&) {
      return operator()();
    }

 private:
  std::vector<RealType> cache_;
  std::size_t n_loops_;
  std::size_t loop_count = 0;
  typename std::vector<RealType>::const_iterator iter_;
};

template <typename RealType>
CyclicNormal<RealType>::CyclicNormal(
      RealType mean, RealType stddev,
      std::size_t cache_size, std::size_t n_loops
    )
  : cache_(cache_size),
    n_loops_(n_loops),
    iter_(cache_.begin()) {

  for (std::size_t i = 1; i < cache_size + 1; ++i) {
    auto z = -1. + 2.*double(i)/(cache_size + 1);
    auto normal = math::double_constants::root_two * boost::math::erf_inv(z);
    cache_[i-1] = mean + stddev * normal;
  }

  std::shuffle(cache_.begin(), cache_.end(), random::engine); 
}

}}  // namespace trento::random


#endif  // RANDOM_H
