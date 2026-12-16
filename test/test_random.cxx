// TRENTO: Reduced Thickness Event-by-event Nuclear Topology
// Copyright 2015 Jonah E. Bernhard, J. Scott Moreland
// MIT License

#include "../src/random.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_set>
#include <vector>

#include "catch.hpp"

using namespace trento;

namespace {

using Value = random::Engine::result_type;

random::Engine make_stream(std::uint64_t seed, std::uint64_t key,
                           random::Stream stream) {
  random::Engine engine;
  random::seed_stream(engine, seed, key, stream);
  return engine;
}

std::vector<Value> prefix(random::Engine engine, std::size_t n) {
  std::vector<Value> values(n);
  for (auto& value : values)
    value = engine();
  return values;
}

double canonical(random::Engine& engine) {
  return std::generate_canonical
           <double, std::numeric_limits<double>::digits>(engine);
}

double correlation(const std::vector<double>& x, const std::vector<double>& y) {
  const auto n = static_cast<double>(x.size());
  double mx = 0., my = 0.;
  for (std::size_t i = 0; i < x.size(); ++i) {
    mx += x[i];
    my += y[i];
  }
  mx /= n;
  my /= n;
  double sxy = 0., sxx = 0., syy = 0.;
  for (std::size_t i = 0; i < x.size(); ++i) {
    sxy += (x[i] - mx)*(y[i] - my);
    sxx += (x[i] - mx)*(x[i] - mx);
    syy += (y[i] - my)*(y[i] - my);
  }
  return sxy/std::sqrt(sxx*syy);
}

}  // unnamed namespace

TEST_CASE( "seeding scheme seed_seq_v1" ) {
  using random::Stream;

  // The seven seed words, spelled out.  A change here is a new scheme.
  const std::uint64_t seed = 0x0000000500000003u, key = 0x0000000200000007u;
  std::seed_seq words{0x5452454eu, 1u, 7u, 2u, 3u, 5u, 2u};
  random::Engine expected{words};
  CHECK( make_stream(seed, key, Stream::weights) == expected );

  // Golden values, computed independently from the standard's definitions of
  // std::seed_seq::generate and mt19937_64.  Changing them needs a new
  // seed_scheme_version.
  CHECK( make_stream(1, 0, Stream::geometry)() == 0x4c88cfd2284a6361u );
  CHECK( make_stream(1, 0, Stream::weights)() == 0xbb27141a4e157b53u );

  // seed_engines seeds the global engines with the two streams.
  random::seed_engines(12345, 6);
  CHECK( random::engine == make_stream(12345, 6, Stream::geometry) );
  CHECK( random::engine2 == make_stream(12345, 6, Stream::weights) );

  // Every input word matters.
  const auto first = make_stream(1, 0, Stream::geometry)();
  CHECK( make_stream(2, 0, Stream::geometry)() != first );
  CHECK( make_stream(1, 1, Stream::geometry)() != first );
  CHECK( make_stream(1u + (std::uint64_t{1} << 32), 0, Stream::geometry)()
         != first );
  CHECK( make_stream(1, std::uint64_t{1} << 32, Stream::geometry)() != first );
  CHECK( make_stream(1, 0, Stream::weights)() != first );
}

TEST_CASE( "weight and geometry streams share no values" ) {
  using random::Stream;

  // A Pb-Pb event draws 416 weights and fewer than 100000 geometry values
  // (checked in test_collider).  No weight an event uses may reappear in the
  // geometry stream of the same event, of neighbouring event seeds, or of the
  // same seed in another campaign.  Random 64-bit coincidences have
  // probability ~1e-11 over the whole test.
  constexpr std::size_t n_weights = 1000, n_geometry = 100000;
  const std::vector<std::uint64_t> seeds = {
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
    std::uint64_t{1} << 31, std::uint64_t{1} << 32,
    (std::uint64_t{1} << 32) + 1, std::uint64_t{1} << 63};
  const std::vector<std::uint64_t> keys = {0, 1, (std::uint64_t{1} << 32) + 5};

  std::size_t shared = 0;
  for (auto key : keys) {
    for (auto seed : seeds) {
      const auto weights = prefix(make_stream(seed, key, Stream::weights),
                                  n_weights);
      const std::unordered_set<Value> weight_set(weights.begin(), weights.end());
      REQUIRE( weight_set.size() == n_weights );

      struct Other { std::uint64_t seed, key; };
      const std::vector<Other> others = {
        {seed, key}, {seed - 1, key}, {seed + 1, key}, {seed, key + 1}};
      for (const auto& other : others) {
        auto geometry = make_stream(other.seed, other.key, Stream::geometry);
        for (std::size_t i = 0; i < n_geometry; ++i)
          shared += weight_set.count(geometry());
      }
      // Weight streams of different campaigns are unrelated too.
      for (auto value : prefix(make_stream(seed, key + 1, Stream::weights),
                               n_weights))
        shared += weight_set.count(value);
    }
  }
  CHECK( shared == 0 );

  // The unpatched seeding (engine.seed(s) on both engines) fails this test:
  // the weight stream is the geometry stream.
  random::Engine geometry{1}, weights{1};
  CHECK( prefix(weights, n_weights) == prefix(geometry, n_weights) );
}

TEST_CASE( "impact parameter and event weights are independent" ) {
  using random::Stream;

  // In an event the impact parameter takes the first geometry value and the
  // 416 nucleons of a Pb-Pb event the first 416 weight values (both checked
  // in test_collider).  Over a bank of events, none of those weights may
  // depend on b.  The unpatched seeding made the first weight equal to b's
  // uniform, so that nucleon's weight was a function of b: with k = 1 and
  // b <= bmax/sqrt(2) its mean was about 0.3 instead of 1.
  constexpr std::size_t n = 100000, n_weights = 416;
  for (std::uint64_t key : {0u, 1u}) {
    // Running sums for the correlation of u_b with each weight position.
    double sx = 0., sxx = 0.;
    std::vector<double> sy(n_weights), syy(n_weights), sxy(n_weights);
    double sum_small_b = 0.;
    std::size_t n_small_b = 0;
    std::vector<double> ub(n), first(n), first_weight(n);
    for (std::size_t i = 0; i < n; ++i) {
      const auto seed = static_cast<std::uint64_t>(i) + 1;
      auto geometry = make_stream(seed, key, Stream::geometry);
      auto weights = make_stream(seed, key, Stream::weights);
      const auto x = canonical(geometry);
      sx += x;
      sxx += x*x;
      ub[i] = x;
      for (std::size_t k = 0; k < n_weights; ++k) {
        const auto w = canonical(weights);
        sy[k] += w;
        syy[k] += w*w;
        sxy[k] += x*w;
        if (k == 0) {
          first[i] = w;
          first_weight[i] = -std::log1p(-w);  // unit-mean gamma quantile, k = 1
        }
        if (x < .5) {
          sum_small_b += -std::log1p(-w);
          ++n_small_b;
        }
      }
    }

    const auto N = static_cast<double>(n);
    double largest = 0.;
    for (std::size_t k = 0; k < n_weights; ++k) {
      const auto cov = sxy[k]/N - (sx/N)*(sy[k]/N);
      const auto var_x = sxx/N - (sx/N)*(sx/N);
      const auto var_y = syy[k]/N - (sy[k]/N)*(sy[k]/N);
      largest = std::max(largest, std::abs(cov/std::sqrt(var_x*var_y)));
    }
    // Bonferroni over the 416 positions: P(|z| > 5.5) * 416 ~ 2e-5.
    CHECK( largest < 5.5/std::sqrt(N) );
    CHECK( largest > 0. );

    const auto bound = 5./std::sqrt(N);
    CHECK( std::abs(correlation(ub, first)) < bound );
    CHECK( std::abs(correlation(ub, first_weight)) < bound );

    // Exponential weights have unit variance; pooled over every position.
    const auto mean_small_b = sum_small_b/static_cast<double>(n_small_b);
    CHECK( std::abs(mean_small_b - 1.)
           < 5./std::sqrt(static_cast<double>(n_small_b)) );
  }

  // The same statistic under the unpatched seeding.
  double legacy_sum = 0.;
  std::size_t legacy_n = 0;
  for (std::size_t i = 0; i < 10000; ++i) {
    random::Engine geometry{static_cast<Value>(i + 1)};
    random::Engine weights{static_cast<Value>(i + 1)};
    const auto u = canonical(geometry);
    const auto v = canonical(weights);
    REQUIRE( u == v );
    if (u < .5) {
      legacy_sum += -std::log1p(-v);
      ++legacy_n;
    }
  }
  CHECK( legacy_sum/static_cast<double>(legacy_n) < .35 );
}
