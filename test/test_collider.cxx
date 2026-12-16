// TRENTO: Reduced Thickness Event-by-event Nuclear Topology
// Copyright 2015 Jonah E. Bernhard, J. Scott Moreland
// MIT License

#include "../src/collider.h"

#include "catch.hpp"
#include "util.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <unordered_set>

#include "../src/hdf5_utils.h"
#include "../src/nucleon.h"
#include "../src/nucleus.h"
#include "../src/random.h"

using namespace trento;

namespace {

using Options = std::map<std::string, boost::any>;

// Options of the seeding tests: one constituent and quantile weights, as in a
// common-random-number campaign.
Options seeding_options(std::vector<std::string> projectiles, int nevents,
                        int64_t seed, int64_t first_event_id,
                        int64_t campaign_key) {
  return {
    {"number-events", nevents},
    {"quiet", false},
    {"ncoll", true},
    {"random-seed", seed},
    {"first-event-id", first_event_id},
    {"campaign-key", campaign_key},
    {"fluctuation-quantile", true},
    {"projectile", std::move(projectiles)},
    {"b-min", 0.},
    {"b-max", 3.},
    {"normalization", 1.},
    {"reduced-thickness", 0.},
    {"grid-max", 6.},
    {"grid-step", 0.2},
    {"fluctuation", 1.},
    {"cross-section", 7.},
    {"nucleon-width", 0.5},
    {"constit-width", 0.5},
    {"constit-number", 1},
    {"nucleon-min-dist", 0.},
  };
}

// Standard output of a run.
std::string run(Options options) {
  Collider collider{make_var_map(std::move(options))};
  capture_stdout capture;
  collider.run_events();
  return capture.stream.str();
}

// Output lines by event number, without the number and its padding.
std::map<int64_t, std::string> lines_by_event(const std::string& output,
                                              int64_t offset = 0) {
  std::map<int64_t, std::string> lines;
  std::istringstream stream{output};
  std::string line;
  while (std::getline(stream, line)) {
    std::istringstream fields{line};
    int64_t number;
    fields >> number >> std::ws;
    std::string rest;
    std::getline(fields, rest);
    lines[number + offset] = rest;
  }
  return lines;
}

// Number of values an engine produced since it was in state `before`.
std::size_t draws_since(random::Engine before, const random::Engine& after,
                        std::size_t limit) {
  for (std::size_t n = 0; n < limit; ++n) {
    if (before == after)
      return n;
    before();
  }
  FAIL( "the engine produced more than " << limit << " values" );
  return limit;
}

std::vector<random::Engine::result_type> prefix(random::Engine engine,
                                                std::size_t n) {
  std::vector<random::Engine::result_type> values(n);
  for (auto& value : values)
    value = engine();
  return values;
}

#ifdef TRENTO_HDF5

// N random configurations of A nucleons in a ball of radius 3 fm.
std::vector<float> random_configurations(std::mt19937_64& engine,
                                         std::size_t N, std::size_t A) {
  std::uniform_real_distribution<float> coordinate{-3.f, 3.f};
  std::vector<float> positions;
  while (positions.size() < N*A*3) {
    const auto x = coordinate(engine);
    const auto y = coordinate(engine);
    const auto z = coordinate(engine);
    if (x*x + y*y + z*z < 9.f)
      positions.insert(positions.end(), {x, y, z});
  }
  return positions;
}

// Write n configurations of A nucleons to a manual-nucleus file.
std::string write_configurations(const fs::path& path, const float* data,
                                 std::size_t n, std::size_t A) {
  auto dataspace = hdf5::make_dataspace(std::array<hsize_t, 3>{n, A, 3});
  const auto& datatype = hdf5::type<float>();
  H5::H5File file{path.string(), H5F_ACC_EXCL};
  auto dataset = file.createDataSet("configurations", datatype, dataspace);
  dataset.write(data, datatype);
  return path.string();
}

// Configurations whose nucleon positions are fixed functions of three
// uniforms each: the radius R cbrt(u) from the first, the direction from the
// other two.  Two radii R give two designs of the same draws, as the
// inverse-CDF sampler of a common-random-number campaign does.
std::vector<float> radial_design(const std::vector<double>& uniforms,
                                 double R) {
  const auto pi = std::acos(-1.);
  std::vector<float> positions;
  positions.reserve(uniforms.size());
  for (std::size_t i = 0; i + 2 < uniforms.size(); i += 3) {
    const auto r = R*std::cbrt(uniforms[i]);
    const auto cos_theta = 2.*uniforms[i + 1] - 1.;
    const auto sin_theta = std::sqrt(1. - cos_theta*cos_theta);
    const auto phi = 2.*pi*uniforms[i + 2];
    positions.push_back(static_cast<float>(r*sin_theta*std::cos(phi)));
    positions.push_back(static_cast<float>(r*sin_theta*std::sin(phi)));
    positions.push_back(static_cast<float>(r*cos_theta));
  }
  return positions;
}

// One event-id event replayed step by step with the collider's own pieces:
// after every nucleon pair, the next value of each engine, i.e. where the
// engines stand in their streams.  Also the pair decisions, the x positions
// of nucleus A and the number of values each engine produced.
struct PairTrace {
  std::vector<random::Engine::result_type> geometry, weights;
  std::vector<bool> decisions;
  std::vector<double> x;
  std::size_t n_geometry = 0, n_weights = 0;
};

// Mirrors Collider::run_events and Collider::sample_collision for event `id`,
// configuration `n` of each file.
PairTrace trace_event(const Options& options, const std::string& file_a,
                      const std::string& file_b, int64_t id, std::size_t n,
                      int64_t key) {
  const auto var_map = make_var_map(Options{options});
  const NucleonCommon common{var_map};
  auto nucleus_a = Nucleus::create(file_a);
  auto nucleus_b = Nucleus::create(file_b);
  const auto bmin = var_map["b-min"].as<double>();
  const auto bmax = var_map["b-max"].as<double>();

  random::seed_engines(static_cast<std::uint64_t>(id + 1),
                       static_cast<std::uint64_t>(key));
  const auto geometry_start = random::engine;
  const auto weights_start = random::engine2;
  common.reset_distributions();
  nucleus_a->set_config_index(n);
  nucleus_b->set_config_index(n);
  const auto ra = nucleus_a->config_radius(n);
  const auto rb = nucleus_b->config_radius(n);
  const auto asymmetry = ra/(ra + rb);

  const auto b = std::sqrt(bmin*bmin
                           + (bmax*bmax - bmin*bmin)*random::canonical<double>());
  nucleus_a->sample_nucleons(asymmetry*b);
  nucleus_b->sample_nucleons((asymmetry - 1.)*b);

  PairTrace trace;
  for (auto&& A : *nucleus_a) {
    for (auto&& B : *nucleus_b) {
      trace.decisions.push_back(common.participate(A, B));
      auto geometry = random::engine;
      auto weights = random::engine2;
      trace.geometry.push_back(geometry());
      trace.weights.push_back(weights());
    }
  }
  for (const auto& nucleon : *nucleus_a)
    trace.x.push_back(nucleon.x());
  trace.n_geometry = draws_since(geometry_start, random::engine, 1000000);
  trace.n_weights = draws_since(weights_start, random::engine2, 1000000);
  return trace;
}

#endif  // TRENTO_HDF5

}  // unnamed namespace

TEST_CASE( "collider" ) {
  constexpr auto N = 5;

  auto var_map = make_var_map({
    {"number-events", N},
    {"quiet", false},
    {"ncoll", false},
    {"random-seed", static_cast<int64_t>(3)},
    {"projectile", std::vector<std::string>{"Pb", "Pb"}},
    {"b-min", 0.},
    {"b-max", -1.},
    {"normalization", 1.},
    {"reduced-thickness", 0.},
    {"grid-max", 9.},
    {"grid-step", 0.3},
    {"fluctuation", 1.},
    {"cross-section", 6.4},
    {"nucleon-width", 0.5},
    {"constit-width", 0.5},
    {"constit-number", 1},
    {"nucleon-min-dist", 0.},
    {"fluctuation-quantile", false},
    {"first-event-id", static_cast<int64_t>(-1)},
    {"campaign-key", static_cast<int64_t>(0)},
  });

  std::vector<int> nevent, npart;
  std::vector<double> impact, mult;

  // run collider normally and save output
  {
    capture_stdout capture;

    Collider collider{var_map};
    collider.run_events();

    std::string line;
    while (std::getline(capture.stream, line)) {
      nevent.push_back(0);
      impact.push_back(0);
      npart.push_back(0);
      mult.push_back(0);
      std::istringstream(line) >> nevent.back()
                               >> impact.back()
                               >> npart.back()
                               >> mult.back();
    }
  }

  // Each proposal draws b once, and stdout omits proposals without
  // participants (the HDF5 output keeps them), so the event numbers are an
  // increasing subset of 0, ..., N-1.
  REQUIRE( !nevent.empty() );
  CHECK( std::is_sorted(nevent.cbegin(), nevent.cend()) );
  CHECK( std::adjacent_find(nevent.cbegin(), nevent.cend()) == nevent.cend() );
  CHECK( nevent.front() >= 0 );
  CHECK( nevent.back() < N );

  // verify impact parameters are within min-bias range
  auto impact_max = 2*Nucleus::create("Pb")->radius() + 6*.5;
  CHECK( std::all_of(impact.cbegin(), impact.cend(),
    [impact_max](double b) { return b >= 0. && b <= impact_max; }) );

  // verify all events have at least 2 participants and at most 416 for PbPb
  CHECK( std::all_of(npart.cbegin(), npart.cend(),
    [](int n) { return n >= 2 && n <= 416; }) );

  // nonzero multiplicity
  CHECK( std::all_of(mult.cbegin(), mult.cend(),
    [](double m) { return m > 0.; }) );
}

TEST_CASE( "fixed impact parameter" ) {
  constexpr auto N = 5;
  constexpr auto bfixed = 4.;

  auto var_map = make_var_map({
    {"number-events", N},
    {"quiet", false},
    {"ncoll", false},
    {"random-seed", static_cast<int64_t>(-1)},
    {"projectile", std::vector<std::string>{"Au", "Au"}},
    {"b-min", bfixed},
    {"b-max", bfixed},
    {"normalization", 1.},
    {"reduced-thickness", 0.},
    {"grid-max", 9.},
    {"grid-step", 0.3},
    {"fluctuation", 1.},
    {"cross-section", 6.4},
    {"nucleon-width", 0.5},
    {"constit-width", 0.5},
    {"constit-number", 1},
    {"nucleon-min-dist", 0.2},
    {"fluctuation-quantile", false},
    {"first-event-id", static_cast<int64_t>(-1)},
    {"campaign-key", static_cast<int64_t>(0)},
  });

  std::vector<double> impact;

  {
    Collider collider{var_map};

    capture_stdout capture;
    collider.run_events();

    std::string line;
    while (std::getline(capture.stream, line)) {
      double x;
      std::istringstream(line) >> x >> x;
      impact.push_back(x);
    }
  }

  // all events have the specified impact parameter
  CHECK( std::all_of(impact.cbegin(), impact.cend(),
    [&bfixed](double b) { return b == Approx(bfixed); }) );
}

TEST_CASE( "random seed" ) {
  std::vector<std::string> output(5);

const auto seed = static_cast<int64_t>(std::random_device{}());

  // run several collider batches with the same seed
  std::generate(output.begin(), output.end(),
      [&seed]() {
      Collider collider{make_var_map({
        {"number-events", 3},
        {"quiet", false},
        {"ncoll", false},
        {"random-seed", seed},
        {"projectile", std::vector<std::string>{"p", "U"}},
        {"b-min", 0.},
        {"b-max", -1.},
        {"normalization", 1.},
        {"reduced-thickness", 0.},
        {"grid-max", 9.},
        {"grid-step", 0.3},
        {"fluctuation", 1.},
        {"cross-section", 6.4},
        {"nucleon-width", 0.5},
        {"constit-width", 0.5},
        {"constit-number", 1},
        {"nucleon-min-dist", 0.4},
        {"fluctuation-quantile", false},
        {"first-event-id", static_cast<int64_t>(-1)},
        {"campaign-key", static_cast<int64_t>(0)},
      })};

      capture_stdout capture;
      collider.run_events();

      return capture.stream.str();
    });

  // all collider batches are identical
  CHECK( std::all_of(output.cbegin(), output.cend(),
    [&output](const std::string& s) { return s == output.front(); }) );
}

TEST_CASE( "binary collisions" ) {
  constexpr auto N = 20;

  auto var_map = make_var_map({
    {"number-events", N},
    {"quiet", false},
    {"ncoll", true},
    {"random-seed", static_cast<int64_t>(1)},
    {"projectile", std::vector<std::string>{"p", "p"}},
    {"b-min", 0.},
    {"b-max", .5},
    {"normalization", 1.},
    {"reduced-thickness", 0.},
    {"grid-max", 3.},
    {"grid-step", 0.2},
    {"fluctuation", 1.},
    {"cross-section", 6.4},
    {"nucleon-width", 0.5},
    {"constit-width", 0.5},
    {"constit-number", 1},
    {"nucleon-min-dist", 0.},
    {"fluctuation-quantile", false},
    {"first-event-id", static_cast<int64_t>(-1)},
    {"campaign-key", static_cast<int64_t>(0)},
  });

  std::vector<int> nevent, npart, ncoll;
  std::vector<double> impact, mult;

  // run collider normally and save output
  {
    capture_stdout capture;

    Collider collider{var_map};
    collider.run_events();

    std::string line;
    while (std::getline(capture.stream, line)) {
      nevent.push_back(0);
      impact.push_back(0);
      npart.push_back(0);
      ncoll.push_back(0);
      std::istringstream(line) >> nevent.back()
                               >> impact.back()
                               >> npart.back()
                               >> ncoll.back();
    }
  }

  // Each proposal draws b once and stdout omits proposals without
  // participants; with b <= 0.5 fm most p-p proposals collide.  Every printed
  // event has two participants and one binary collision.
  REQUIRE( !npart.empty() );
  CHECK( npart == std::vector<int>(npart.size(), 2) );
  CHECK( ncoll == std::vector<int>(ncoll.size(), 1) );

}

TEST_CASE( "event streams share no values" ) {
  // Run Pb-Pb events and count the values each engine produced.  The weight
  // engine draws one uniform per nucleon; none of them may be a geometry
  // value of the same event.
  Collider collider{make_var_map(
    seeding_options({"Pb", "Pb"}, 1, -1, -1, 0))};

  auto run_one = [&collider]() {
    const auto geometry = random::engine;
    const auto weights = random::engine2;
    {
      capture_stdout capture;
      collider.run_events();
    }
    const auto n_geometry = draws_since(geometry, random::engine, 100000);
    const auto n_weights = draws_since(weights, random::engine2, 100000);
    return std::make_tuple(prefix(geometry, n_geometry),
                           prefix(weights, n_weights));
  };

  for (std::uint64_t seed : {1u, 2u, 1000u}) {
    random::seed_engines(seed, 0);
    std::vector<random::Engine::result_type> geometry, weights;
    std::tie(geometry, weights) = run_one();

    CHECK( weights.size() == 416 );
    CHECK( geometry.size() > 208*208 );  // one pair decision per pair

    const std::unordered_set<random::Engine::result_type> used(
      weights.begin(), weights.end());
    std::size_t shared = 0;
    for (auto value : geometry)
      shared += used.count(value);
    CHECK( shared == 0 );
  }

  // The unpatched seeding, for comparison: the 416 weights are geometry
  // values #0 to #415 of the same event.
  random::engine.seed(1);
  random::engine2.seed(1);
  std::vector<random::Engine::result_type> geometry, weights;
  std::tie(geometry, weights) = run_one();
  REQUIRE( weights.size() == 416 );
  REQUIRE( geometry.size() > 416 );
  CHECK( weights == std::vector<random::Engine::result_type>(
           geometry.begin(), geometry.begin() + 416) );
}

TEST_CASE( "campaign key needs an explicit seed" ) {
  auto make = [](int64_t seed, int64_t first_event_id, int64_t key) {
    Collider collider{make_var_map(
      seeding_options({"p", "p"}, 1, seed, first_event_id, key))};
  };
  CHECK_THROWS_AS( make(-1, -1, 3), std::invalid_argument );
  CHECK_THROWS_AS( make(5, -1, -1), std::invalid_argument );
  CHECK_NOTHROW( make(5, -1, 3) );
  CHECK_NOTHROW( make(-1, -1, 0) );
}

TEST_CASE( "campaign key selects the streams" ) {
  const auto a = run(seeding_options({"Pb", "Pb"}, 3, 11, -1, 0));
  const auto b = run(seeding_options({"Pb", "Pb"}, 3, 11, -1, 1));
  CHECK( run(seeding_options({"Pb", "Pb"}, 3, 11, -1, 1)) == b );
  CHECK( a != b );
}

#ifdef TRENTO_HDF5

TEST_CASE( "event-id mode matches single-event runs" ) {
  constexpr std::size_t N = 4, A = 30;
  constexpr int64_t first = 1000, key = 7;

  // Two files of N random configurations, and one file per configuration.
  temporary_path directory;
  fs::create_directory(directory.path);
  auto write = [&directory](const std::string& name, const float* data,
                            std::size_t n) {
    return write_configurations(directory.path / name, data, n, A);
  };

  std::mt19937_64 configuration_engine{2026};
  const auto positions_a = random_configurations(configuration_engine, N, A);
  const auto positions_b = random_configurations(configuration_engine, N, A);
  const auto batch_a = write("a.h5", positions_a.data(), N);
  const auto batch_b = write("b.h5", positions_b.data(), N);
  std::vector<std::string> single_a, single_b;
  for (std::size_t n = 0; n < N; ++n) {
    single_a.push_back(write("a" + std::to_string(n) + ".h5",
                             positions_a.data() + n*A*3, 1));
    single_b.push_back(write("b" + std::to_string(n) + ".h5",
                             positions_b.data() + n*A*3, 1));
  }

  // Warm the cross-section cache, which stores fewer digits than a cold
  // calibration computes, so every compared run reads the same value.
  run(seeding_options({single_a[0], single_b[0]}, 1, 1, -1, 0));

  const auto batch = lines_by_event(
    run(seeding_options({batch_a, batch_b}, N, -1, first, key)));
  REQUIRE( batch.size() == N );

  std::map<int64_t, std::string> singles;
  for (std::size_t n = 0; n < N; ++n) {
    const auto id = first + static_cast<int64_t>(n);
    const auto single = lines_by_event(
      run(seeding_options({single_a[n], single_b[n]}, 1, id + 1, -1, key)),
      id);
    singles.insert(single.begin(), single.end());
  }
  CHECK( batch == singles );

  // Another campaign key gives other events at the same ids.
  const auto other = lines_by_event(
    run(seeding_options({batch_a, batch_b}, N, -1, first, key + 1)));
  for (const auto& event : other) {
    REQUIRE( batch.count(event.first) == 1 );
    CHECK( batch.at(event.first) != event.second );
  }
}

TEST_CASE( "rejected proposals are kept in the HDF5 output" ) {
  // Event-id mode with a wide impact-parameter range: many proposals have no
  // participants.  Stdout omits them; the HDF5 output keeps every proposal,
  // with npart = 0 and no ncoll attribute (it is written only when nonzero).
  constexpr std::size_t N = 20, A = 30;
  constexpr int64_t first = 300;

  temporary_path directory;
  fs::create_directory(directory.path);
  std::mt19937_64 configuration_engine{7};
  const auto positions_a = random_configurations(configuration_engine, N, A);
  const auto positions_b = random_configurations(configuration_engine, N, A);
  const auto file_a = write_configurations(
    directory.path / "a.h5", positions_a.data(), N, A);
  const auto file_b = write_configurations(
    directory.path / "b.h5", positions_b.data(), N, A);
  const auto output = directory.path / "events.hdf5";

  auto options = seeding_options({file_a, file_b}, N, -1, first, 0);
  options["b-max"] = 12.;
  options["output"] = output;
  const auto printed = lines_by_event(run(options));

  H5::H5File file{output.string(), H5F_ACC_RDONLY};
  REQUIRE( file.getNumObjs() == N );

  std::size_t rejected = 0;
  for (std::size_t n = 0; n < N; ++n) {
    const auto id = first + static_cast<int64_t>(n);
    auto dataset = file.openDataSet("event_" + std::to_string(id));
    int npart;
    double b;
    dataset.openAttribute("npart").read(H5::PredType::NATIVE_INT, &npart);
    dataset.openAttribute("b").read(H5::PredType::NATIVE_DOUBLE, &b);
    CHECK( b >= 0. );
    CHECK( b <= 12. );
    CHECK( dataset.attrExists("ncoll") == (npart > 0) );
    CHECK( (printed.count(id) == 1) == (npart > 0) );
    if (npart == 0) {
      ++rejected;
    } else {
      double printed_b;
      std::istringstream{printed.at(id)} >> printed_b;
      CHECK( printed_b == Approx(b).epsilon(1e-9) );
    }
  }
  CHECK( rejected > 0 );
  CHECK( rejected < N );
}

TEST_CASE( "pair variates are the same across radial designs" ) {
  // Two designs that differ only in the radial map of the same uniforms.  At
  // a fixed event id, every nucleon pair must draw the same collision variate
  // at both designs, whatever the pair decisions are: after every pair, both
  // engines stand at the same point of their streams.
  constexpr std::size_t N = 3, A = 208;
  constexpr int64_t first = 500, key = 2;
  const std::array<double, 2> radii = {{6.6, 6.9}};

  temporary_path directory;
  fs::create_directory(directory.path);
  std::mt19937_64 configuration_engine{11};
  std::uniform_real_distribution<double> uniform{0., 1.};
  std::vector<double> uniforms_a(N*A*3), uniforms_b(N*A*3);
  for (auto& u : uniforms_a)
    u = uniform(configuration_engine);
  for (auto& u : uniforms_b)
    u = uniform(configuration_engine);

  std::array<std::pair<std::string, std::string>, 2> files;
  for (std::size_t d = 0; d < 2; ++d) {
    const auto a = radial_design(uniforms_a, radii[d]);
    const auto b = radial_design(uniforms_b, radii[d]);
    const auto tag = std::to_string(d);
    files[d] = {
      write_configurations(directory.path / ("a" + tag + ".h5"), a.data(), N, A),
      write_configurations(directory.path / ("b" + tag + ".h5"), b.data(), N, A)};
  }
  auto options = [&files](std::size_t d, int nevents) {
    auto result = seeding_options({files[d].first, files[d].second}, nevents,
                                  -1, first, key);
    result["b-max"] = 10.;
    result["grid-max"] = 15.;
    return result;
  };
  // Warm the cross-section cache, so every collider and replica below reads
  // the same calibrated value.
  run(options(0, 1));

  for (std::size_t n = 0; n < N; ++n) {
    const auto id = first + static_cast<int64_t>(n);
    std::array<PairTrace, 2> traces;
    for (std::size_t d = 0; d < 2; ++d)
      traces[d] = trace_event(options(d, 1), files[d].first, files[d].second,
                              id, n, key);
    const auto& t0 = traces[0];
    const auto& t1 = traces[1];

    REQUIRE( t0.geometry.size() == A*A );
    REQUIRE( t1.geometry.size() == A*A );
    CHECK( t0.geometry == t1.geometry );
    CHECK( t0.weights == t1.weights );
    CHECK( t0.n_geometry == t1.n_geometry );
    CHECK( t0.n_weights == 2*A );
    CHECK( t1.n_weights == 2*A );

    // The designs are different events: the positions differ, and so do
    // some pair decisions.
    CHECK( t0.x != t1.x );
    std::size_t participating = 0, changed = 0;
    for (std::size_t i = 0; i < A*A; ++i) {
      if (t0.decisions[i]) ++participating;
      if (t0.decisions[i] != t1.decisions[i]) ++changed;
    }
    CHECK( participating > 0 );
    CHECK( changed > 0 );

    // The collider itself draws as many values as the replica.  Event n is
    // the last of a run of n + 1 events, so the engines end where it ended.
    for (std::size_t d = 0; d < 2; ++d) {
      run(options(d, static_cast<int>(n + 1)));
      random::Engine geometry, weights;
      random::seed_stream(geometry, static_cast<std::uint64_t>(id + 1),
                          key, random::Stream::geometry);
      random::seed_stream(weights, static_cast<std::uint64_t>(id + 1),
                          key, random::Stream::weights);
      CHECK( draws_since(geometry, random::engine, 1000000)
             == traces[d].n_geometry );
      CHECK( draws_since(weights, random::engine2, 1000000)
             == traces[d].n_weights );
    }
  }
}

TEST_CASE( "event impact parameters come from the event's geometry stream" ) {
  // Event id takes its impact parameter from the first value of its geometry
  // stream, and its 416 nucleon weights from the start of its weight stream
  // ("event streams share no values").  With the stream independence tested
  // in test_random, b and the weights of an event are independent.
  constexpr std::size_t N = 6, A = 208;
  constexpr int64_t first = 40, key = 5;
  constexpr double bmin = 2., bmax = 14.;

  temporary_path directory;
  fs::create_directory(directory.path);
  std::mt19937_64 configuration_engine{5};
  std::uniform_real_distribution<double> uniform{0., 1.};
  std::vector<double> uniforms(2*N*A*3);
  for (auto& u : uniforms)
    u = uniform(configuration_engine);
  const auto positions = radial_design(uniforms, 6.7);
  const auto file_a = write_configurations(
    directory.path / "a.h5", positions.data(), N, A);
  const auto file_b = write_configurations(
    directory.path / "b.h5", positions.data() + N*A*3, N, A);
  const auto output = directory.path / "events.hdf5";

  auto options = seeding_options({file_a, file_b}, N, -1, first, key);
  options["b-min"] = bmin;
  options["b-max"] = bmax;
  options["grid-max"] = 15.;
  options["output"] = output;
  run(options);

  // The weight engine ends 416 values into the last event's weight stream.
  random::Engine weights;
  random::seed_stream(weights, static_cast<std::uint64_t>(first + N),
                      key, random::Stream::weights);
  CHECK( draws_since(weights, random::engine2, 100000) == 2*A );

  H5::H5File file{output.string(), H5F_ACC_RDONLY};
  REQUIRE( file.getNumObjs() == N );
  for (std::size_t n = 0; n < N; ++n) {
    const auto id = first + static_cast<int64_t>(n);
    double b;
    file.openDataSet("event_" + std::to_string(id))
      .openAttribute("b").read(H5::PredType::NATIVE_DOUBLE, &b);
    random::Engine geometry;
    random::seed_stream(geometry, static_cast<std::uint64_t>(id + 1),
                        key, random::Stream::geometry);
    const auto u = std::generate_canonical
      <double, std::numeric_limits<double>::digits>(geometry);
    CHECK( b == Approx(std::sqrt(bmin*bmin + (bmax*bmax - bmin*bmin)*u))
                  .epsilon(1e-14) );
  }
}

#endif  // TRENTO_HDF5
