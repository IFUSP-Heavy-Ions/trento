// TRENTO: Reduced Thickness Event-by-event Nuclear Topology
// Copyright 2015 Jonah E. Bernhard, J. Scott Moreland
// MIT License

#include "random.h"


namespace trento { namespace random {

// Seed random number generator from hardware device.
Engine engine{std::random_device{}()};
Engine2 engine2{std::random_device{}()};

void seed_stream(Engine& engine, std::uint64_t seed,
                 std::uint64_t campaign_key, Stream stream) {
  std::seed_seq sequence{
    seed_tag,
    seed_scheme_version,
    static_cast<std::uint32_t>(campaign_key & 0xffffffffu),
    static_cast<std::uint32_t>(campaign_key >> 32),
    static_cast<std::uint32_t>(seed & 0xffffffffu),
    static_cast<std::uint32_t>(seed >> 32),
    static_cast<std::uint32_t>(stream)
  };
  engine.seed(sequence);
}

void seed_engines(std::uint64_t seed, std::uint64_t campaign_key) {
  seed_stream(engine, seed, campaign_key, Stream::geometry);
  seed_stream(engine2, seed, campaign_key, Stream::weights);
}

}}  // namespace trento::random
