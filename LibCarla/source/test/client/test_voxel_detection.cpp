// Copyright (c) 2026 Computer Vision Center (CVC) at the Universitat Autonoma
// de Barcelona (UAB).
//
// This work is licensed under the terms of the MIT license.
// For a copy, see <https://opensource.org/licenses/MIT>.

#include "test.h"

#include <carla/sensor/s11n/VoxelDetectionSerializer.h>

#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

using carla::sensor::s11n::VoxelDetectionSerializer;

namespace {

  struct Grid {
    uint32_t size[3];
    std::vector<unsigned char> labels;
    std::vector<uint64_t> pairs;
  };

  Grid MakeGrid(uint32_t x, uint32_t y, uint32_t z, double occupancy, uint32_t seed) {
    Grid grid{{x, y, z}, {}, {}};
    std::mt19937_64 random(seed);
    std::bernoulli_distribution occupied(occupancy);
    std::uniform_int_distribution<int> label(1, 28);
    grid.labels.resize(uint64_t(x) * y * z);
    for (uint64_t index = 0u; index < grid.labels.size(); ++index) {
      grid.labels[index] = occupied(random) ? static_cast<unsigned char>(label(random)) : 0u;
      if (grid.labels[index] == 14u) {
        grid.pairs.push_back(index);
        grid.pairs.push_back(random() & 0xFFFFu);
      }
    }
    return grid;
  }

  /// The format written the plain way, to check the client against.
  std::vector<unsigned char> Pack(const Grid &grid) {
    const uint64_t num_voxels = grid.labels.size();
    std::vector<unsigned char> packed(VoxelDetectionSerializer::GetLabelsOffset(num_voxels), 0u);
    VoxelDetectionSerializer::Header header{};
    header.magic = VoxelDetectionSerializer::magic;
    header.version = VoxelDetectionSerializer::version;
    header.size_x = grid.size[0];
    header.size_y = grid.size[1];
    header.size_z = grid.size[2];
    header.num_pairs = grid.pairs.size() / 2u;
    for (uint64_t index = 0u; index < num_voxels; ++index) {
      if (grid.labels[index] != 0u) {
        packed[VoxelDetectionSerializer::GetBitmapOffset() + index / 8u] |=
            static_cast<unsigned char>(1u << (index % 8u));
        packed.push_back(grid.labels[index]);
        ++header.num_occupied;
      }
    }
    std::memcpy(packed.data(), &header, sizeof(header));
    const auto *pairs = reinterpret_cast<const unsigned char *>(grid.pairs.data());
    packed.insert(packed.end(), pairs, pairs + 8u * grid.pairs.size());
    return packed;
  }

  std::vector<unsigned char> Expand(const std::vector<unsigned char> &packed) {
    std::vector<unsigned char> out(
        VoxelDetectionSerializer::GetExpandedSize(packed.data(), packed.size()));
    VoxelDetectionSerializer::Expand(packed.data(), packed.size(), out.data());
    return out;
  }

  void ExpectRoundTrip(const Grid &grid) {
    const auto packed = Pack(grid);
    ASSERT_TRUE(VoxelDetectionSerializer::IsPacked(packed.data(), packed.size()));
    const auto out = Expand(packed);
    ASSERT_EQ(out.size(), grid.labels.size() + 8u * grid.pairs.size());
    EXPECT_EQ(std::memcmp(out.data(), grid.labels.data(), grid.labels.size()), 0);
    EXPECT_EQ(std::memcmp(out.data() + grid.labels.size(), grid.pairs.data(), 8u * grid.pairs.size()), 0);
  }

} // namespace

TEST(voxel_detection, round_trip_small) {
  // 105 voxels: the last word is partial.
  ExpectRoundTrip(MakeGrid(3u, 5u, 7u, 0.3, 1u));
  ExpectRoundTrip(MakeGrid(4u, 4u, 4u, 1.0, 2u));
  ExpectRoundTrip(MakeGrid(4u, 4u, 4u, 0.0, 3u));
  ExpectRoundTrip(MakeGrid(1u, 1u, 1u, 1.0, 4u));
}

TEST(voxel_detection, round_trip_threaded) {
  // Past the size expanded on several threads, with a partial last word.
  ExpectRoundTrip(MakeGrid(129u, 211u, 160u, 0.05, 5u));
  ExpectRoundTrip(MakeGrid(256u, 256u, 80u, 0.5, 6u));
}

TEST(voxel_detection, empty_grid) {
  ExpectRoundTrip(MakeGrid(0u, 16u, 16u, 0.5, 7u));
}

TEST(voxel_detection, dense_payload_is_not_packed) {
  const auto grid = MakeGrid(8u, 8u, 8u, 0.5, 8u);
  EXPECT_FALSE(VoxelDetectionSerializer::IsPacked(grid.labels.data(), grid.labels.size()));
  EXPECT_FALSE(VoxelDetectionSerializer::IsPacked(grid.labels.data(), 3u));
}

TEST(voxel_detection, malformed) {
  const auto grid = MakeGrid(3u, 5u, 7u, 0.3, 9u);
  const auto packed = Pack(grid);

  auto truncated = packed;
  truncated.pop_back();
  EXPECT_THROW(Expand(truncated), std::invalid_argument);

  // A bit past the 105th voxel.
  auto past = packed;
  past[VoxelDetectionSerializer::GetBitmapOffset() + 105u / 8u] |= 1u << (105u % 8u);
  EXPECT_THROW(Expand(past), std::invalid_argument);

  // One occupied voxel fewer than the header counts.
  auto missing = packed;
  for (size_t byte = VoxelDetectionSerializer::GetBitmapOffset(); ; ++byte) {
    if (missing[byte] != 0u) {
      missing[byte] &= static_cast<unsigned char>(missing[byte] - 1u);
      break;
    }
  }
  EXPECT_THROW(Expand(missing), std::invalid_argument);

  auto version = packed;
  version[4] = 99u;
  EXPECT_THROW(Expand(version), std::invalid_argument);

  EXPECT_THROW(Expand(std::vector<unsigned char>(packed.begin(), packed.begin() + 8)), std::invalid_argument);

  // 2^64 - 1 voxels, whose word count once wrapped to 0.
  auto huge = std::vector<unsigned char>(packed.begin(), packed.begin() + sizeof(VoxelDetectionSerializer::Header));
  VoxelDetectionSerializer::Header header;
  std::memcpy(&header, huge.data(), sizeof(header));
  header.size_x = 1722007169u;
  header.size_y = 42009217u;
  header.size_z = 255u;
  header.num_occupied = 0u;
  header.num_pairs = 0u;
  std::memcpy(huge.data(), &header, sizeof(header));
  EXPECT_THROW(Expand(huge), std::invalid_argument);
}
