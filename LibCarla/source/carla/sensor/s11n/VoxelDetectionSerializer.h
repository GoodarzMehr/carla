// Copyright (c) 2019 Computer Vision Center (CVC) at the Universitat Autonoma
// de Barcelona (UAB).
//
// This work is licensed under the terms of the MIT license.
// For a copy, see <https://opensource.org/licenses/MIT>.

#pragma once

#include "carla/Memory.h"
#include "carla/sensor/RawData.h"

#include <cstddef>
#include <cstdint>

namespace carla {
namespace sensor {

  class SensorData;

namespace s11n {

  /// The voxel detection sensor sends its grid packed: a Header, a bitmap
  /// with bit b of word w set when voxel 64 * w + b is occupied, the label
  /// of every occupied voxel in voxel order, then the (voxel index, instance
  /// ID) pairs, each two uint64. All of it is little-endian. Deserialize
  /// expands it to one label per voxel followed by the pairs, the layout
  /// clients have always received.
  class VoxelDetectionSerializer {
  public:

#pragma pack(push, 1)
    struct Header {
      uint32_t magic;
      uint32_t version;
      uint32_t size_x;
      uint32_t size_y;
      uint32_t size_z;
      uint32_t reserved;
      uint64_t num_occupied;
      uint64_t num_pairs;
    };
#pragma pack(pop)

    static_assert(sizeof(Header) % 8 == 0, "the bitmap words stay aligned");

    /// 0x89 is no label, so a payload of one label per voxel, as older
    /// servers send, never starts with it.
    static constexpr uint32_t magic = 0x4C585689u;

    static constexpr uint32_t version = 1u;

    static constexpr size_t pair_size = 2u * sizeof(uint64_t);

    static constexpr uint64_t GetNumWords(uint64_t num_voxels) {
      return num_voxels / 64u + (num_voxels % 64u != 0u ? 1u : 0u);
    }

    /// Offset of the bitmap in the payload.
    static constexpr size_t GetBitmapOffset() {
      return sizeof(Header);
    }

    /// Offset of the packed labels in the payload.
    static constexpr uint64_t GetLabelsOffset(uint64_t num_voxels) {
      return sizeof(Header) + 8u * GetNumWords(num_voxels);
    }

    /// Whether the payload of `size` bytes at `data` is packed, rather than
    /// one label per voxel from an older server.
    static bool IsPacked(const unsigned char *data, uint64_t size);

    /// Size of the packed payload of `size` bytes at `data` once expanded.
    /// Throws if the payload is too short for its header or the header is
    /// malformed.
    static uint64_t GetExpandedSize(const unsigned char *data, uint64_t size);

    /// Expands the packed payload of `size` bytes at `data` into `out`, which
    /// holds GetExpandedSize(data, size) bytes. Throws if the payload is
    /// malformed. Large grids are expanded on several threads.
    static void Expand(const unsigned char *data, uint64_t size, unsigned char *out);

    /// Expands a packed payload; one that cannot be expanded is logged and
    /// delivered empty, since an exception here would end the client.
    static SharedPtr<SensorData> Deserialize(RawData &&data);
  };

} // namespace s11n
} // namespace sensor
} // namespace carla
