// Copyright (c) 2019 Computer Vision Center (CVC) at the Universitat Autonoma
// de Barcelona (UAB).
//
// This work is licensed under the terms of the MIT license.
// For a copy, see <https://opensource.org/licenses/MIT>.

#include "carla/sensor/data/VoxelDetectionEvent.h"
#include "carla/sensor/s11n/VoxelDetectionSerializer.h"

#include "carla/BufferPool.h"
#include "carla/Exception.h"
#include "carla/Logging.h"
#include "carla/sensor/s11n/SensorHeaderSerializer.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace carla {
namespace sensor {
namespace s11n {

namespace {

  using Header = VoxelDetectionSerializer::Header;

#if defined(_MSC_VER)
  uint64_t PopCount(uint64_t word) {
    return __popcnt64(word);
  }

  uint32_t LowestBit(uint64_t word) {
    unsigned long index;
    _BitScanForward64(&index, word);
    return index;
  }
#else
  uint64_t PopCount(uint64_t word) {
    return uint64_t(__builtin_popcountll(word));
  }

  uint32_t LowestBit(uint64_t word) {
    return uint32_t(__builtin_ctzll(word));
  }
#endif

  Header ReadHeader(const unsigned char *data) {
    Header header;
    std::memcpy(&header, data, sizeof(Header));
    return header;
  }

  [[noreturn]] void ThrowMalformed(const char *what) {
    throw_exception(std::invalid_argument(std::string("VoxelDetectionSerializer: ") + what));
  }

  uint64_t GetNumVoxels(const Header &header) {
    const uint64_t plane = uint64_t(header.size_y) * header.size_z;
    if (plane != 0u && header.size_x > UINT64_MAX / plane) {
      ThrowMalformed("grid size overflows");
    }
    return plane * header.size_x;
  }

  uint64_t CountBits(const unsigned char *bitmap, uint64_t first, uint64_t last) {
    uint64_t count = 0u;
    for (uint64_t index = first; index < last; ++index) {
      uint64_t word;
      std::memcpy(&word, bitmap + 8u * index, sizeof(word));
      count += PopCount(word);
    }
    return count;
  }

  /// Writes voxels 64 * first to 64 * last of `out`, from the labels at
  /// `labels`, which start at the first occupied voxel of word `first`.
  void ExpandWords(
      const unsigned char *bitmap,
      const unsigned char *labels,
      uint64_t num_voxels,
      uint64_t first,
      uint64_t last,
      unsigned char *out) {
    for (uint64_t index = first; index < last; ++index) {
      uint64_t word;
      std::memcpy(&word, bitmap + 8u * index, sizeof(word));
      const uint64_t begin = 64u * index;
      unsigned char *voxels = out + begin;
      std::memset(voxels, 0, std::min<uint64_t>(64u, num_voxels - begin));
      while (word != 0u) {
        voxels[LowestBit(word)] = *labels++;
        word &= word - 1u;
      }
    }
  }

} // namespace

  bool VoxelDetectionSerializer::IsPacked(const unsigned char *data, uint64_t size) {
    return size >= sizeof(Header) && ReadHeader(data).magic == magic;
  }

  uint64_t VoxelDetectionSerializer::GetExpandedSize(const unsigned char *data, uint64_t size) {
    if (size < sizeof(Header)) {
      ThrowMalformed("shorter than its header");
    }
    const Header header = ReadHeader(data);
    if (header.version != version) {
      ThrowMalformed("unsupported version; update the client or the server");
    }
    const uint64_t num_voxels = GetNumVoxels(header);
    // Checked first, it bounds the sums below.
    if (GetNumWords(num_voxels) > size / 8u) {
      ThrowMalformed("size does not match the header");
    }
    if (header.num_occupied > num_voxels || header.num_pairs > num_voxels) {
      ThrowMalformed("more occupied voxels than the grid has");
    }
    const uint64_t packed_size =
        GetLabelsOffset(num_voxels) + header.num_occupied + pair_size * header.num_pairs;
    if (size != packed_size) {
      ThrowMalformed("size does not match the header");
    }
    return num_voxels + pair_size * header.num_pairs;
  }

  void VoxelDetectionSerializer::Expand(const unsigned char *data, uint64_t size, unsigned char *out) {
    GetExpandedSize(data, size);

    const Header header = ReadHeader(data);
    const uint64_t num_voxels = GetNumVoxels(header);
    const uint64_t num_words = GetNumWords(num_voxels);
    const unsigned char *bitmap = data + GetBitmapOffset();
    const unsigned char *labels = data + GetLabelsOffset(num_voxels);

    // Bits past the grid would place labels outside it.
    if (num_voxels % 64u != 0u) {
      uint64_t last;
      std::memcpy(&last, bitmap + 8u * (num_words - 1u), sizeof(last));
      if ((last >> (num_voxels % 64u)) != 0u) {
        ThrowMalformed("occupied voxels past the grid");
      }
    }

    // The words are split in parts, each expanded on its own thread from
    // its first label, which the bit counts of the parts before it give.
    const uint64_t num_parts = num_voxels < (uint64_t(1u) << 22u) ? 1u :
        std::min<uint64_t>(8u, std::max(1u, std::thread::hardware_concurrency()));

    std::vector<uint64_t> bounds(num_parts + 1u);
    std::vector<uint64_t> starts(num_parts + 1u, 0u);
    for (uint64_t part = 0u; part <= num_parts; ++part) {
      bounds[part] = num_words * part / num_parts;
    }
    for (uint64_t part = 0u; part < num_parts; ++part) {
      starts[part + 1u] = starts[part] + CountBits(bitmap, bounds[part], bounds[part + 1u]);
    }
    if (starts[num_parts] != header.num_occupied) {
      ThrowMalformed("bitmap does not match the number of occupied voxels");
    }

    const auto expand_part = [&](uint64_t part) {
      ExpandWords(bitmap, labels + starts[part], num_voxels, bounds[part], bounds[part + 1u], out);
    };

    // The parts no thread could be started for are expanded on this one.
    // Reserved first, so only starting a thread can throw once one runs.
    std::vector<std::thread> threads;
    threads.reserve(num_parts);
    uint64_t first_unstarted = 1u;
    try {
      for (; first_unstarted < num_parts; ++first_unstarted) {
        const uint64_t part = first_unstarted;
        threads.emplace_back([&expand_part, part]() { expand_part(part); });
      }
    } catch (const std::system_error &) {
    }
    for (uint64_t part = first_unstarted; part < num_parts; ++part) {
      expand_part(part);
    }
    expand_part(0u);
    for (auto &thread : threads) {
      thread.join();
    }

    std::memcpy(out + num_voxels, labels + header.num_occupied, pair_size * header.num_pairs);
  }

  SharedPtr<SensorData> VoxelDetectionSerializer::Deserialize(RawData &&data) {
    if (!IsPacked(data.data(), data.size())) {
      return SharedPtr<SensorData>(new data::VoxelDetectionEvent(std::move(data)));
    }

    // Expanded grids reuse their buffers once released, as received
    // messages do. The pool keeps as many as were ever alive at once.
    static const auto pool = std::make_shared<BufferPool>();

    constexpr auto header_size = SensorHeaderSerializer::header_offset;

    Buffer buffer = pool->Pop();
    try {
      const uint64_t expanded_size = GetExpandedSize(data.data(), data.size());
      buffer.reset(header_size + expanded_size);
      std::memcpy(buffer.data(), data.data() - header_size, header_size);
      Expand(data.data(), data.size(), buffer.data() + header_size);
    } catch (const std::exception &e) {
      log_error(e.what(), "- the frame is delivered empty");
      buffer.reset(header_size);
      std::memcpy(buffer.data(), data.data() - header_size, header_size);
    }

    return SharedPtr<SensorData>(new data::VoxelDetectionEvent(RawData(std::move(buffer))));
  }

} // namespace s11n
} // namespace sensor
} // namespace carla
