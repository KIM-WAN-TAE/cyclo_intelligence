// Copyright 2026 ROBOTIS CO., LTD.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

#ifndef ROSBAG_RECORDER__MCAP_STORAGE_PROFILE_HPP_
#define ROSBAG_RECORDER__MCAP_STORAGE_PROFILE_HPP_

#include <cstdint>
#include <string>

#include <rosbag2_storage/storage_options.hpp>

namespace rosbag_recorder
{

inline constexpr char PROFILE_UNCOMPRESSED[] = "uncompressed";
inline constexpr char PROFILE_ZSTD_DEFAULT_4M_CRC_V1[] =
  "zstd_default_4m_crc_v1";

rosbag2_storage::StorageOptions make_mcap_storage_options(
  const std::string & bag_uri,
  uint64_t max_cache_size,
  const std::string & profile,
  const std::string & storage_config_uri);

}  // namespace rosbag_recorder

#endif  // ROSBAG_RECORDER__MCAP_STORAGE_PROFILE_HPP_
