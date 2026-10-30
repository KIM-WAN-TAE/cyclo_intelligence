// Copyright 2026 ROBOTIS CO., LTD.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

#include "rosbag_recorder/mcap_storage_profile.hpp"

#include <filesystem>
#include <stdexcept>
#include <string>

namespace rosbag_recorder
{

rosbag2_storage::StorageOptions make_mcap_storage_options(
  const std::string & bag_uri,
  uint64_t max_cache_size,
  const std::string & profile,
  const std::string & storage_config_uri)
{
  if (bag_uri.empty()) {
    throw std::invalid_argument("MCAP bag URI must not be empty");
  }

  rosbag2_storage::StorageOptions options;
  options.uri = bag_uri;
  options.storage_id = "mcap";
  options.max_cache_size = max_cache_size;
  options.max_bagfile_size = 0;

  if (profile == PROFILE_UNCOMPRESSED) {
    options.custom_data["cyclo_mcap_storage_profile"] = profile;
    return options;
  }

  if (profile != PROFILE_ZSTD_DEFAULT_4M_CRC_V1) {
    throw std::invalid_argument("Unsupported MCAP storage profile: " + profile);
  }
  if (storage_config_uri.empty()) {
    throw std::invalid_argument(
            "MCAP Zstd profile requires mcap_storage_config_uri");
  }
  if (!std::filesystem::is_regular_file(storage_config_uri)) {
    throw std::invalid_argument(
            "MCAP storage config is not a regular file: " + storage_config_uri);
  }

  options.storage_config_uri = storage_config_uri;
  options.custom_data["cyclo_mcap_storage_profile"] = profile;
  return options;
}

}  // namespace rosbag_recorder
