// Copyright 2026 ROBOTIS CO., LTD.
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <string>

#include "rosbag_recorder/mcap_storage_profile.hpp"

namespace
{

TEST(McapStorageProfile, BuildsExplicitUncompressedRollback)
{
  const auto options = rosbag_recorder::make_mcap_storage_options(
    "/tmp/test_uncompressed", 1234, rosbag_recorder::PROFILE_UNCOMPRESSED,
    "/ignored/config.yaml");

  EXPECT_EQ(options.uri, "/tmp/test_uncompressed");
  EXPECT_EQ(options.storage_id, "mcap");
  EXPECT_EQ(options.max_cache_size, 1234u);
  EXPECT_TRUE(options.storage_config_uri.empty());
  EXPECT_EQ(
    options.custom_data.at("cyclo_mcap_storage_profile"),
    rosbag_recorder::PROFILE_UNCOMPRESSED);
}

TEST(McapStorageProfile, BuildsVersionedZstdProfile)
{
  const auto config_path =
    std::filesystem::temp_directory_path() / "mcap_zstd_profile_test.yaml";
  {
    std::ofstream stream(config_path);
    stream << "compression: Zstd\n";
  }

  const auto options = rosbag_recorder::make_mcap_storage_options(
    "/tmp/test_zstd", 5678,
    rosbag_recorder::PROFILE_ZSTD_DEFAULT_4M_CRC_V1,
    config_path.string());

  EXPECT_EQ(options.storage_config_uri, config_path.string());
  EXPECT_EQ(
    options.custom_data.at("cyclo_mcap_storage_profile"),
    rosbag_recorder::PROFILE_ZSTD_DEFAULT_4M_CRC_V1);
  std::filesystem::remove(config_path);
}

TEST(McapStorageProfile, RejectsUnknownProfile)
{
  EXPECT_THROW(
    rosbag_recorder::make_mcap_storage_options(
      "/tmp/test_unknown", 0, "zstd_mystery", ""),
    std::invalid_argument);
}

TEST(McapStorageProfile, RejectsMissingZstdConfig)
{
  EXPECT_THROW(
    rosbag_recorder::make_mcap_storage_options(
      "/tmp/test_missing", 0,
      rosbag_recorder::PROFILE_ZSTD_DEFAULT_4M_CRC_V1,
      "/tmp/definitely_missing_mcap_profile.yaml"),
    std::invalid_argument);
}

}  // namespace
