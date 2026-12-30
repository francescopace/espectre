// SPDX-License-Identifier: GPL-3.0-only
// Commercial licensing available under separate agreement; see LICENSING.md.

// Run the Native device's version comparison on the publication host.
#include "ota_version.h"

int main(int argc, char **argv) {
  if (argc != 3) return 2;
  const auto order = espectre::compare_ota_versions(argv[1], argv[2]);
  return order == espectre::OtaVersionComparison::NEWER ? 0 : 1;
}
