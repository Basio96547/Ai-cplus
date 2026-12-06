#pragma once
// One bad photo must not fail a whole run. An embedder / classifier throws ImageRejected when ONE photo of a batch cannot be turned
// into model input (the image processor refuses it: a malformed buffer, an absurd aspect ratio); every other exception means the call
// itself failed (a model run, a device, a bad configuration) whatever the photos. run_without_rejected() is the loop that callers
// processing many files (the image index, the command line) use to skip such photos, report them, and go on with the rest.
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "io/image.h"

namespace aic::engine {

class ImageRejected : public std::runtime_error {
 public:
  // `index`: the position of the photo in the list the call was given.
  ImageRejected(size_t index, const std::string& why) : std::runtime_error(why), index_(index) {}
  size_t index() const { return index_; }

 private:
  size_t index_;
};

using FailedPhoto = std::pair<std::string, std::string>;  // name (path), reason

// Calls run(images) and, when it throws ImageRejected for photo i, takes that photo (and names[i]) out, appends {names[i], reason} to
// `failed` and calls it again with the rest, until it succeeds or nothing is left. On return `images` / `names` hold the photos
// that were run, in order, and the result belongs to them. Needs names.size() == images.size().
template <class Run>
auto run_without_rejected(std::vector<io::Image>& images, std::vector<std::string>& names, std::vector<FailedPhoto>& failed, Run&& run) -> decltype(run(images)) {
  for (;;) {
    if (images.empty()) return {};
    try {
      return run(static_cast<const std::vector<io::Image>&>(images));
    } catch (const ImageRejected& r) {
      const size_t i = r.index();
      if (i >= images.size() || names.size() != images.size()) throw;
      failed.emplace_back(names[i], r.what());
      images.erase(images.begin() + static_cast<std::ptrdiff_t>(i));
      names.erase(names.begin() + static_cast<std::ptrdiff_t>(i));
    }
  }
}

}  // namespace aic::engine
