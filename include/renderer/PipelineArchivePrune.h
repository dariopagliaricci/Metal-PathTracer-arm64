#pragma once

// Pruning of the compiled-pipeline cache (~/Library/Caches/MetalPathTracer/PipelineArchives).
//
// Each archive file is named by the hash of the shader source (Pipelines.mm, BinaryArchivePathForSource):
//   pathtracer_<16 hex>[_source][_integrate<N>].metallibarchive
// plus the temporary files a writer renames into place (<archive>.<pid>.tmp). Every shader edit on every branch adds
// a new set, so without pruning the folder grows without limit.
//
// "Used": the files of one shader-source hash form a family. A run that initializes its pipelines from a hash sets
// the modification time of every file of that family to now (MarkPipelineArchivesUsed). A read does not change the
// modification time and the access time is not reliable on APFS, so the mark is explicit. Builds that predate this
// mark also refresh it in effect: they rewrite the family's main archive at the end of every initialization.
// A family whose newest file is older than the age limit was not used for that long and is deleted whole.
//
// Safety:
// - The family of the running binary's hash is never deleted, whatever its age (both libraries, base and source
//   feature, share the hash: the source library differs only by a compile-time define and a file-name suffix).
// - Only names that match the pattern above are touched; any other file in the folder stays.
// - Parallel runs: a file is checked again just before it is deleted, and a family that another run marked or wrote
//   in the meantime is kept. A file that another run deleted first is not counted. A run that loses an archive in the
//   remaining window compiles that pipeline again and writes a new archive; it never reads a wrong one.

#include <dirent.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <ctime>
#include <map>
#include <string>
#include <vector>

namespace PathTracer {

constexpr int kPipelineArchiveMaxAgeDays = 14;

// True when `name` is a pipeline archive (or its temporary file); `hash` receives its shader-source hash.
inline bool ParsePipelineArchiveName(const std::string& name, uint64_t& hash) {
    static const std::string kPrefix = "pathtracer_";
    static const std::string kExtension = ".metallibarchive";
    if (name.compare(0, kPrefix.size(), kPrefix) != 0 || name.size() < kPrefix.size() + 16 + kExtension.size()) {
        return false;
    }
    uint64_t value = 0;
    for (size_t i = kPrefix.size(); i < kPrefix.size() + 16; ++i) {
        const char c = name[i];
        const int digit = (c >= '0' && c <= '9') ? c - '0' : (c >= 'a' && c <= 'f') ? c - 'a' + 10 : -1;
        if (digit < 0) {
            return false;
        }
        value = (value << 4) | static_cast<uint64_t>(digit);
    }
    size_t pos = kPrefix.size() + 16;
    auto consume = [&](const std::string& token) {
        if (name.compare(pos, token.size(), token) == 0) {
            pos += token.size();
            return true;
        }
        return false;
    };
    auto consumeDigits = [&]() {
        const size_t start = pos;
        while (pos < name.size() && name[pos] >= '0' && name[pos] <= '9') {
            ++pos;
        }
        return pos > start;
    };
    consume("_source");
    if (consume("_integrate") && !consumeDigits()) {
        return false;
    }
    if (!consume(kExtension)) {
        return false;
    }
    if (pos < name.size()) {
        if (!consume(".") || !consumeDigits() || !consume(".tmp") || pos != name.size()) {
            return false;
        }
    }
    hash = value;
    return true;
}

namespace PipelineArchivePruneDetail {

struct ArchiveFile {
    std::string path;
    uint64_t bytes = 0;
};

struct Family {
    time_t newest = 0;
    std::vector<ArchiveFile> files;
};

// Archive files of `directory` grouped by hash. Regular files only; links and other names are skipped. When the
// folder cannot be read, returns no family and sets `openError` to the errno of opendir (0 otherwise).
inline std::map<uint64_t, Family> ScanFamilies(const std::string& directory, int& openError) {
    std::map<uint64_t, Family> families;
    openError = 0;
    DIR* dir = opendir(directory.c_str());
    if (!dir) {
        openError = errno;
        return families;
    }
    while (dirent* entry = readdir(dir)) {
        uint64_t hash = 0;
        if (!ParsePipelineArchiveName(entry->d_name, hash)) {
            continue;
        }
        const std::string path = directory + "/" + entry->d_name;
        struct stat info {};
        if (lstat(path.c_str(), &info) != 0 || !S_ISREG(info.st_mode)) {
            continue;
        }
        Family& family = families[hash];
        if (family.files.empty() || info.st_mtime > family.newest) {
            family.newest = info.st_mtime;
        }
        family.files.push_back({path, static_cast<uint64_t>(info.st_size)});
    }
    closedir(dir);
    return families;
}

}  // namespace PipelineArchivePruneDetail

struct PipelineArchiveMarkResult {
    size_t found = 0;      // files of the family in the folder
    size_t marked = 0;     // files whose modification time was set to now
    int openError = 0;     // errno of opendir when the folder could not be read
    int markError = 0;     // errno of the first utimes that failed
};

// Marks the family of `hash` as used now. A file that is not marked (markError) can be pruned by another build's
// run while this one uses it.
inline PipelineArchiveMarkResult MarkPipelineArchivesUsed(const std::string& directory, uint64_t hash) {
    PipelineArchiveMarkResult result;
    const auto families = PipelineArchivePruneDetail::ScanFamilies(directory, result.openError);
    const auto it = families.find(hash);
    if (it == families.end()) {
        return result;
    }
    for (const auto& file : it->second.files) {
        ++result.found;
        if (utimes(file.path.c_str(), nullptr) == 0) {
            ++result.marked;
        } else if (result.markError == 0) {
            result.markError = errno;
        }
    }
    return result;
}

struct PipelineArchivePruneResult {
    size_t removedFiles = 0;
    uint64_t removedBytes = 0;
    size_t removedFamilies = 0;
    size_t keptFiles = 0;
    uint64_t keptBytes = 0;
    size_t failedFiles = 0;      // a delete that failed for another reason than "already gone"
    size_t raceKeptFamilies = 0;  // old at the scan, marked or written by another run before the delete
    int openError = 0;            // errno of opendir when the folder could not be read: nothing was scanned
};

// Deletes every family other than `keepHash` whose newest file is older than `maxAgeSeconds` at time `now`.
inline PipelineArchivePruneResult PrunePipelineArchives(const std::string& directory, uint64_t keepHash, time_t now,
                                                        time_t maxAgeSeconds) {
    PipelineArchivePruneResult result;
    const time_t cutoff = now - maxAgeSeconds;
    const auto families = PipelineArchivePruneDetail::ScanFamilies(directory, result.openError);
    for (const auto& [hash, family] : families) {
        const bool old = hash != keepHash && family.newest < cutoff;
        size_t index = 0;
        bool removedAny = false;
        if (old) {
            for (; index < family.files.size(); ++index) {
                const auto& file = family.files[index];
                struct stat info {};
                if (lstat(file.path.c_str(), &info) != 0) {
                    continue;  // already gone (another run pruned it)
                }
                if (info.st_mtime >= cutoff) {
                    ++result.raceKeptFamilies;
                    break;  // another run marked or wrote this family: keep the rest of it
                }
                if (unlink(file.path.c_str()) == 0) {
                    ++result.removedFiles;
                    result.removedBytes += static_cast<uint64_t>(info.st_size);
                    removedAny = true;
                } else if (errno != ENOENT) {
                    ++result.failedFiles;
                    result.keptFiles += 1;
                    result.keptBytes += static_cast<uint64_t>(info.st_size);
                }
            }
            if (removedAny) {
                ++result.removedFamilies;
            }
        }
        for (; index < family.files.size(); ++index) {
            ++result.keptFiles;
            result.keptBytes += family.files[index].bytes;
        }
    }
    return result;
}

}  // namespace PathTracer
