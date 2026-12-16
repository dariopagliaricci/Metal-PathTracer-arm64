// CTest pipeline_archive_prune: the compiled-pipeline cache prune (include/renderer/PipelineArchivePrune.h).
// Builds a cache folder under the given work directory, with archive families of known ages, and checks that the
// prune deletes exactly the families no run used for the age limit, keeps this build's family at any age, keeps
// files that are not archives, and that the mark sets a family's modification time to now.
// Usage: PipelineArchivePruneTest <work directory>

#include "renderer/PipelineArchivePrune.h"

#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <ctime>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void Check(bool condition, const std::string& what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++g_failures;
    }
}

bool Exists(const std::string& path) {
    struct stat info {};
    return lstat(path.c_str(), &info) == 0;
}

time_t ModificationTime(const std::string& path) {
    struct stat info {};
    return lstat(path.c_str(), &info) == 0 ? info.st_mtime : 0;
}

void WriteFile(const std::string& path, size_t bytes, time_t mtime) {
    FILE* file = std::fopen(path.c_str(), "wb");
    if (!file) {
        std::fprintf(stderr, "cannot create %s\n", path.c_str());
        ++g_failures;
        return;
    }
    std::vector<char> data(bytes, 'x');
    std::fwrite(data.data(), 1, data.size(), file);
    std::fclose(file);
    struct timeval times[2] = {{mtime, 0}, {mtime, 0}};
    utimes(path.c_str(), times);
}

void ParseTests() {
    uint64_t hash = 0;
    Check(PathTracer::ParsePipelineArchiveName("pathtracer_011d89675b704138.metallibarchive", hash) &&
              hash == 0x011d89675b704138ull, "main archive name");
    Check(PathTracer::ParsePipelineArchiveName("pathtracer_011d89675b704138_source.metallibarchive", hash),
          "source library name");
    Check(PathTracer::ParsePipelineArchiveName("pathtracer_011d89675b704138_integrate3.metallibarchive", hash),
          "integrate variant name");
    Check(PathTracer::ParsePipelineArchiveName("pathtracer_011d89675b704138_source_integrate6.metallibarchive",
                                               hash), "source integrate variant name");
    Check(PathTracer::ParsePipelineArchiveName("pathtracer_011d89675b704138_integrate0.metallibarchive.4242.tmp",
                                               hash), "temporary file name");
    const char* rejected[] = {
        "pathtracer_011D89675B704138.metallibarchive",       // upper-case hex
        "pathtracer_011d89675b70413.metallibarchive",        // 15 digits
        "pathtracer_011d89675b704138.metallib",              // other extension
        "pathtracer_011d89675b704138_integrate.metallibarchive",
        "pathtracer_011d89675b704138.metallibarchive.tmp",   // no pid
        "pathtracer_011d89675b704138.metallibarchive.42.tmpx",
        "pathtracer_011d89675b704138_other.metallibarchive",
        "notes.txt",
    };
    for (const char* name : rejected) {
        Check(!PathTracer::ParsePipelineArchiveName(name, hash), std::string("rejects ") + name);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: PipelineArchivePruneTest <work directory>\n");
        return 2;
    }
    ParseTests();

    const std::string dir = std::string(argv[1]) + "/pipeline_archive_prune_test";
    mkdir(dir.c_str(), 0755);
    // Leftovers of an earlier run of this test are replaced: every file below is rewritten, and the deleted
    // family is checked by name.
    const time_t now = time(nullptr);
    const time_t day = 24 * 3600;
    const time_t maxAge = PathTracer::kPipelineArchiveMaxAgeDays * day;
    const std::string oldFamily = dir + "/pathtracer_00000000000000a1";
    const std::string mixedFamily = dir + "/pathtracer_00000000000000b2";
    const std::string keepFamily = dir + "/pathtracer_00000000000000c3";
    const uint64_t keepHash = 0xc3;

    // Old family: not used for 30 days, 4 files (main, source, a variant, a dead temporary file) = 100+200+300+50 B.
    WriteFile(oldFamily + ".metallibarchive", 100, now - 30 * day);
    WriteFile(oldFamily + "_source.metallibarchive", 200, now - 31 * day);
    WriteFile(oldFamily + "_integrate2.metallibarchive", 300, now - 30 * day);
    WriteFile(oldFamily + "_integrate2.metallibarchive.777.tmp", 50, now - 40 * day);
    // Mixed family: an old variant, but its main archive was used a day ago: kept whole.
    WriteFile(mixedFamily + ".metallibarchive", 10, now - 1 * day);
    WriteFile(mixedFamily + "_integrate1.metallibarchive", 20, now - 60 * day);
    // This build's family: 90 days old, kept anyway.
    WriteFile(keepFamily + ".metallibarchive", 1000, now - 90 * day);
    WriteFile(keepFamily + "_source_integrate0.metallibarchive", 2000, now - 90 * day);
    // Not archives: kept.
    WriteFile(dir + "/notes.txt", 5, now - 90 * day);
    WriteFile(dir + "/pathtracer_00000000000000d4.metallib", 5, now - 90 * day);
    // A link with an archive name: skipped.
    const std::string link = dir + "/pathtracer_00000000000000e5.metallibarchive";
    unlink(link.c_str());
    symlink((oldFamily + ".metallibarchive").c_str(), link.c_str());
    // Just inside the limit: kept.
    WriteFile(dir + "/pathtracer_00000000000000f6.metallibarchive", 7, now - maxAge + 3600);

    const PathTracer::PipelineArchivePruneResult result =
        PathTracer::PrunePipelineArchives(dir, keepHash, now, maxAge);
    Check(result.removedFiles == 4, "removes the 4 files of the old family (got " +
                                        std::to_string(result.removedFiles) + ")");
    Check(result.removedBytes == 650, "counts the removed bytes (got " + std::to_string(result.removedBytes) + ")");
    Check(result.removedFamilies == 1, "removes one family");
    Check(result.keptFiles == 5, "keeps 5 archive files (got " + std::to_string(result.keptFiles) + ")");
    Check(result.keptBytes == 3037, "counts the kept bytes (got " + std::to_string(result.keptBytes) + ")");
    Check(result.failedFiles == 0 && result.raceKeptFamilies == 0, "no failure and no race");
    Check(!Exists(oldFamily + ".metallibarchive") && !Exists(oldFamily + "_source.metallibarchive") &&
              !Exists(oldFamily + "_integrate2.metallibarchive") &&
              !Exists(oldFamily + "_integrate2.metallibarchive.777.tmp"),
          "the old family is gone");
    Check(Exists(mixedFamily + ".metallibarchive") && Exists(mixedFamily + "_integrate1.metallibarchive"),
          "the family used a day ago stays whole");
    Check(Exists(keepFamily + ".metallibarchive") && Exists(keepFamily + "_source_integrate0.metallibarchive"),
          "this build's family stays");
    Check(Exists(dir + "/notes.txt") && Exists(dir + "/pathtracer_00000000000000d4.metallib"),
          "files that are not archives stay");
    Check(Exists(link), "the link stays");
    Check(Exists(dir + "/pathtracer_00000000000000f6.metallibarchive"), "a family inside the limit stays");

    // A second prune removes nothing.
    const PathTracer::PipelineArchivePruneResult again = PathTracer::PrunePipelineArchives(dir, keepHash, now, maxAge);
    Check(again.removedFiles == 0 && again.keptFiles == 5, "a second prune removes nothing");

    // The mark sets this build's family to now and leaves the others alone.
    const PathTracer::PipelineArchiveMarkResult mark = PathTracer::MarkPipelineArchivesUsed(dir, keepHash);
    Check(mark.found == 2 && mark.marked == 2 && mark.openError == 0 && mark.markError == 0,
          "marks the 2 files of this build's family (got " + std::to_string(mark.marked) + " of " +
              std::to_string(mark.found) + ")");
    Check(ModificationTime(keepFamily + ".metallibarchive") >= now - 5 &&
              ModificationTime(keepFamily + "_source_integrate0.metallibarchive") >= now - 5,
          "the marked family's time is now");
    Check(ModificationTime(mixedFamily + "_integrate1.metallibarchive") <= now - 59 * day,
          "the mark does not touch other families");
    // A marked family survives a prune that no longer protects it.
    const PathTracer::PipelineArchivePruneResult afterMark = PathTracer::PrunePipelineArchives(dir, 0, now, maxAge);
    Check(afterMark.removedFiles == 0, "a marked family is used, so a prune without protection keeps it");

    // A folder that cannot be read is reported, not taken for an empty cache.
    const std::string missing = dir + "/no_such_folder";
    const PathTracer::PipelineArchivePruneResult unread =
        PathTracer::PrunePipelineArchives(missing, keepHash, now, maxAge);
    Check(unread.openError == ENOENT && unread.removedFiles == 0 && unread.keptFiles == 0,
          "an unreadable folder sets openError (got " + std::to_string(unread.openError) + ")");
    const PathTracer::PipelineArchiveMarkResult unmarked = PathTracer::MarkPipelineArchivesUsed(missing, keepHash);
    Check(unmarked.openError == ENOENT && unmarked.found == 0, "the mark reports an unreadable folder");

    if (g_failures == 0) {
        std::printf("pipeline_archive_prune: all checks passed\n");
        return 0;
    }
    std::fprintf(stderr, "pipeline_archive_prune: %d checks failed\n", g_failures);
    return 1;
}
