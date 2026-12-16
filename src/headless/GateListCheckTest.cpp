// The default-features gate lists must agree (CLAUDE.md, "Megakernel performance"). The default-features pipelines (the
// hardware megakernel and the wavefront shade kernel, function constant 2) fold every field that PT_DEFAULT_OFF or
// PT_DEFAULT_VALUE wraps in shaders/ to its default. The host picks those pipelines with
// UniformBuilder::usesOnlyDefaultFeatures, names the live gates with UniformBuilder::liveFeatureGates, and the
// megakernel checks the host's pick on the GPU with default_feature_gates_off() in shaders/common.metal.
//
// This test reads those sources (it renders nothing) and fails when:
// - the three lists differ in a field, in the field's default value, or in whether the field is under
//   #if PT_DEBUG_TOOLS;
// - the direct-light modes the lists exclude differ (the host names RenderSettings::DirectLightMode values, the shader
//   writes their numbers);
// - a field that PT_DEFAULT_OFF or PT_DEFAULT_VALUE wraps anywhere in shaders/ is in none of the lists.
// It then runs the same check on altered copies of the sources and expects each copy to fail, so a parser that finds
// nothing cannot pass.
//
// Usage: GateListCheckTest <source root>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;

struct ShaderFile {
    std::string path;
    std::string text;
};

struct Sources {
    std::string uniformBuilder;  // src/renderer/UniformBuilder.mm
    std::string commonMetal;     // shaders/common.metal
    std::string renderSettings;  // include/renderer/RenderSettings.h
    std::vector<ShaderFile> shaders;
};

// One gate term: "field==default" (the gate is off at that value) or "field!=value" (a value the gate excludes), with
// whether it is listed under #if PT_DEBUG_TOOLS.
using Terms = std::map<std::string, bool>;

bool ReadFile(const fs::path& path, std::string& out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return false;
    }
    std::ostringstream buffer;
    buffer << in.rdbuf();
    out = buffer.str();
    return true;
}

std::string StripLineComments(const std::string& text) {
    std::string out;
    std::istringstream lines(text);
    std::string line;
    while (std::getline(lines, line)) {
        const size_t comment = line.find("//");
        out += (comment == std::string::npos ? line : line.substr(0, comment));
        out += '\n';
    }
    return out;
}

// The text from `start` to the end of that function (the first line that is a lone closing brace).
bool FunctionBody(const std::string& text, const std::string& start, std::string& body) {
    const size_t begin = text.find(start);
    if (begin == std::string::npos) {
        return false;
    }
    const size_t end = text.find("\n}\n", begin);
    if (end == std::string::npos) {
        return false;
    }
    body = text.substr(begin, end - begin);
    return true;
}

// "0u", "1.0f", "3u" -> "0", "1", "3": the two languages spell the same value with different suffixes.
std::string NormalizeNumber(const std::string& literal) {
    std::string digits = literal;
    while (!digits.empty() && (digits.back() == 'u' || digits.back() == 'U' || digits.back() == 'f' ||
                               digits.back() == 'F')) {
        digits.pop_back();
    }
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%g", std::strtod(digits.c_str(), nullptr));
    return buffer;
}

// Parses the gate terms of one list. `invert` is for liveFeatureGates, which names a gate as on (u.x != default).
bool ParseTerms(const std::string& body, const std::map<std::string, std::string>& directLightModes, bool invert,
                Terms& terms, std::vector<std::string>& errors, const std::string& listName) {
    static const std::regex kTerm(
        R"(\bu\.([A-Za-z_][A-Za-z0-9_]*)\s*(==|!=)\s*)"
        R"((static_cast<uint32_t>\(\s*RenderSettings::DirectLightMode::([A-Za-z0-9_]+)\s*\))"
        R"(|[0-9]+(?:\.[0-9]*)?[uUfF]?))");
    bool debugOnly = false;
    std::istringstream lines(StripLineComments(body));
    std::string line;
    while (std::getline(lines, line)) {
        const size_t first = line.find_first_not_of(" \t");
        const std::string trimmed = first == std::string::npos ? std::string() : line.substr(first);
        if (trimmed.rfind("#if", 0) == 0) {
            debugOnly = trimmed.find("PT_DEBUG_TOOLS") != std::string::npos;
            continue;
        }
        if (trimmed.rfind("#endif", 0) == 0) {
            debugOnly = false;
            continue;
        }
        for (std::sregex_iterator it(line.begin(), line.end(), kTerm), end; it != end; ++it) {
            const std::smatch& m = *it;
            const std::string field = m[1].str();
            std::string value;
            if (m[4].matched) {
                const auto mode = directLightModes.find(m[4].str());
                if (mode == directLightModes.end()) {
                    errors.push_back(listName + ": unknown RenderSettings::DirectLightMode::" + m[4].str());
                    return false;
                }
                value = mode->second;
            } else {
                value = NormalizeNumber(m[3].str());
            }
            const bool equals = (m[2].str() == "==") != invert;
            const std::string key = field + (equals ? "==" : "!=") + value;
            if (!terms.emplace(key, debugOnly).second) {
                errors.push_back(listName + ": term " + key + " is listed twice");
            }
        }
    }
    if (terms.empty()) {
        errors.push_back(listName + ": no gate terms found");
        return false;
    }
    return true;
}

std::string FieldOf(const std::string& key) {
    return key.substr(0, key.find_first_of("=!"));
}

void CompareLists(const Terms& reference, const std::string& referenceName, const Terms& other,
                  const std::string& otherName, std::vector<std::string>& errors) {
    for (const auto& [key, debugOnly] : reference) {
        const auto match = other.find(key);
        if (match == other.end()) {
            errors.push_back(otherName + " lacks " + key + " (" + referenceName + " has it)");
        } else if (match->second != debugOnly) {
            errors.push_back(key + " is " + (debugOnly ? "" : "not ") + "under #if PT_DEBUG_TOOLS in " + referenceName +
                             " but " + (match->second ? "" : "not ") + "in " + otherName);
        }
    }
    for (const auto& [key, debugOnly] : other) {
        if (reference.find(key) == reference.end()) {
            errors.push_back(otherName + " has " + key + ", which " + referenceName + " lacks");
        }
    }
}

// The fields PT_DEFAULT_OFF(x) and PT_DEFAULT_VALUE(x, default) wrap (in x only), with one place each is wrapped.
std::map<std::string, std::string> WrappedFields(const std::vector<ShaderFile>& shaders) {
    static const std::regex kField(R"(\b(?:uniforms|u)\.([A-Za-z_][A-Za-z0-9_]*))");
    std::map<std::string, std::string> wrapped;
    for (const ShaderFile& shader : shaders) {
        const std::string text = StripLineComments(shader.text);
        for (const std::string macro : {"PT_DEFAULT_OFF(", "PT_DEFAULT_VALUE("}) {
            for (size_t pos = text.find(macro); pos != std::string::npos; pos = text.find(macro, pos + 1)) {
                const size_t lineStart = text.rfind('\n', pos) + 1;
                if (text.compare(text.find_first_not_of(" \t", lineStart), 7, "#define") == 0) {
                    continue;
                }
                // The first argument, up to its closing parenthesis or a top-level comma.
                size_t end = pos + macro.size();
                for (int depth = 1; end < text.size(); ++end) {
                    const char c = text[end];
                    depth += (c == '(') - (c == ')');
                    if (depth == 0 || (depth == 1 && c == ',')) {
                        break;
                    }
                }
                const std::string argument = text.substr(pos + macro.size(), end - pos - macro.size());
                const auto before = text.begin() + static_cast<std::ptrdiff_t>(pos);
                const size_t line = static_cast<size_t>(std::count(text.begin(), before, '\n')) + 1;
                for (std::sregex_iterator it(argument.begin(), argument.end(), kField), stop; it != stop; ++it) {
                    wrapped.emplace((*it)[1].str(), shader.path + ":" + std::to_string(line));
                }
            }
        }
    }
    return wrapped;
}

std::vector<std::string> Check(const Sources& sources, bool verbose) {
    std::vector<std::string> errors;

    std::map<std::string, std::string> directLightModes;
    const size_t enumBegin = sources.renderSettings.find("enum class DirectLightMode");
    const size_t enumEnd =
        enumBegin == std::string::npos ? std::string::npos : sources.renderSettings.find("};", enumBegin);
    if (enumEnd == std::string::npos) {
        errors.push_back("RenderSettings.h: enum class DirectLightMode not found");
        return errors;
    }
    const std::string modeEnum = sources.renderSettings.substr(enumBegin, enumEnd - enumBegin);
    static const std::regex kEnumerator(R"(([A-Za-z0-9_]+)\s*=\s*([0-9]+))");
    for (std::sregex_iterator it(modeEnum.begin(), modeEnum.end(), kEnumerator), end; it != end; ++it) {
        directLightModes[(*it)[1].str()] = NormalizeNumber((*it)[2].str());
    }

    struct List {
        const char* name;
        const std::string* text;
        const char* start;
        bool invert;
        Terms terms;
    };
    List lists[] = {
        {"UniformBuilder::usesOnlyDefaultFeatures", &sources.uniformBuilder,
         "bool UniformBuilder::usesOnlyDefaultFeatures(", false, {}},
        {"UniformBuilder::liveFeatureGates", &sources.uniformBuilder, "std::string UniformBuilder::liveFeatureGates(",
         true, {}},
        {"default_feature_gates_off (shaders/common.metal)", &sources.commonMetal,
         "inline bool default_feature_gates_off(", false, {}},
    };
    for (List& list : lists) {
        std::string body;
        if (!FunctionBody(*list.text, list.start, body)) {
            errors.push_back(std::string(list.name) + ": function not found");
            return errors;
        }
        if (!ParseTerms(body, directLightModes, list.invert, list.terms, errors, list.name)) {
            return errors;
        }
    }
    CompareLists(lists[0].terms, lists[0].name, lists[1].terms, lists[1].name, errors);
    CompareLists(lists[0].terms, lists[0].name, lists[2].terms, lists[2].name, errors);

    std::set<std::string> listedFields;
    for (const auto& [key, debugOnly] : lists[0].terms) {
        listedFields.insert(FieldOf(key));
    }
    const std::map<std::string, std::string> wrapped = WrappedFields(sources.shaders);
    if (wrapped.empty()) {
        errors.push_back("shaders/: no PT_DEFAULT_OFF or PT_DEFAULT_VALUE use found");
    }
    for (const auto& [field, where] : wrapped) {
        if (listedFields.count(field) == 0u) {
            errors.push_back(field + " is wrapped at " + where +
                             " (the default-features pipelines fold it) but is in none of the gate lists, so a run "
                             "with it on can pick those pipelines");
        }
    }

    if (verbose) {
        size_t debugOnlyCount = 0;
        for (const auto& [key, debugOnly] : lists[0].terms) {
            debugOnlyCount += debugOnly ? 1u : 0u;
        }
        std::printf("gate terms: %zu (%zu under #if PT_DEBUG_TOOLS), fields wrapped in shaders/: %zu\n",
                    lists[0].terms.size(), debugOnlyCount, wrapped.size());
        for (const std::string& field : listedFields) {
            if (wrapped.count(field) == 0u) {
                std::printf("note: %s is listed but wrapped nowhere (it only moves a run to the general pipeline)\n",
                            field.c_str());
            }
        }
    }
    return errors;
}

bool LoadSources(const fs::path& root, Sources& sources) {
    if (!ReadFile(root / "src/renderer/UniformBuilder.mm", sources.uniformBuilder) ||
        !ReadFile(root / "shaders/common.metal", sources.commonMetal) ||
        !ReadFile(root / "include/renderer/RenderSettings.h", sources.renderSettings)) {
        return false;
    }
    std::vector<fs::path> paths;
    for (const auto& entry : fs::recursive_directory_iterator(root / "shaders")) {
        const std::string extension = entry.path().extension().string();
        if (entry.is_regular_file() && (extension == ".metal" || extension == ".h")) {
            paths.push_back(entry.path());
        }
    }
    std::sort(paths.begin(), paths.end());
    for (const fs::path& path : paths) {
        ShaderFile shader;
        shader.path = fs::relative(path, root).string();
        if (!ReadFile(path, shader.text)) {
            return false;
        }
        sources.shaders.push_back(std::move(shader));
    }
    return !sources.shaders.empty();
}

// Replaces the first match of `pattern` in `text` after `anchor`; false when there is none.
bool ReplaceAfter(std::string& text, const std::string& anchor, const std::regex& pattern, const std::string& with) {
    const size_t begin = text.find(anchor);
    if (begin == std::string::npos) {
        return false;
    }
    std::smatch match;
    const std::string tail = text.substr(begin);
    if (!std::regex_search(tail, match, pattern)) {
        return false;
    }
    text.replace(begin + static_cast<size_t>(match.position(0)), static_cast<size_t>(match.length(0)),
                 match.format(with));
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <source root>\n", argv[0]);
        return 2;
    }
    Sources sources;
    if (!LoadSources(argv[1], sources)) {
        std::fprintf(stderr, "FAIL: cannot read the sources under %s\n", argv[1]);
        return 1;
    }

    int failures = 0;
    const std::vector<std::string> errors = Check(sources, /*verbose=*/true);
    for (const std::string& error : errors) {
        std::printf("drift: %s\n", error.c_str());
    }
    std::printf("%-44s %s\n", "gate lists on this tree", errors.empty() ? "ok" : "FAIL");
    failures += errors.empty() ? 0 : 1;

    // Each altered copy must fail: a check that finds no terms, or misses a whole class of drift, would pass them.
    const std::regex kFirstField(R"(\bu\.([A-Za-z_][A-Za-z0-9_]*)\s*==)");
    const std::regex kFirstDefault(R"((\bu\.[A-Za-z_][A-Za-z0-9_]*\s*==\s*)[0-9]+(?:\.[0-9]*)?([uUfF]?))");
    const std::regex kDebugBlock(R"(#if PT_DEBUG_TOOLS)");
    const std::vector<std::pair<const char*, std::function<bool(Sources&)>>> mutations = {
        {"a field renamed in the shader list",
         [&](Sources& s) {
             return ReplaceAfter(s.commonMetal, "inline bool default_feature_gates_off(", kFirstField,
                                 "u.$1Renamed ==");
         }},
        {"a default changed in usesOnlyDefaultFeatures",
         [&](Sources& s) {
             return ReplaceAfter(s.uniformBuilder, "bool UniformBuilder::usesOnlyDefaultFeatures(", kFirstDefault,
                                 "$017$2");
         }},
        {"debug terms moved out of #if PT_DEBUG_TOOLS",
         [&](Sources& s) {
             return ReplaceAfter(s.uniformBuilder, "std::string UniformBuilder::liveFeatureGates(", kDebugBlock,
                                 "#if 1");
         }},
        {"a wrapped field that no list names",
         [&](Sources& s) {
             s.shaders.push_back({"(test)", "uint x = PT_DEFAULT_OFF(uniforms.gateListCheckUnlisted);\n"});
             return true;
         }},
    };
    for (const auto& [name, mutate] : mutations) {
        Sources altered = sources;
        if (!mutate(altered)) {
            std::printf("%-44s FAIL (the text it alters was not found)\n", name);
            ++failures;
            continue;
        }
        const bool caught = !Check(altered, /*verbose=*/false).empty();
        std::printf("%-44s %s\n", name, caught ? "caught" : "FAIL (not caught)");
        failures += caught ? 0 : 1;
    }

    std::printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
