// Replays llama_model_loader::create_tensor's override loop (src/llama-model-loader.cpp:1351-1356) over the real
// Flash-Next tensor names with --n-cpu-moe 42 patterns. A = today (std::regex built per tensor x override),
// B = patterns compiled once. Prints ms and the match count (must be equal).
#include <chrono>
#include <cstdio>
#include <fstream>
#include <regex>
#include <string>
#include <vector>
int main(int argc, char ** argv) {
    std::ifstream f(argv[1]); std::vector<std::string> names; std::string s;
    while (std::getline(f, s)) names.push_back(s);
    const int ncm = argc > 2 ? atoi(argv[2]) : 42;
    std::vector<std::string> pats;
    for (int i = 0; i < ncm; ++i) pats.push_back("blk\\." + std::to_string(i) + "\\.ffn_(up|down|gate|gate_up)_(ch|)exps");
    auto t0 = std::chrono::steady_clock::now();
    long ma = 0, built = 0;
    for (auto & n : names) for (auto & p : pats) { std::regex r(p); ++built; if (std::regex_search(n, r)) { ++ma; break; } }
    auto t1 = std::chrono::steady_clock::now();
    std::vector<std::regex> comp; for (auto & p : pats) comp.emplace_back(p);
    long mb = 0;
    for (auto & n : names) for (auto & r : comp) { if (std::regex_search(n, r)) { ++mb; break; } }
    auto t2 = std::chrono::steady_clock::now();
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    printf("tensors %zu patterns %d regex built %ld | A per-iteration build: %.1f ms (%ld matches) | B compiled once: %.1f ms (%ld matches)\n",
           names.size(), ncm, built, ms(t0, t1), ma, ms(t1, t2), mb);
}
