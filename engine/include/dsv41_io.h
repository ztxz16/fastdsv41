#pragma once
#include <cstdint>
#include <string>
namespace dsv41 {
extern int loadThreads;
void readTensor(const std::string& path, uint64_t offset, uint8_t* dest, uint64_t size);
void readRange(const std::string& path, uint64_t offset, uint8_t* dest, uint64_t size);
struct Stats { uint64_t rounds, draft, accepted; };
Stats snapshot();
void record(int drafts, int accepted);
}
