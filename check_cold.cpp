// Verify entire expert payloads while cycling DMA buffers, including evicted views.
#include "src/direct_io.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <set>
#include <stdexcept>

int main(int argc, char** argv) {
    using namespace lamq;
    if (argc != 2) return 2;
    std::string model = argv[1];
    std::ifstream meta(model + "/layer_00_meta.json");
    const auto j = nlohmann::json::parse(meta).at("experts");
    std::ifstream src(model + "/" + j.at("cold_file").get<std::string>(), std::ios::binary);
    std::vector<int> ids;
    for (const auto& [k, v] : j.at("cold_index").items()) ids.push_back(std::stoi(k));
    if (ids.size() < 96) throw std::runtime_error("need 96 cold experts for this test");
    for (size_t mb : {0, 3, 40}) {
        DirectColdStore store(model, 1, mb<<20, 48);
        size_t verified = 0, total_bytes = 0;
        for (int wave = 0; wave < 15; ++wave) {
            if (wave>=3) store.begin_batch(wave<6 ? 16 : 3,wave>=6);
            std::set<int> expected;
            std::vector<std::pair<int,float>> reqs;
            for (int i = 0; i < (wave==4 ? 48 : 24); ++i) {
                int id = ids[((wave/3)*17 + i) % 96];
                reqs.emplace_back(id, float(id));
                expected.insert(id);
            }
            std::vector<ColdExpertView> views;
            if (wave%2==0) {
                std::vector<std::pair<int,float>> pred;
                for(int k=0;k<5;++k) {
                    int e=ids[((wave/3)*17+k+21)%96];
                    if(!store.is_cached(0,e)) pred.push_back({e,1.f});
                }
                if(!pred.empty())store.prefetch(0,pred);
            }
            if(wave>=3) for (auto r:reqs)store.record_route(0,r.first,1+(r.first%3));
            int left = store.submit_misses(0, reqs, views);
            while (left > 0) {
                views.push_back(store.wait_next());
                --left;
                ColdExpertView v{};
                while (left > 0 && store.try_pop_next(v)) {
                    views.push_back(v);
                    --left;
                }
            }
            // Check at the end of the wave, even if some views are no longer in the LRU.
            for (auto v : views) {
                if (!expected.erase(v.expert_id) || v.router_weight != float(v.expert_id))
                    throw std::runtime_error("wrong id or weight");
                const auto& entry = j.at("cold_index").at(std::to_string(v.expert_id));
                if (entry["parts"][0]["name"] != "codes" || entry["parts"][0]["side"] != "gu") return 3;
                std::vector<char> reference(entry.at("nbytes").get<size_t>());
                src.seekg(entry.at("offset").get<size_t>());
                if (!src.read(reference.data(), reference.size()) ||
                    std::memcmp(v.gu_codes, reference.data(), reference.size()))
                    throw std::runtime_error("expert data mismatch");
                total_bytes += reference.size();
                ++verified;
            }
            if (!expected.empty()) return 4;
        }
        std::printf("cache=%zu MiB, checked=%zu bytes=%zu hits=%llu admitted=%llu\n",
                    mb, verified, total_bytes, (unsigned long long)store.lru_hits,
                    (unsigned long long)store.lru_admitted);
        if (mb==40 && !store.lru_hits) return 5;
    }
}
