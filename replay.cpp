// Fixed-token target-network replay. Compare elapsed time independent of draft acceptance.
// Input: a CSV of prompt tokens and then a CSV of tokens to feed instead of sampling.
#include "src/qwen4_engine.hpp"
#include <chrono>
#include <algorithm>
#include <fstream>
#include <sstream>
#include <cstdio>
#include <string>
#include <vector>

static std::vector<int> tokens(const char* name) {
    std::ifstream in(name);
    std::vector<int> ids;
    std::string t;
    while (std::getline(in, t, ',')) if (!t.empty()) ids.push_back(std::stoi(t));
    if (ids.empty()) throw std::invalid_argument(name);
    return ids;
}
int main(int argc, char** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "usage: replay MODEL MTP_DIR PROMPT.csv TARGET.csv\n");
        return 2;
    }
    auto prompt = tokens(argv[3]);
    auto target = tokens(argv[4]);
    lamq::Qwen4Engine engine(argv[1],"fast",7,384,16,false,true,65536,96);
    engine.load_mtp(argv[2]);
    engine.set_verify_top_k(8);
    for (auto id : prompt) if (id<0 || id>=engine.config().vocab_size) return 3;
    for (auto id : target) if (id<0 || id>=engine.config().vocab_size) return 3;
    uint64_t rng=0xCAFEBABE12345678ULL;
    using clk=std::chrono::steady_clock;
    auto start=clk::now();
    int next=engine.prefill_and_sample(prompt,4,0.0f,40,&rng);
    std::printf("prefill=%.1fms next=%d\n", std::chrono::duration<double,std::milli>(clk::now()-start).count(),next);
    const int B=3;
    std::vector<float> logits;
    const int V=engine.config().vocab_size;
    double total=0,dense=0,moe=0,io=0,head=0,read=0;
    int rounds=0;
    for (size_t i=0; i+B<=target.size(); i+=B) {
        lamq::StepTiming t{};
        // Process the same 3 target tokens with the complete head, keeping all three.
        // No drafting, rollback or MTP sync in this timed section.
        engine.step_batch(target.data()+i,B,true,false,false,&t,nullptr,&logits);
        std::printf("block=%zu total=%.2f dense=%.2f moe=%.2f wait=%.2f head=%.2f MB=%.2f top=",
            i/B,t.total_ms,t.attn_hc_ms+t.embed_ple_ms,t.moe_total_ms,t.moe_io_wait_ms,t.head_ms,t.cold_bytes_read/1e6);
        for(int j=0;j<B;++j) {
            const auto* p=logits.data()+j*V;
            std::printf("%ld,",long(std::max_element(p,p+V)-p));
        }
        std::printf("\n");
        std::fflush(stdout);
        if (i < 2*B) continue;
        total+=t.total_ms; dense+=t.attn_hc_ms+t.embed_ple_ms; moe+=t.moe_total_ms;
        io+=t.moe_io_wait_ms; head+=t.head_ms; read+=t.cold_bytes_read/1e6; rounds++;
    }
    if(rounds==0) return 4;
    std::printf("MEAN count=%d total=%.3f dense=%.3f moe=%.3f wait=%.3f head=%.3f MB=%.3f\n",
        rounds,total/rounds,dense/rounds,moe/rounds,io/rounds,head/rounds,read/rounds);
}
