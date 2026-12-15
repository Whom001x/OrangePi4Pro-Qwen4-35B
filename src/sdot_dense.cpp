#include "sdot_dense.hpp"
#include <arm_neon.h>
#include <algorithm>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace lamq {
namespace {
struct Header {
    char magic[8];
    uint64_t dev, ino, bytes, mtime_ns, count;
    uint8_t lut[256];
};
struct Block { uint64_t offset, length; };
static_assert(sizeof(Header) == 304 && sizeof(Block) == 16);
constexpr size_t page = 4096;
}

Lm8Cache::~Lm8Cache() {
    if (data_) ::munmap(const_cast<uint8_t*>(data_), size_);
}

bool Lm8Cache::open(const std::string& file, const std::string& model_file, const uint8_t* lut) {
    struct stat src{}, st{};
    if (data_ || ::stat(model_file.c_str(), &src) != 0) return false;
    int fd = ::open(file.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    if (::fstat(fd, &st) || st.st_size < static_cast<off_t>(page)) {
        ::close(fd);
        return false;
    }
    void* addr = ::mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (addr == MAP_FAILED) return false;
    const auto& h = *static_cast<const Header*>(addr);
    const auto* map = reinterpret_cast<const Block*>(&h + 1);
    bool ok = !std::memcmp(h.magic, lut ? "LAMQLM81" : "LAMQPNL1", 8) && h.dev == src.st_dev &&
              h.ino == src.st_ino && h.bytes == static_cast<uint64_t>(src.st_size) &&
              h.mtime_ns == src.st_mtim.tv_sec * 1000000000ull + src.st_mtim.tv_nsec &&
              (lut ? !std::memcmp(h.lut, lut, 256) : h.count <= 64) && h.count > 0 &&
              h.count <= (page - sizeof(Header)) / sizeof(Block);
    size_t left = static_cast<size_t>(st.st_size) - page;
    for (size_t i = 0; ok && i < h.count; ++i) {
        ok = map[i].length <= left && map[i].offset <= h.bytes &&
             map[i].length <= h.bytes - map[i].offset;
        if (ok) left -= map[i].length;
    }
    if (!ok || left) {
        ::munmap(addr, st.st_size);
        return false;
    }
    data_ = static_cast<const uint8_t*>(addr);
    size_ = st.st_size;
    return true;
}

const uint8_t* Lm8Cache::lookup(size_t offset, size_t length, uint32_t tag) const {
    if (!data_) return nullptr;
    const auto* h = reinterpret_cast<const Header*>(data_);
    const auto* blocks = reinterpret_cast<const Block*>(h + 1);
    auto p = data_ + page;
    for (size_t i = 0; i < h->count; ++i) {
        if (offset == blocks[i].offset && length == blocks[i].length) {
            if (tag) {
                uint32_t found;
                if (i >= 64) return nullptr;
                std::memcpy(&found,h->lut+4*i,4);
                if (found!=tag) return nullptr;
            }
            return p;
        }
        p += blocks[i].length;
    }
    return nullptr;
}

void shuffle_lm6_x(int8_t* x, size_t length) {
    for (size_t i = 0; i < length; i += 64)
        vst1q_s8_x4(x + i, vld4q_s8(x + i));
}

namespace {
// 16 groups of 4 consecutive 6-bit codes are exactly 3x16 input bytes.
// LD3 deinterleaves the bytes. The four independent vectors use the
// same lane order as shuffle_lm6_x, including the final block of a row.
inline int8x16x4_t unpack6(const uint8_t* p, const int8x16x4_t& lut) {
    const uint8x16x3_t in = vld3q_u8(p);
    const auto a = in.val[0], b = in.val[1], c = in.val[2];
    const auto mask = vdupq_n_u8(63);
    int8x16x4_t w;
    w.val[0] = vqtbl4q_s8(lut, vandq_u8(a, mask));
    w.val[1] = vqtbl4q_s8(lut, vandq_u8(vsliq_n_u8(vshrq_n_u8(a, 6), b, 2), mask));
    w.val[2] = vqtbl4q_s8(lut, vandq_u8(vsliq_n_u8(vshrq_n_u8(b, 4), c, 4), mask));
    w.val[3] = vqtbl4q_s8(lut, vshrq_n_u8(c, 2));
    return w;
}

template<bool LM6, int BS>
void project(const uint8_t* __restrict codes, const uint16_t* scales, const uint8_t* lut6,
             float lut_scale, const int8_t* __restrict x, const float* __restrict xs,
             float* __restrict y, int stride, const float* mul, int r0, int r1, int n, bool add) {
    const int nb = n / 64;
    constexpr int block = LM6 ? 48 : 64;
    const int row_bytes = nb * block;
    int8x16x4_t lut{};
    if constexpr (LM6) lut = vld1q_s8_x4(reinterpret_cast<const int8_t*>(lut6));
    float factor[BS];
    for (int t = 0; t < BS; ++t) factor[t] = lut_scale * (mul ? mul[t] : 1.0f);
    for (int r = r0; r < r1; ++r) {
        const auto* p = codes + static_cast<size_t>(r) * row_bytes;
        float sum[BS]{};
        for (int b = 0; b < nb; ++b) {
            if (b + 4 < nb) __builtin_prefetch(p + (b + 4) * block, 0, 0);
            int8x16x4_t w;
            if constexpr (LM6) w = unpack6(p + b * block, lut);
            else w = vld1q_s8_x4(reinterpret_cast<const int8_t*>(p + b * block));
            for (int t = 0; t < BS; ++t) {
                const int8_t* a = x + t * n + b * 64;
                auto lo = vdotq_s32(vdupq_n_s32(0), w.val[0], vld1q_s8(a));
                auto hi = vdotq_s32(vdupq_n_s32(0), w.val[1], vld1q_s8(a + 16));
                lo = vdotq_s32(lo, w.val[2], vld1q_s8(a + 32));
                hi = vdotq_s32(hi, w.val[3], vld1q_s8(a + 48));
                sum[t] += float(vaddvq_s32(vaddq_s32(lo,hi))) * xs[t * nb + b];
            }
        }
        __fp16 sc;
        std::memcpy(&sc, scales + r, sizeof(sc));
        for (int t = 0; t < BS; ++t) {
            float value = sum[t] * float(sc) * factor[t];
            if (add) y[t * stride + r] += value;
            else y[t * stride + r] = value;
        }
    }
}
}

void dense_sdot(const uint8_t* codes, const uint16_t* scales, const uint8_t* lut6,
                float lut_scale, const int8_t* x, const float* xs, float* y, int stride,
                const float* mul, int batch, int r0, int r1, int n, bool add) {
    auto run = [&]<int BS>() {
        if (lut6) project<true, BS>(codes, scales, lut6, lut_scale, x, xs, y, stride, mul, r0, r1, n, add);
        else project<false, BS>(codes, scales, nullptr, lut_scale, x, xs, y, stride, mul, r0, r1, n, add);
    };
    while (batch > 0) {
        int count = std::min(5, batch);
        switch (count) {
            case 1: run.template operator()<1>(); break;
            case 2: run.template operator()<2>(); break;
            case 3: run.template operator()<3>(); break;
            case 4: run.template operator()<4>(); break;
            case 5: run.template operator()<5>(); break;
        }
        batch -= count;
        if (batch == 0) break;
        x += count * n;
        xs += count * (n/64);
        y += count * stride;
        if (mul) mul += count;
    }
}
} // namespace lamq
