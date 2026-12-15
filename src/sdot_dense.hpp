#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

namespace lamq {

// Optional model-specific, file-backed cache. It never owns or changes model files.
class Lm8Cache {
    const uint8_t* data_ = nullptr;
    size_t size_ = 0;
public:
    Lm8Cache() = default;
    Lm8Cache(const Lm8Cache&) = delete;
    Lm8Cache& operator=(const Lm8Cache&) = delete;
    ~Lm8Cache();
    size_t offset_of(const uint8_t* p) const { return size_t(p-data_); }
    bool open(const std::string& file, const std::string& model_file, const uint8_t* lut);
    const uint8_t* lookup(size_t source_offset, size_t length, uint32_t tag=0) const;
};

// For 6-bit inputs, transpose the activation lanes once per 64 values.
// For 8-bit inputs the codes already contain the signed table values.
void shuffle_lm6_x(int8_t* x, size_t length);
void panel_sdot(const uint8_t* codes,const uint16_t* sc,const uint8_t* lut,float ls,
                const int8_t* x,const float* sx,float* y,int stride,const float* wm,
                int batch,int r0,int r1,int n,int bits,bool add);
void dense_sdot(const uint8_t* codes, const uint16_t* scales_f16,
                const uint8_t* lut6, float lut_scale, const int8_t* x,
                const float* x_scale, float* y, int stride, const float* multipliers,
                int batch, int r0, int r1, int n, bool accumulate);

} // namespace lamq
