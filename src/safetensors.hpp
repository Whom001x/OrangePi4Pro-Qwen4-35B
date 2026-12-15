#pragma once

#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

namespace lamq {

struct TensorView {
    std::string dtype;           // "F32", "F16", "BF16", "I8", "U8", "I32", "U32", "I64"
    std::vector<int64_t> shape;
    const uint8_t* data = nullptr;
    size_t nbytes = 0;

    int64_t numel() const {
        int64_t n = 1;
        for (auto d : shape) n *= d;
        return n;
    }

    template <typename T>
    const T* ptr() const {
        return reinterpret_cast<const T*>(data);
    }
};

class SafeTensorsFile {
public:
    SafeTensorsFile() = default;
    explicit SafeTensorsFile(const std::string& path, bool madv_willneed = false) {
        open(path, madv_willneed);
    }
    ~SafeTensorsFile() { close(); }

    SafeTensorsFile(const SafeTensorsFile&) = delete;
    SafeTensorsFile& operator=(const SafeTensorsFile&) = delete;
    SafeTensorsFile(SafeTensorsFile&& o) noexcept { *this = std::move(o); }
    SafeTensorsFile& operator=(SafeTensorsFile&& o) noexcept {
        if (this != &o) {
            close();
            fd_ = o.fd_; map_ = o.map_; size_ = o.size_;
            tensors_ = std::move(o.tensors_);
            o.fd_ = -1; o.map_ = nullptr; o.size_ = 0;
        }
        return *this;
    }

    void open(const std::string& path, bool madv_willneed = false) {
        close();
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("Failed to open safetensors: " + path);
        struct stat st{};
        if (::fstat(fd_, &st) < 0) {
            ::close(fd_); fd_ = -1;
            throw std::runtime_error("fstat failed: " + path);
        }
        size_ = static_cast<size_t>(st.st_size);
        map_ = static_cast<uint8_t*>(::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0));
        if (map_ == MAP_FAILED) {
            map_ = nullptr; ::close(fd_); fd_ = -1;
            throw std::runtime_error("mmap failed: " + path);
        }
        if (madv_willneed) {
            ::madvise(map_, size_, MADV_WILLNEED);
        }
        if (size_ < 8) throw std::runtime_error("Truncated safetensors: " + path);
        uint64_t hlen = 0;
        std::memcpy(&hlen, map_, 8);
        size_t data_start = 8 + static_cast<size_t>(hlen);
        if (data_start > size_) throw std::runtime_error("Corrupt header: " + path);

        auto hdr = nlohmann::json::parse(map_ + 8, map_ + 8 + hlen);
        for (auto it = hdr.begin(); it != hdr.end(); ++it) {
            if (it.key() == "__metadata__") continue;
            const auto& v = it.value();
            TensorView tv;
            tv.dtype = v.at("dtype").get<std::string>();
            tv.shape = v.at("shape").get<std::vector<int64_t>>();
            auto offs = v.at("data_offsets").get<std::vector<size_t>>();
            tv.data = map_ + data_start + offs[0];
            tv.nbytes = offs[1] - offs[0];
            tensors_.emplace(it.key(), std::move(tv));
        }
    }

    void close() {
        if (map_) { ::munmap(map_, size_); map_ = nullptr; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
        size_ = 0;
        tensors_.clear();
    }

    bool has(const std::string& name) const {
        return tensors_.find(name) != tensors_.end();
    }

    const TensorView& get(const std::string& name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) throw std::runtime_error("Missing tensor: " + name);
        return it->second;
    }

    const std::unordered_map<std::string, TensorView>& all() const { return tensors_; }
    size_t file_size() const { return size_; }
    size_t byte_offset(const uint8_t* data) const { return static_cast<size_t>(data - map_); }

private:
    int fd_ = -1;
    uint8_t* map_ = nullptr;
    size_t size_ = 0;
    std::unordered_map<std::string, TensorView> tensors_;
};

}  // namespace lamq
