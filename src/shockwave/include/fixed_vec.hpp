#pragma once

/*
 * A fixed-size vector that supports CUDA UVM (if CUDA is enabled).
 *
 * Otherwise it just exposes a similar interface to std::vector (no push_back,
 * etc.)
 */

#include <algorithm>
#include <stdexcept>
#include <type_traits>
#include <vector>

#ifdef CUDA_ENABLED
#include <cuda_runtime.h>
#endif

#include "utils.hpp"

#ifdef CUDA_ENABLED
auto get_device_id() -> int;
#endif

// #define CUDA_USE_FAKE_UVM

// NOLINTBEGIN(*-owning-memory)

/**
 * A fixed-size vector that can be moved from and to GPU.
 *
 * This is a simple wrapper around a raw pointer.
 */
template <typename T> class FixedVec {
    static_assert(std::is_default_constructible_v<T>,
                  "T must be default-constructible");
    static_assert(std::is_copy_constructible_v<T>,
                  "T must be copy-constructible");

  public:
    using value_type = T;
    using size_type = size_t;
    using difference_type = ptrdiff_t;
    using reference = value_type &;
    using const_reference = const value_type &;
    using pointer = value_type *;
    using const_pointer = const value_type *;
    using iterator = T *;
    using const_iterator = const T *;
    using reverse_iterator = std::reverse_iterator<iterator>;
    using const_reverse_iterator = std::reverse_iterator<const_iterator>;

#ifdef CUDA_ENABLED
    constexpr static size_t CUDA_ALIGNMENT = 256;
    static_assert(CUDA_ALIGNMENT % alignof(T) == 0,
                  "T must be aligned to 256 bytes");
#endif

    explicit FixedVec(size_type size) : _size(size), _data(allocate(size)) {}

    // Convert from a std::vector
    FixedVec(const std::vector<T> &vec)
        : _size(vec.size()), _data(allocate(vec.size())) {
        std::copy(vec.begin(), vec.end(), begin());
    }

    template <typename It>
    FixedVec(It begin, It end)
        : _size(std::distance(begin, end)),
          _data(allocate(std::distance(begin, end))) {
        std::copy(begin, end, begin());
    }

    // Rule of 5
    FixedVec(const FixedVec &other)
        : _size(other._size), _data(allocate(other._size)) {
        std::copy(other.begin(), other.end(), begin());
    }

    auto operator=(const FixedVec &other) -> FixedVec & {
        if (this != &other) {
            if (_size != other._size) {
                deallocate(_data, _size);
                _data = allocate(other._size);
                _size = other._size;
            }
            std::copy(other.begin(), other.end(), begin());
        }
        return *this;
    }

    FixedVec(FixedVec &&other) noexcept
        : _size(other._size), _data(other._data) {
        other._data = nullptr;
        other._size = 0;
    }

    auto operator=(FixedVec &&other) noexcept -> FixedVec & {
        if (this != &other) {
            deallocate(_data, _size);
            _data = other._data;
            _size = other._size;
            other._data = nullptr;
            other._size = 0;
        }
        return *this;
    }

    ~FixedVec() { deallocate(_data, _size); }

    // Element access
    DEVICE_HOST auto at(size_type pos) -> reference {
#ifdef __CUDA_ARCH__
        // No exception in CUDA
        assert(pos < _size);
#else
        if (pos >= _size)
            throw std::out_of_range("Index out of range");
#endif
        return _data[pos];
    }

    DEVICE_HOST auto at(size_type pos) const -> const_reference {
#ifdef __CUDA_ARCH__
        // No exception in CUDA
        assert(pos < _size);
#else
        if (pos >= _size)
            throw std::out_of_range("Index out of range");
#endif
        return _data[pos];
    }

    DEVICE_HOST auto operator[](size_type pos) -> reference {
        return _data[pos];
    }
    DEVICE_HOST auto operator[](size_type pos) const -> const_reference {
        return _data[pos];
    }

    DEVICE_HOST auto front() -> reference { return _data[0]; }
    DEVICE_HOST auto front() const -> const_reference { return _data[0]; }

    DEVICE_HOST auto back() -> reference { return _data[_size - 1]; }
    DEVICE_HOST auto back() const -> const_reference {
        return _data[_size - 1];
    }

    // Iterators
    DEVICE_HOST auto begin() noexcept -> iterator { return _data; }
    DEVICE_HOST auto begin() const noexcept -> const_iterator { return _data; }
    DEVICE_HOST auto cbegin() const noexcept -> const_iterator { return _data; }

    DEVICE_HOST auto end() noexcept -> iterator { return _data + _size; }
    DEVICE_HOST auto end() const noexcept -> const_iterator {
        return _data + _size;
    }
    DEVICE_HOST auto cend() const noexcept -> const_iterator {
        return _data + _size;
    }

    DEVICE_HOST auto rbegin() noexcept -> reverse_iterator {
        return reverse_iterator{end()};
    }
    DEVICE_HOST auto rbegin() const noexcept -> const_reverse_iterator {
        return const_reverse_iterator{end()};
    }
    DEVICE_HOST auto crbegin() const noexcept -> const_reverse_iterator {
        return const_reverse_iterator{end()};
    }

    DEVICE_HOST auto rend() noexcept -> reverse_iterator {
        return reverse_iterator{begin()};
    }
    DEVICE_HOST auto rend() const noexcept -> const_reverse_iterator {
        return const_reverse_iterator{begin()};
    }
    DEVICE_HOST auto crend() const noexcept -> const_reverse_iterator {
        return const_reverse_iterator{begin()};
    }

    // Capacity
    [[nodiscard]] DEVICE_HOST auto empty() const noexcept -> bool {
        return _size == 0;
    }
    [[nodiscard]] DEVICE_HOST auto size() const noexcept -> size_type {
        return _size;
    }
    [[nodiscard]] DEVICE_HOST auto max_size() const noexcept -> size_type {
        return _size;
    }

    // Data access
    DEVICE_HOST auto data() noexcept -> pointer { return _data; }
    DEVICE_HOST auto data() const noexcept -> const_pointer { return _data; }

    auto resize(size_type new_size) -> void {
        if (new_size > _size) {
            throw std::runtime_error("Cannot resize FixedVec to larger size");
        }
        _size = new_size;
    }

#ifdef CUDA_ENABLED
#ifdef CUDA_USE_FAKE_UVM
    auto is_on_device() const -> bool {
        cudaPointerAttributes attr{};
        CUDA_CHECK(cudaPointerGetAttributes(&attr, _data));
        return attr.type == cudaMemoryTypeDevice;
    }

    auto prefetch_to_device() -> void {
        if (is_on_device()) {
            return;
        }
        pointer device_data = nullptr;
        CUDA_CHECK(cudaMalloc(&device_data, _size * sizeof(T)));
        CUDA_CHECK(cudaMemcpy(device_data, _data, _size * sizeof(T),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaFreeHost(_data));
        _data = device_data;
    }

    auto prefetch_to_host() -> void {
        if (!is_on_device()) {
            return;
        }
        pointer host_data = nullptr;
        CUDA_CHECK(cudaMallocHost(&host_data, _size * sizeof(T)));
        CUDA_CHECK(cudaMemcpy(host_data, _data, _size * sizeof(T),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(_data));
        _data = host_data;
    }

#else
    auto prefetch_to_device() const -> void {
        CUDA_CHECK(
            cudaMemPrefetchAsync(_data, _size * sizeof(T), get_device_id()));
    }

    auto prefetch_to_host() const -> void {
        CUDA_CHECK(
            cudaMemPrefetchAsync(_data, _size * sizeof(T), cudaCpuDeviceId));
    }
#endif
#endif

  private:
    size_type _size;
    pointer _data;

    auto allocate(size_type size) -> pointer {
        pointer data = nullptr;
#ifdef CUDA_ENABLED
#ifdef CUDA_USE_FAKE_UVM
        CUDA_CHECK(cudaMallocHost(&data, size * sizeof(T)));
#else
        CUDA_CHECK(
            cudaMallocManaged(&data, size * sizeof(T), cudaMemAttachHost));
#endif
        for (size_type i = 0; i < size; ++i) {
            new (&data[i]) T();
        }
#else
        data = new T[size];
#endif
        return data;
    }

    auto deallocate(pointer data, size_type size) -> void {
#ifdef CUDA_ENABLED
        // prefetch_to_host();
        for (size_type i = 0; i < size; ++i) {
            data[i].~T();
        }
#ifdef CUDA_USE_FAKE_UVM
        CUDA_CHECK(cudaFreeHost(data));
#else
        CUDA_CHECK(cudaFree(data));
#endif
#else
        delete[] data;
#endif
    }
};

// NOLINTEND(*-owning-memory)
