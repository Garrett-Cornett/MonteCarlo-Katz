#pragma once

#include <cstdint>

class Xoshiro
{
private:
    uint64_t s[4];
    __host__ __device__ static inline uint64_t rotl(const uint64_t x, int k){return (x << k) | (x >> (64 - k));}

public:
    __host__ __device__ Xoshiro();
    __host__ __device__ ~Xoshiro();
    __host__ __device__ uint64_t next(void);
    __host__ __device__ void init(const uint64_t seed, int idx);
    __host__ __device__ double next_double(void);
};
