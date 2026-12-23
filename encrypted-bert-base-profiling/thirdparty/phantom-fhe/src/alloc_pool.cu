// OBELISK addition — purely additive source. Allocation-pool override and the
// combined live high-water declared in include/cuda_wrapper.cuh. Inert unless
// alloc_pool_override() or tracked_extra_pool() is set (obelisk's
// io::BtsOutputStage under OBELISK_BTS_OUTPUT_POOL=1).

#include "cuda_wrapper.cuh"

namespace phantom::util
{
    cudaMemPool_t &alloc_pool_override()
    {
        thread_local cudaMemPool_t pool = nullptr;
        return pool;
    }

    cudaMemPool_t &tracked_extra_pool()
    {
        static cudaMemPool_t pool = nullptr;
        return pool;
    }

    uint64_t &combined_used_high()
    {
        static uint64_t high = 0;
        return high;
    }

    void update_combined_used_high()
    {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaMemPool_t def = nullptr;
        cudaDeviceGetDefaultMemPool(&def, dev);
        uint64_t used_def = 0, used_extra = 0;
        cudaMemPoolGetAttribute(def, cudaMemPoolAttrUsedMemCurrent, &used_def);
        cudaMemPoolGetAttribute(tracked_extra_pool(), cudaMemPoolAttrUsedMemCurrent, &used_extra);
        const uint64_t used = used_def + used_extra;
        if (used > combined_used_high()) combined_used_high() = used;
    }
}
