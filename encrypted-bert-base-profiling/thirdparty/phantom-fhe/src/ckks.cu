#include "ckks.h"
#include "fft.h"

using namespace std;
using namespace phantom;
using namespace phantom::util;
using namespace phantom::arith;

#include <fstream>

__global__ void bit_reverse_and_zero_padding(cuDoubleComplex *dst, cuDoubleComplex *src, uint64_t in_size,
                                             uint32_t slots, uint32_t logn) {
    for (uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
         tid < slots;
         tid += blockDim.x * gridDim.x) {
        if (tid < uint32_t(in_size)) {
            dst[reverse_bits_uint32(tid, logn)] = src[tid];
        } else {
            dst[reverse_bits_uint32(tid, logn)] = (cuDoubleComplex) {0.0, 0.0};
        }
    }
}

__global__ void bit_reverse(cuDoubleComplex *dst, cuDoubleComplex *src, uint32_t slots, uint32_t logn) {
    for (uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
         tid < slots;
         tid += blockDim.x * gridDim.x) {
        dst[reverse_bits_uint32(tid, logn)] = src[tid];
    }
}

PhantomCKKSEncoder::PhantomCKKSEncoder(const PhantomContext &context) {
    const auto &s = global_variables::default_stream->get_stream();

    auto &context_data = context.get_context_data(first_chain_index_);
    auto &parms = context_data.parms();
    auto &coeff_modulus = parms.coeff_modulus();
    std::size_t coeff_modulus_size = coeff_modulus.size();
    std::size_t coeff_count = parms.poly_modulus_degree();

    if (parms.scheme() != scheme_type::ckks) {
        throw std::invalid_argument("unsupported scheme");
    }
    slots_ = coeff_count >> 1; // n/2

    // Newly added: set sparse_slots immediately if specified
    auto specified_sparse_slots = context_data.parms().sparse_slots();
    if (specified_sparse_slots) {
        // cout << "Setting decoding sparse slots to: " << specified_sparse_slots << endl;
        decoding_sparse_slots_ = specified_sparse_slots;
    }

    uint32_t m = coeff_count << 1;
    uint32_t slots_half = slots_ >> 1;
    gpu_ckks_msg_vec_ = std::make_unique<DCKKSEncoderInfo>(coeff_count, s);

    // We need m powers of the primitive 2n-th root, m = 2n
    root_powers_.reserve(m);
    rotation_group_.reserve(slots_half);

    uint32_t gen = 5;
    uint32_t pos = 1; // Position in normal bit order
    for (size_t i = 0; i < slots_half; i++) {
        // Set the bit-reversed locations
        rotation_group_[i] = pos;

        // Next primitive root
        pos *= gen; // 5^i mod m
        pos &= (m - 1);
    }

    // Powers of the primitive 2n-th root have 4-fold symmetry
    if (m >= 8) {
        complex_roots_ = std::make_unique<util::ComplexRoots>(util::ComplexRoots(static_cast<size_t>(m)));
        for (size_t i = 0; i < m; i++) {
            root_powers_[i] = complex_roots_->get_root(i);
        }
    } else if (m == 4) {
        root_powers_[0] = {1, 0};
        root_powers_[1] = {0, 1};
        root_powers_[2] = {-1, 0};
        root_powers_[3] = {0, -1};
    }

    cudaMemcpyAsync(gpu_ckks_msg_vec_->twiddle(), root_powers_.data(), m * sizeof(cuDoubleComplex),
                    cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(gpu_ckks_msg_vec_->mul_group(), rotation_group_.data(), slots_half * sizeof(uint32_t),
                    cudaMemcpyHostToDevice, s);
}

void PhantomCKKSEncoder::encode_internal(const PhantomContext &context, const cuDoubleComplex *values,
                                         size_t values_size, size_t chain_index, double scale,
                                         PhantomPlaintext &destination, const cudaStream_t &stream) {
    // Debug: dump intermediate states for the first encode() call only.
    // Files will be written into the current working directory.
    static bool encode_debug_done = false;
    // OBELISK patch: disable the cwd debug-file dump (02_*/03_*/04_* .txt) that the
    // vendored encode wrote on its first call. (Restored after ckks.cu re-copy.)
    const bool do_dump = false;
    (void) encode_debug_done;
    auto &context_data = context.get_context_data(chain_index);
    auto &parms = context_data.parms();
    auto &coeff_modulus = parms.coeff_modulus();
    auto &rns_tool = context_data.gpu_rns_tool();
    std::size_t coeff_modulus_size = coeff_modulus.size();
    std::size_t coeff_count = parms.poly_modulus_degree();

    if (!values && values_size > 0) {
        throw std::invalid_argument("values cannot be null");
    }
    if (values_size > slots_) {
        throw std::invalid_argument("values_size is too large");
    }

    // Check that scale is positive and not too large
    if (scale <= 0 || (static_cast<int>(log2(scale)) + 1 >= context_data.total_coeff_modulus_bit_count())) {
        throw std::invalid_argument("scale out of bounds");
    }

    if (sparse_slots_ == 0) {
        uint32_t log_sparse_slots = ceil(log2(values_size));
        sparse_slots_ = 1 << log_sparse_slots;
    } else {
        // Newly commented, not sure if we need this:
        // if (values_size > sparse_slots_) {
        //     throw std::invalid_argument("values_size exceeds previous message length: " + std::to_string(values_size) + " > " + std::to_string(sparse_slots_));
        // }
    }
    // size_t log_sparse_slots = ceil(log2(slots_));
    // sparse_slots_ = slots_;
    if (sparse_slots_ < 2) {
        throw std::invalid_argument("single value encoding is not available");
    }

    gpu_ckks_msg_vec_->set_sparse_slots(sparse_slots_);
    PHANTOM_CHECK_CUDA(cudaMemsetAsync(gpu_ckks_msg_vec_->in(), 0, slots_ * sizeof(cuDoubleComplex), stream));
    auto temp = make_cuda_auto_ptr<cuDoubleComplex>(values_size, stream);
    PHANTOM_CHECK_CUDA(cudaMemsetAsync(temp.get(), 0, values_size * sizeof(cuDoubleComplex), stream));
    PHANTOM_CHECK_CUDA(
            cudaMemcpyAsync(temp.get(), values, sizeof(cuDoubleComplex) * values_size, cudaMemcpyHostToDevice, stream));

    uint32_t log_sparse_n = log2(sparse_slots_);
    uint64_t gridDimGlb = ceil(sparse_slots_ / blockDimGlb.x);
    bit_reverse_and_zero_padding<<<gridDimGlb, blockDimGlb, 0, stream>>>(
            gpu_ckks_msg_vec_->in(), temp.get(), values_size, sparse_slots_, log_sparse_n);

    double fix = scale / static_cast<double>(sparse_slots_);

    // same as SEAL's fft_handler_.transform_from_rev
    special_fft_backward(*gpu_ckks_msg_vec_, fix, stream);

    // TODO: boundary check on GPU
    vector<cuDoubleComplex> temp2(sparse_slots_);
    PHANTOM_CHECK_CUDA(cudaMemcpyAsync(temp2.data(), gpu_ckks_msg_vec_->in(), sparse_slots_ * sizeof(cuDoubleComplex),
                                       cudaMemcpyDeviceToHost, stream));
    // explicit stream synchronize to avoid error
    cudaStreamSynchronize(stream);

    if (do_dump)
    {
        // Step 2/3/4: after special_fft_backward(slot->coeff transform) and scaling fix applied.
        std::ofstream ofs("02_ckks_debug_after_fftback_prefix.txt");
        const size_t dump_n = std::min<std::size_t>(32, temp2.size());
        for (size_t i = 0; i < dump_n; ++i)
        {
            ofs << temp2[i].x << "," << temp2[i].y << "\n";
        }
        ofs.close();
    }

    double max_coeff = 0;
    for (std::size_t i = 0; i < sparse_slots_; i++) {
        max_coeff = std::max(max_coeff, std::fabs(temp2[i].x));
    }
    for (std::size_t i = 0; i < sparse_slots_; i++) {
        max_coeff = std::max(max_coeff, std::fabs(temp2[i].y));
    }
    // Verify that the values are not too large to fit in coeff_modulus
    // Note that we have an extra + 1 for the sign bit
    // Don't compute logarithmis of numbers less than 1
    int max_coeff_bit_count = static_cast<int>(std::ceil(std::log2(std::max(max_coeff, 1.0)))) + 1;

    if (max_coeff_bit_count >= context_data.total_coeff_modulus_bit_count()) {
        throw std::invalid_argument("encoded values are too large");
    }

    // we can in fact find all coeff_modulus in DNTTTable structure....
    rns_tool.base_Ql().decompose_array(destination.data(), gpu_ckks_msg_vec_->in(), sparse_slots_ << 1,
                                       (uint32_t) slots_ / sparse_slots_, max_coeff_bit_count, stream);

    if (do_dump)
    {
        // Step 5/6: after scaling/rounding and RNS decomposition, before NTT.
        // Plaintext layout for this implementation: coeff_modulus_size * coeff_count (uint64_t)
        // We dump modulus_index=0 coefficients: destination.data()[0..coeff_count-1].
        const uint64_t *dev_plain = destination.data();
        const std::size_t N = coeff_count;
        std::vector<uint64_t> host(N);
        PHANTOM_CHECK_CUDA(cudaMemcpyAsync(host.data(), dev_plain, N * sizeof(uint64_t),
                                            cudaMemcpyDeviceToHost, stream));
        cudaStreamSynchronize(stream);

        std::ofstream ofs("03_ckks_debug_rns_decompose_mod0_pre_ntt_poly.txt");
        for (size_t i = 0; i < N; ++i)
            ofs << host[i] << "\n";
        ofs.close();
    }

    nwt_2d_radix8_forward_inplace(destination.data(), context.gpu_rns_tables(), coeff_modulus_size, 0, stream);

    if (do_dump)
    {
        // Step 7: after NTT transform (post NTT representation), still dumping modulus_index=0.
        const uint64_t *dev_plain = destination.data();
        const std::size_t N = coeff_count;
        std::vector<uint64_t> host(N);
        PHANTOM_CHECK_CUDA(cudaMemcpyAsync(host.data(), dev_plain, N * sizeof(uint64_t),
                                            cudaMemcpyDeviceToHost, stream));
        cudaStreamSynchronize(stream);

        std::ofstream ofs("04_ckks_debug_rns_decompose_mod0_post_ntt_poly.txt");
        for (size_t i = 0; i < N; ++i)
            ofs << host[i] << "\n";
        ofs.close();

        encode_debug_done = true;
    }

    destination.chain_index_ = chain_index;
    destination.scale_ = scale;
}

// ===========================================================================
// OBELISK: scale-independent template encode (bootstrap diagonal reuse).
// ===========================================================================

// Fused: dst = src * scale (reproduces special_fft_backward's fix = scale/sparse_slots on
// the scale-free template, in one kernel, avoiding a separate D2D copy).
__global__ static void obelisk_scale_copy_complex(cuDoubleComplex *dst, const cuDoubleComplex *src,
                                                  double s, uint32_t n) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        dst[i].x = src[i].x * s;
        dst[i].y = src[i].y * s;
    }
}

void PhantomCKKSEncoder::precompute_scale_independent_template(
        const PhantomContext &context, const std::vector<std::complex<double>> &values,
        PhantomCKKSEncodeTemplate &templ, const cudaStream_t &stream) {
    const size_t values_size = values.size();
    if (values_size == 0 || values_size > slots_) {
        throw std::invalid_argument("template: values_size out of range");
    }
    // sparse_slots handling identical to encode_internal (global encoder state).
    if (sparse_slots_ == 0) {
        uint32_t log_sparse_slots = ceil(log2((double) values_size));
        sparse_slots_ = 1u << log_sparse_slots;
    }
    const uint32_t sparse_slots = sparse_slots_;
    if (sparse_slots < 2) {
        throw std::invalid_argument("template: single value encoding not available");
    }

    gpu_ckks_msg_vec_->set_sparse_slots(sparse_slots);
    PHANTOM_CHECK_CUDA(cudaMemsetAsync(gpu_ckks_msg_vec_->in(), 0, slots_ * sizeof(cuDoubleComplex), stream));
    auto temp = make_cuda_auto_ptr<cuDoubleComplex>(values_size, stream);
    PHANTOM_CHECK_CUDA(cudaMemsetAsync(temp.get(), 0, values_size * sizeof(cuDoubleComplex), stream));
    PHANTOM_CHECK_CUDA(cudaMemcpyAsync(temp.get(), values.data(), sizeof(cuDoubleComplex) * values_size,
                                       cudaMemcpyHostToDevice, stream));

    uint32_t log_sparse_n = log2((double) sparse_slots);
    uint64_t gridDimGlb = ceil(sparse_slots / blockDimGlb.x);
    bit_reverse_and_zero_padding<<<gridDimGlb, blockDimGlb, 0, stream>>>(
            gpu_ckks_msg_vec_->in(), temp.get(), values_size, sparse_slots, log_sparse_n);

    // fix = 1/sparse_slots — the message SCALE is intentionally omitted here (applied per-use).
    double fix = 1.0 / static_cast<double>(sparse_slots);
    special_fft_backward(*gpu_ckks_msg_vec_, fix, stream);

    // Persist the scale-free coeff-domain result in a persistent (cudaMalloc) buffer so
    // it survives async-pool reuse/trim between the bootstraps that reuse this template.
    if (templ.coeffs_) cudaFree(templ.coeffs_);
    PHANTOM_CHECK_CUDA(cudaMalloc(&templ.coeffs_, sparse_slots * sizeof(cuDoubleComplex)));
    PHANTOM_CHECK_CUDA(cudaMemcpyAsync(templ.coeffs_, gpu_ckks_msg_vec_->in(),
                                       sparse_slots * sizeof(cuDoubleComplex), cudaMemcpyDeviceToDevice, stream));

    // Precompute max |coeff| ONCE (device->host + sync here; never on the per-use path).
    std::vector<cuDoubleComplex> host(sparse_slots);
    PHANTOM_CHECK_CUDA(cudaMemcpyAsync(host.data(), gpu_ckks_msg_vec_->in(),
                                       sparse_slots * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost, stream));
    cudaStreamSynchronize(stream);
    double max_coeff = 0.0;
    for (size_t i = 0; i < sparse_slots; ++i) {
        max_coeff = std::max(max_coeff, std::fabs(host[i].x));
        max_coeff = std::max(max_coeff, std::fabs(host[i].y));
    }
    templ.sparse_slots_  = sparse_slots;
    templ.slot_count_    = slots_;
    templ.max_abs_coeff_ = max_coeff;
}

void PhantomCKKSEncoder::encode_from_scale_independent_template(
        const PhantomContext &context, const PhantomCKKSEncodeTemplate &templ, double scale,
        PhantomPlaintext &destination, size_t chain_index, const cudaStream_t &stream) {
    if (!templ.valid()) {
        throw std::invalid_argument("encode_from_template: invalid template");
    }
    auto &context_data = context.get_context_data(chain_index);
    std::size_t coeff_modulus_size = context_data.parms().coeff_modulus().size();

    if (scale <= 0 || (static_cast<int>(log2(scale)) + 1 >= context_data.total_coeff_modulus_bit_count())) {
        throw std::invalid_argument("scale out of bounds");
    }

    const uint32_t sparse_slots = templ.sparse_slots_;
    sparse_slots_ = sparse_slots;  // keep encoder bookkeeping consistent (decode reads sparse_slots_)

    destination.chain_index_ = 0;
    destination.resize(context.coeff_mod_size_, context.poly_degree_, stream);

    gpu_ckks_msg_vec_->set_sparse_slots(sparse_slots);
    // scaled coeff domain = scale * template (one fused kernel; template built with fix=1/sparse_slots).
    uint64_t gridDimGlb = ceil(sparse_slots / blockDimGlb.x);
    obelisk_scale_copy_complex<<<gridDimGlb, blockDimGlb, 0, stream>>>(
            gpu_ckks_msg_vec_->in(), templ.coeffs_, scale, sparse_slots);

    // max_coeff_bit_count from precomputed max_abs * scale — no device->host round trip / sync.
    double max_coeff = templ.max_abs_coeff_ * scale;
    int max_coeff_bit_count = static_cast<int>(std::ceil(std::log2(std::max(max_coeff, 1.0)))) + 1;
    if (max_coeff_bit_count >= context_data.total_coeff_modulus_bit_count()) {
        throw std::invalid_argument("encoded values are too large");
    }

    auto &rns_tool = context_data.gpu_rns_tool();
    rns_tool.base_Ql().decompose_array(destination.data(), gpu_ckks_msg_vec_->in(), sparse_slots << 1,
                                       (uint32_t) slots_ / sparse_slots, max_coeff_bit_count, stream);

    nwt_2d_radix8_forward_inplace(destination.data(), context.gpu_rns_tables(), coeff_modulus_size, 0, stream);

    destination.chain_index_ = chain_index;
    destination.scale_ = scale;
}

void PhantomCKKSEncoder::decode_internal(const PhantomContext &context, const PhantomPlaintext &plain,
                                         cuDoubleComplex *destination, const cudaStream_t &stream) {
    if (!destination) {
        throw std::invalid_argument("destination cannot be null");
    }

    auto &context_data = context.get_context_data(plain.chain_index_);
    auto &parms = context_data.parms();
    auto &coeff_modulus = parms.coeff_modulus();
    auto &rns_tool = context_data.gpu_rns_tool();
    const size_t coeff_modulus_size = coeff_modulus.size();
    const size_t coeff_count = parms.poly_modulus_degree();
    const size_t rns_poly_uint64_count = coeff_count * coeff_modulus_size;

    if (plain.scale() <= 0 ||
        (static_cast<int>(log2(plain.scale())) >= context_data.total_coeff_modulus_bit_count())) {
        throw std::invalid_argument("scale out of bounds");
    }

    auto upper_half_threshold = context_data.upper_half_threshold();
    int logn = arith::get_power_of_two(coeff_count);
    auto gpu_upper_half_threshold = make_cuda_auto_ptr<uint64_t>(upper_half_threshold.size(), stream);
    cudaMemcpyAsync(gpu_upper_half_threshold.get(), upper_half_threshold.data(),
                    upper_half_threshold.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, stream);

    gpu_ckks_msg_vec_->set_sparse_slots(sparse_slots_);
    cudaMemsetAsync(gpu_ckks_msg_vec_->in(), 0, slots_ * sizeof(cuDoubleComplex), stream);

    // Quick sanity check
    if ((logn < 0) || (coeff_count < POLY_MOD_DEGREE_MIN) || (coeff_count > POLY_MOD_DEGREE_MAX)) {
        throw std::logic_error("invalid parameters");
    }

    double inv_scale = double(1.0) / plain.scale();
    // Create mutable copy of input
    auto plain_copy = make_cuda_auto_ptr<uint64_t>(rns_poly_uint64_count, stream);
    cudaMemcpyAsync(plain_copy.get(), plain.data(), rns_poly_uint64_count * sizeof(uint64_t), cudaMemcpyDeviceToDevice,
                    stream);

    nwt_2d_radix8_backward_inplace(plain_copy.get(), context.gpu_rns_tables(), coeff_modulus_size, 0, stream);
    // cout << "[DEBUG] decoding_sparse_slots: " << decoding_sparse_slots_ << std::endl;
    // cout << "[DEBUG] sparse_slots: " << sparse_slots_ << std::endl;
    // cout << "[DEBUG] coeff_count: " << coeff_count << std::endl;
    // CRT-compose the polynomial
    if (decoding_sparse_slots_) {
        rns_tool.base_Ql().compose_array(gpu_ckks_msg_vec().in(), plain_copy.get(), gpu_upper_half_threshold.get(),
                                         inv_scale, coeff_count, sparse_slots_ << 1, slots_ / sparse_slots_,
                                         slots_ / decoding_sparse_slots_, stream);
    } else {
        rns_tool.base_Ql().compose_array(gpu_ckks_msg_vec().in(), plain_copy.get(), gpu_upper_half_threshold.get(),
                                         inv_scale, coeff_count, sparse_slots_ << 1, slots_ / sparse_slots_, stream);
    }

    special_fft_forward(*gpu_ckks_msg_vec_, stream);

    // finally, bit-reverse and output
    auto out = make_cuda_auto_ptr<cuDoubleComplex>(sparse_slots_, stream);
    uint32_t log_sparse_n = log2(sparse_slots_);
    size_t gridDimGlb = ceil(sparse_slots_ / blockDimGlb.x);
    bit_reverse<<<gridDimGlb, blockDimGlb, 0, stream>>>(
            out.get(), gpu_ckks_msg_vec_->in(), sparse_slots_, log_sparse_n);

    if (decoding_sparse_slots_) {
        cudaMemcpyAsync(destination, out.get(), decoding_sparse_slots_ * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost, stream);
    } else {
        cudaMemcpyAsync(destination, out.get(), sparse_slots_ * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost, stream);
    }

    // explicit synchronization in case user wants to use the result immediately
    cudaStreamSynchronize(stream);
}
