#include "codec.cuh"

#include <stdexcept>
#include <string>

namespace obelisk {


// Encode + encrypt a [batch, seq_len, hidden] plain tensor (flat row-major)
Tensor encrypt_tensor(const CkksContext& ctx,
                      const std::vector<double>& flat,
                      std::size_t batch,
                      std::size_t seq_len,
                      std::size_t hidden) {
    const std::size_t expected = batch * seq_len * hidden;
    if (flat.size() != expected) {
        throw std::runtime_error("encrypt_tensor: flat.size()=" + std::to_string(flat.size())
                                 + " != batch*seq*hidden=" + std::to_string(expected));
    }
    const std::size_t slot_count = batch * seq_len;
    if (slot_count != ctx.params().sparse_slots && ctx.params().sparse_slots != 0) {
        throw std::runtime_error(
            "encrypt_tensor: batch*seq=" + std::to_string(slot_count)
            + " does not match ctx.params().sparse_slots="
            + std::to_string(ctx.params().sparse_slots)
            + ". Column packing requires exact match for correct slot mapping.");
    }

    Tensor cts(hidden);
    std::vector<double> column(slot_count);

    // sk resident in VRAM only for this encryption, then evicted (a real server
    // never holds the client secret key during compute).
    CkksContext::SecretKeyScope sk_scope(ctx);

    for (std::size_t h = 0; h < hidden; ++h) {
        // Gather column h with MOAI-style interleaved batching:
        // slot index = s * batch + b. The `batch` samples at the same seq
        // position end up in consecutive slots, then the next seq position
        // follows. Keeps seq-axis rotations batch-uniform (step = batch).
        for (std::size_t b = 0; b < batch; ++b) {
            const std::size_t row_off = b * seq_len * hidden;
            for (std::size_t s = 0; s < seq_len; ++s) {
                column[s * batch + b] = flat[row_off + s * hidden + h];
            }
        }
        PhantomPlaintext pt;
        ctx.encoder().encode(ctx.context(), column, ctx.params().scale, pt);
        ctx.secret_key().encrypt_symmetric(ctx.context(), pt, cts[h]);
    }
    return cts;
}


// Decrypt + decode `hidden` ciphertexts back to a flat [batch, seq_len, hidden] row-major vector.
std::vector<double> decrypt_tensor(const CkksContext& ctx,
                                   const Tensor& cts,
                                   std::size_t batch,
                                   std::size_t seq_len) {
    const std::size_t hidden = cts.size();
    const std::size_t slot_count = batch * seq_len;
    std::vector<double> flat(batch * seq_len * hidden);

    PhantomPlaintext pt;
    std::vector<double> column;

    // sk resident in VRAM only for this decryption, then evicted (a real server
    // never holds the client secret key; it is pulled from host storage here).
    CkksContext::SecretKeyScope sk_scope(ctx);

    for (std::size_t h = 0; h < hidden; ++h) {
        // PhantomSecretKey::decrypt is non-const in phantom — we work around
        // by const_casting at the boundary (same pragma used elsewhere).
        auto& sk = const_cast<PhantomSecretKey&>(ctx.secret_key());
        sk.decrypt(ctx.context(), cts[h], pt);
        ctx.encoder().decode(ctx.context(), pt, column);
        if (column.size() < slot_count) {
            throw std::runtime_error("decrypt_tensor: decoded column shorter than batch*seq");
        }
        for (std::size_t b = 0; b < batch; ++b) {
            const std::size_t row_off = b * seq_len * hidden;
            for (std::size_t s = 0; s < seq_len; ++s) {
                flat[row_off + s * hidden + h] = column[s * batch + b];
            }
        }
    }
    return flat;
}

}  // namespace obelisk
