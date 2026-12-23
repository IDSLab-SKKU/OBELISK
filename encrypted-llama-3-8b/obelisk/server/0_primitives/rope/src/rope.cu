#include "rope.cuh"

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace obelisk::primitives {

namespace {

// Expand a seq-level table row to a batch*seq slot vector by repeating each seq
// value `batch` times: slot_vec[sq*batch + b] = row[sq]  (the documented slot
// expansion contract). Optionally scale every value by `sign` (+/-1) so the
// pairing sign can be folded into the sin plaintext at encode time.
std::vector<double> expand_row(const std::vector<double>& row,
                               std::size_t batch, std::size_t seq,
                               double sign) {
    std::vector<double> slot(batch * seq, 0.0);
    for (std::size_t sq = 0; sq < seq; ++sq) {
        const double v = sign * row[sq];
        const std::size_t base = sq * batch;
        for (std::size_t b = 0; b < batch; ++b) {
            slot[base + b] = v;
        }
    }
    return slot;
}

PhantomPlaintext encode_full(const obelisk::CkksContext& ctx,
                             const std::vector<double>& slotvec,
                             double scale, std::size_t chain_index) {
    PhantomPlaintext pt;
    ctx.encoder().encode(ctx.context(), slotvec, scale, pt, chain_index);
    return pt;
}

}  // namespace

std::vector<PhantomCiphertext> rope(const obelisk::CkksContext&            ctx,
                                    const std::vector<PhantomCiphertext>&  in,
                                    const std::vector<std::vector<double>>& cos_rows,
                                    const std::vector<std::vector<double>>& sin_rows,
                                    std::size_t                            head_dim,
                                    std::size_t                            batch,
                                    std::size_t                            seq) {
    if (head_dim == 0 || head_dim % 2 != 0) {
        throw std::runtime_error("rope: head_dim must be even and > 0");
    }
    const std::size_t half = head_dim / 2;
    if (in.empty() || in.size() % head_dim != 0) {
        throw std::runtime_error(
            "rope: in.size()=" + std::to_string(in.size()) +
            " must be a positive multiple of head_dim=" + std::to_string(head_dim));
    }
    if (cos_rows.size() != half || sin_rows.size() != half) {
        throw std::runtime_error(
            "rope: cos/sin rows must be [head_dim/2]=" + std::to_string(half) +
            " (got cos=" + std::to_string(cos_rows.size()) +
            ", sin=" + std::to_string(sin_rows.size()) + ")");
    }
    for (std::size_t i = 0; i < half; ++i) {
        if (cos_rows[i].size() != seq || sin_rows[i].size() != seq) {
            throw std::runtime_error("rope: each cos/sin row must have length seq");
        }
    }

    const auto&       pctx            = ctx.context();
    const double      canonical_scale = ctx.params().scale;
    // All input cts share the same level by contract; encode plaintexts there.
    const std::size_t chain_index     = in[0].chain_index();

    // Build the HD distinct plaintexts ONCE, shared across every head in `in`:
    //   cos_pt[i]      = repeat(cos[i], batch)               for c mod half == i
    //   sign_sin_pt[c] = repeat((c<half ? -1:+1) * sin[c mod half], batch)
    // The sign fold makes the runtime uniformly mult(cos)-mult(sin)-add-rescale.
    std::vector<PhantomPlaintext> cos_pt(half);
    for (std::size_t i = 0; i < half; ++i) {
        cos_pt[i] = encode_full(ctx, expand_row(cos_rows[i], batch, seq, +1.0),
                                canonical_scale, chain_index);
    }
    std::vector<PhantomPlaintext> sign_sin_pt(head_dim);
    for (std::size_t c = 0; c < head_dim; ++c) {
        const std::size_t i    = c % half;
        const double      sign = (c < half) ? -1.0 : +1.0;   // rotate_half sign
        sign_sin_pt[c] = encode_full(ctx, expand_row(sin_rows[i], batch, seq, sign),
                                     canonical_scale, chain_index);
    }

    // Fresh output cts (read-only over `in`, so the pair-corruption caveat does
    // not apply — nothing in `in` is overwritten).
    const std::size_t n_heads = in.size() / head_dim;
    std::vector<PhantomCiphertext> out(in.size());

    for (std::size_t h = 0; h < n_heads; ++h) {
        const std::size_t base = h * head_dim;
        for (std::size_t c = 0; c < head_dim; ++c) {
            const std::size_t i       = c % half;
            const std::size_t partner = (c < half) ? (c + half) : (c - half);

            // t0 = in[c] (x) cos_i
            PhantomCiphertext t0 = in[base + c];
            multiply_plain_inplace(pctx, t0, cos_pt[i]);

            // t1 = in[partner] (x) (+/-)sin_i     (sign folded into the plaintext)
            PhantomCiphertext t1 = in[base + partner];
            multiply_plain_inplace(pctx, t1, sign_sin_pt[c]);

            // out[c] = t0 + t1     (identical level & scale by construction)
            add_inplace(pctx, t0, t1);

            // one rescale: L_in -> L_in - 1, snap scale back to canonical.
            rescale_to_next_inplace(pctx, t0);
            t0.set_scale(canonical_scale);

            out[base + c] = std::move(t0);
        }
    }

    return out;
}

}  // namespace obelisk::primitives
