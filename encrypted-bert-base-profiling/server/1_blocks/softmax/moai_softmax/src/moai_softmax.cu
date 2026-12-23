// moai_softmax — MOAI softmax_boot, 10 levels + one bootstrap per head.
// See moai_softmax.cuh and spec.md. MOAI line numbers refer to
// MOAI_GPU src/include/source/non_linear_func/softmax.cuh.

#include "moai_softmax.cuh"

#include "encode_scalar.cuh"         // primitives::encode_scalar
#include "evaluate_int_scalar.cuh"   // multiply_int_scalar_inplace (no level, no rescale)
#include "phantom.h"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>

namespace obelisk::blocks::moai_softmax {

namespace {

// Mask of score ciphertext i: query row sq of batch b and its key (sq+i) mod S
// are both real tokens. Returns whether any slot is 1.
bool build_mask(std::vector<double>& m, const std::vector<double>* key_mask,
                std::size_t i, std::size_t batch, std::size_t seq_len) {
    if (key_mask == nullptr) {
        std::fill(m.begin(), m.end(), 1.0);
        return true;
    }
    bool any = false;
    const auto& km = *key_mask;
    for (std::size_t sq = 0; sq < seq_len; ++sq) {
        const std::size_t sk = (sq + i) % seq_len;
        for (std::size_t b = 0; b < batch; ++b) {
            const double v = (km[sq * batch + b] != 0.0 && km[sk * batch + b] != 0.0) ? 1.0 : 0.0;
            m[sq * batch + b] = v;
            any = any || v != 0.0;
        }
    }
    return any;
}

PhantomPlaintext encode_vec(CkksContext& ctx, const std::vector<double>& v,
                            std::size_t chain_index, double scale) {
    PhantomPlaintext pt;
    ctx.encoder().encode(ctx.context(), v, scale, pt, chain_index);
    return pt;
}

// MOAI exp() (l.14–55): (1 + x/128)^128 with x/128 = (in_scale·x)·(1/(128·in_scale)).
void moai_exp_inplace(CkksContext& ctx, const PhantomRelinKey& relin,
                      PhantomCiphertext& x, double in_scale) {
    const auto& pctx = ctx.context();
    PhantomPlaintext inverse_128 = primitives::encode_scalar(
        ctx, 0.0078125 / in_scale, x.chain_index(), x.scale());
    multiply_plain_inplace(pctx, x, inverse_128);
    rescale_to_next_inplace(pctx, x);
    PhantomPlaintext one = primitives::encode_scalar(ctx, 1.0, x.chain_index(), x.scale());
    add_plain_inplace(pctx, x, one);
    for (int k = 0; k < kExpSquarings; ++k) {
        multiply_inplace(pctx, x, x);   // square_inplace (aliased → Phantom's square kernel)
        relinearize_inplace(pctx, x, relin);
        rescale_to_next_inplace(pctx, x);
    }
}

// MOAI inverse() (l.57–96): Goldschmidt 1/x for x ∈ (0, 2).
PhantomCiphertext moai_inverse(CkksContext& ctx, const PhantomRelinKey& relin,
                               const PhantomCiphertext& x, int iter) {
    const auto& pctx = ctx.context();
    PhantomPlaintext one = primitives::encode_scalar(ctx, 1.0, x.chain_index(), x.scale());
    PhantomCiphertext y = x;
    sub_plain_inplace(pctx, y, one);   // y = x − 1
    negate_inplace(pctx, y);           // y = 1 − x
    PhantomCiphertext tmp = y;
    add_plain_inplace(pctx, tmp, one); // tmp = 2 − x
    PhantomCiphertext res = tmp;
    for (int k = 0; k < iter; ++k) {
        multiply_inplace(pctx, y, y);  // square_inplace
        relinearize_inplace(pctx, y, relin);
        rescale_to_next_inplace(pctx, y);
        one = primitives::encode_scalar(ctx, 1.0, y.chain_index(), y.scale());
        tmp = y;
        add_plain_inplace(pctx, tmp, one);
        if (res.chain_index() != tmp.chain_index()) mod_switch_to_inplace(pctx, res, tmp.chain_index());
        multiply_inplace(pctx, res, tmp);
        relinearize_inplace(pctx, res, relin);
        rescale_to_next_inplace(pctx, res);
    }
    return res;
}

}  // namespace

std::uint64_t bts_prescale() {
    if (const char* e = std::getenv("OBELISK_INH_MOAI_SM_PRESCALE")) {
        if (*e) {
            const long v = std::atol(e);
            if (v < 1 || v > 1024 || (v & (v - 1)) != 0)
                throw std::runtime_error("moai_softmax: OBELISK_INH_MOAI_SM_PRESCALE must be a power "
                                         "of two in [1, 1024], got '" + std::string(e) + "'");
            return static_cast<std::uint64_t>(v);
        }
    }
    return kBtsPrescale;
}

double minus_index(std::size_t layer_id) {
    if (const char* e = std::getenv("OBELISK_INH_MOAI_SM_C")) {
        if (*e) return std::atof(e);
    }
    if (layer_id >= sizeof(kMinusIndex) / sizeof(kMinusIndex[0]))
        throw std::runtime_error("moai_softmax: no MOAI constant for layer " + std::to_string(layer_id));
    return kMinusIndex[layer_id];
}

std::vector<Tensor> softmax(CkksContext&               ctx,
                            Bts&                       bts,
                            std::vector<Tensor>        input,
                            std::size_t                batch,
                            std::size_t                seq_len,
                            std::size_t                layer_id,
                            double                     in_scale,
                            std::size_t                target_output_L,
                            const std::vector<double>* key_mask) {
    const auto& pctx  = ctx.context();
    const auto& relin = ctx.relin_key();
    const std::size_t slots = ctx.params().sparse_slots;
    if (batch * seq_len != slots)
        throw std::runtime_error("moai_softmax: batch·seq_len != sparse_slots");
    if (key_mask != nullptr && key_mask->size() != slots)
        throw std::runtime_error("moai_softmax: key_mask size != sparse_slots");
    if (!(in_scale > 0.0)) throw std::runtime_error("moai_softmax: in_scale must be > 0");
    if (target_output_L < 1) throw std::runtime_error("moai_softmax: target_output_L must be >= 1");
    const double c = minus_index(layer_id);
    const int iter = kGoldschmidtIters;
    const std::uint64_t P = bts_prescale();
    const double inv_p = 1.0 / static_cast<double>(P);
    // ε of σ = Σ e_i + ε, already divided by P: MOAI's 1e-5 on real query rows;
    // padded query rows (every mask 0, so every e_i and output is 0 for any σ > 0)
    // get kPadSigma so the bootstrap noise cannot push them below 0. P = 1 keeps
    // MOAI's single 1e-5.
    const bool pad_floor = P > 1 && key_mask != nullptr;
    std::vector<double> eps_vec;
    if (pad_floor) {
        eps_vec.resize(slots);
        for (std::size_t s = 0; s < slots; ++s)
            eps_vec[s] = ((*key_mask)[s] != 0.0 ? kSumEps : kPadSigma) * inv_p;
    }

    std::vector<Tensor> out(input.size());
    std::vector<double> m(slots), minus(slots), mask_p(slots);
    for (std::size_t h = 0; h < input.size(); ++h) {
        Tensor& X = input[h];
        if (X.size() != seq_len)
            throw std::runtime_error("moai_softmax: head " + std::to_string(h) + " has " +
                                     std::to_string(X.size()) + " ct, expected seq_len");
        const double scale = X[0].scale();            // l.473
        const std::size_t L_in = X[0].coeff_modulus_size();
        if (L_in < kMoaiSoftmaxLevelCost + 1)
            throw std::runtime_error("moai_softmax: input L=" + std::to_string(L_in) + " < " +
                                     std::to_string(kMoaiSoftmaxLevelCost + 1));
        for (const auto& ct : X)
            if (ct.chain_index() != X[0].chain_index())
                throw std::runtime_error("moai_softmax: input level mismatch");

        // l.506–680: x − c on valid slots, exp, ×mask, scale ← scale.
        Tensor exp_x(seq_len);
        for (std::size_t i = 0; i < seq_len; ++i) {
            PhantomCiphertext x = std::move(X[i]);
            const bool any = build_mask(m, key_mask, i, batch, seq_len);
            if (any) {
                for (std::size_t s = 0; s < slots; ++s) minus[s] = c * in_scale * m[s];
                PhantomPlaintext pm = encode_vec(ctx, minus, x.chain_index(), x.scale());
                sub_plain_inplace(pctx, x, pm);
            }
            moai_exp_inplace(ctx, relin, x, in_scale);
            // The mask carries the bootstrap prescale 1/P (an exact power of two), so
            // exp_i holds e_i/P from here on (same plaintext multiplication as MOAI).
            for (std::size_t s = 0; s < slots; ++s) mask_p[s] = m[s] * inv_p;
            PhantomPlaintext pmask = encode_vec(ctx, mask_p, x.chain_index(), x.scale());
            multiply_plain_inplace(pctx, x, pmask);
            rescale_to_next_inplace(pctx, x);
            x.set_scale(scale);                       // l.677
            exp_x[i] = std::move(x);
        }
        X.clear();
        X.shrink_to_fit();

        // l.722–733: σ = Σ exp + ε. The sum holds (σ + ε)/P at scale Δ; the
        // overwrite labels it Δ/P instead of Δ, so it reads σ + ε while its
        // plaintext coefficients are P times smaller (see kBtsPrescale).
        PhantomCiphertext sum = exp_x[0];
        for (std::size_t i = 1; i < seq_len; ++i) add_inplace(pctx, sum, exp_x[i]);
        {
            PhantomPlaintext eps =
                pad_floor ? encode_vec(ctx, eps_vec, sum.chain_index(), sum.scale())
                          : primitives::encode_scalar(ctx, kSumEps * inv_p, sum.chain_index(), sum.scale());
            add_plain_inplace(pctx, sum, eps);
        }
        sum.set_scale(scale * inv_p);

        // l.746–759: lowest level, bootstrap, cap at depth iter + 4. The bootstrap
        // takes initial_scale = Δ/P from the label and returns σ + ε at Δ.
        while (sum.coeff_modulus_size() > 1) mod_switch_to_next_inplace(pctx, sum);
        PhantomCiphertext rtn = bts.apply(sum);
        while (rtn.coeff_modulus_size() > static_cast<std::size_t>(iter) + 5)
            mod_switch_to_next_inplace(pctx, rtn);
        if (rtn.coeff_modulus_size() < static_cast<std::size_t>(iter) + 2)
            throw std::runtime_error("moai_softmax: bootstrap output L=" +
                                     std::to_string(rtn.coeff_modulus_size()) +
                                     " < " + std::to_string(iter + 2) +
                                     " (needs the L=21 chain, OBELISK_SWEEP_REMAINING=20)");

        // l.763–770: 1/σ, scale ← scale, align down to exp. Then ×P (integer, no
        // level, no rescale) so that exp_i/P · P/σ = e_i/σ as in MOAI.
        PhantomCiphertext inv_sum = moai_inverse(ctx, relin, rtn, iter);
        inv_sum.set_scale(scale);
        if (exp_x[0].coeff_modulus_size() < inv_sum.coeff_modulus_size())
            mod_switch_to_inplace(pctx, inv_sum, exp_x[0].chain_index());
        if (P > 1) multiply_int_scalar_inplace(pctx, inv_sum, P);

        // l.796–806: out_i = exp_i · (1/σ).
        out[h].resize(seq_len);
        for (std::size_t i = 0; i < seq_len; ++i) {
            PhantomCiphertext& e = exp_x[i];
            if (e.coeff_modulus_size() > inv_sum.coeff_modulus_size())
                mod_switch_to_inplace(pctx, e, inv_sum.chain_index());
            multiply_inplace(pctx, e, inv_sum);
            relinearize_inplace(pctx, e, relin);
            rescale_to_next_inplace(pctx, e);
            e.set_scale(scale);
            while (e.coeff_modulus_size() > target_output_L) mod_switch_to_next_inplace(pctx, e);
            out[h][i] = std::move(e);
        }
        if (L_in - out[h][0].coeff_modulus_size() < kMoaiSoftmaxLevelCost)
            throw std::runtime_error("moai_softmax: level count < 10 (got " +
                                     std::to_string(L_in - out[h][0].coeff_modulus_size()) + ")");
    }
    return out;
}

}  // namespace obelisk::blocks::moai_softmax
