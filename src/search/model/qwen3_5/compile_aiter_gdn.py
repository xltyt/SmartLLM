"""Compile AMD AITER GDN kernels for the MI355X. No Python runtime in SmartLLM."""
import sys
from pathlib import Path

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from aiter.ops.triton._triton_kernels.gated_delta_net.decode.fused_recurrent import (
    _fused_recurrent_gated_delta_rule_fwd_kernel as prefill,
)
from aiter.ops.triton._triton_kernels.gated_delta_net.decode.fused_sigmoid_gating_recurrent import (
    fused_sigmoid_gating_delta_rule_update_kernel as decode,
)


def compile_kernel(name, kernel, signature, constants, warps, stages):
    # Strip the heuristics/autotuner. Fix head geometry, keep B and T dynamic.
    while not isinstance(kernel, triton.runtime.JITFunction):
        kernel = kernel.fn
    if ([n for n in kernel.arg_names if n not in constants] != list(signature)
            or not constants.keys() <= set(kernel.arg_names)):
        raise RuntimeError(f"Unexpected AITER {name} signature: {kernel.arg_names}")
    src = ASTSource(fn=kernel, constexprs=constants, signature={
        n: signature.get(n, "constexpr") for n in kernel.arg_names
    })
    compiled = triton.compile(src, target=GPUTarget("hip", "gfx950", 64),
                              options={"num_warps": warps, "num_stages": stages})
    meta = compiled.metadata
    if meta.global_scratch_size or meta.profile_scratch_size:
        raise RuntimeError("AITER GDN kernel requires scratch space")
    image = ",".join(map(str, compiled.asm["hsaco"]))
    return (f"alignas(16) constexpr unsigned char {name}_image[] = {{{image}}};\n"
            f'constexpr GdnCode {name} = {{{name}_image, "{meta.name}", '
            f'{meta.num_warps * 64}, {meta.shared}, {constants["BV"]}}};\n')


common = dict(H=16, HV=48, K=128, V=128, BK=128, scale=128**-0.5, cu_seqlens=None,
              USE_INITIAL_STATE=True, USE_QK_L2NORM_IN_KERNEL=True, IS_VARLEN=False)
code = compile_kernel(
    "prefill_code", prefill,
    dict(q="*bf16", k="*bf16", v="*bf16", g="*fp32", beta="*bf16", o="*bf16",
         h0="*fp32", ht="*fp32", T="i32", B="i32"),
    dict(**common, BV=8, gk=None, gv=None, USE_G=True, USE_GK=False, USE_GV=False,
         IS_BETA_HEADWISE=True, STORE_FINAL_STATE=True), 1, 3)
code += compile_kernel(
    "decode_code", decode,
    dict(A_log="*bf16", a="*bf16", dt_bias="*bf16", q="*bf16", k="*bf16",
         v="*bf16", b="*bf16", o="*bf16", h0_source="*fp32", h0_indices="*i32", B="i32"),
    dict(**common, T=1, BV=64, softplus_beta=1.0, softplus_threshold=20.0), 4, 1)
Path(sys.argv[1]).write_text(code)
