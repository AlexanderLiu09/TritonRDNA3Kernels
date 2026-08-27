from __future__ import annotations
from .backends import DecodeExtensionHooks

from typing import Any

def trkernels_decode_convolution(
      hidden_states,
      conv_state,
      weight,
      bias=None,
      activation=None,
  ):
    if bias is not None:
        raise NotImplementedError("Current trkernels convolution kernel does not suppport bias")
    
    if activation is None:
        USE_SILU = False 
    elif activation.lower() in ("silu", "swish"):
        USE_SILU = True
    else:
        raise NotImplementedError("Specified activation not suppported")
    
    from trkernels.kernels.deltanet.delta_net_fused_conv import causal_conv_decode

    return causal_conv_decode(qkv_in=hidden_states.squeeze(-1),
                              weight=weight,
                              cache_in=conv_state,
                              cache_out=conv_state,
                              USE_SILU=USE_SILU,
                              return_cache=False
                              ).view(hidden_states.shape)

def trkernels_decode_delta_rule(
      query,
      key,
      value,
      g,
      beta,
      initial_state,
      output_final_state,
      use_qk_l2norm_in_kernel=False,
  ):
    from trkernels.kernels.deltanet.delta_net_recurrent import delta_net_recurrent

    O, S = delta_net_recurrent(q=query,
                                k=key,
                                v=value,
                                beta=beta,
                                g=g,
                                initial_state=initial_state,
                                NORMALIZE_QK=use_qk_l2norm_in_kernel)
    if not output_final_state:
        S = None
    return O, S

def build_hooks():
    return DecodeExtensionHooks(
        convolution=trkernels_decode_convolution,
        delta_rule=trkernels_decode_delta_rule,
    )