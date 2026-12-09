"""Shared pre-norm residual wrapper.

The single residual idiom every block uses:

    x = trunk_norm( x + post_norm( sublayer( pre_norm(x) ) ) )

`pre_norm` is the normalization under study (RMSNorm or AnchorNorm, via `NormFactory`);
`post_norm` and `trunk_norm` default to identity (a standard Pre-LN transformer).
`pre_norm` and `post_norm` act inside the residual (on the branch input / output);
`trunk_norm` acts on the residual stream *after* the add, so selecting it turns
the block from Pre-LN into Post-LN. Keeping this in one place guarantees that the
attention and MLP sublayers are wrapped by their norms in the same way.
"""

from torch import Tensor

from .norms import NormFactory


def pre_norm_residual(
    x: Tensor,
    sublayer,
    norm_factory: NormFactory,
) -> Tensor:
    """One residual sub-block: ``trunk_norm(x + post_norm(sublayer(pre_norm(x))))``.

    `sublayer` is a callable mapping the pre-normed ``[B, T, C]`` tensor to the
    branch output ``[B, T, C]`` (e.g. an attention or MLP call with its layer
    index / caches already bound). The pre-norm, post-norm, and trunk-norm come
    from the shared `NormFactory`, so the normalization geometry is identical for
    every consumer.

    `pre_norm` / `post_norm` act inside the residual (branch input / output);
    `trunk_norm` (default identity) normalizes the residual stream *after* the add,
    turning the block into Post-LN. With the identity trunk norm the return is the
    plain Pre-LN residual.
    """
    r = norm_factory.pre_norm(x)
    r = sublayer(r)
    r = norm_factory.post_norm(r)
    return norm_factory.trunk_norm(x + r)
